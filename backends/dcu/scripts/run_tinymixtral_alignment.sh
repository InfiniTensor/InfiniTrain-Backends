#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 || $# > 4 )); then
    echo "Usage: $0 BUILD NEW_OUTPUT [full|small|ddp|ep] [RANKS]" >&2
    exit 2
fi

build="$(realpath "$1")"
out="$(realpath -m "$2")"
scripts="$(cd -- "$(dirname -- "$0")" && pwd)"
mode="${3:-full}"
ranks="${4:-1}"
case "$mode/$ranks" in
    full/1|small/1|ddp/[248]|ep/[248]) ;;
    *) echo "Use full/small with one rank or ddp/ep with 2, 4 or 8 ranks" >&2; exit 2 ;;
esac
[[ -x "$build/mixtral" ]] || { echo "Build target dcu_mixtral first" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
cd "$out"
mkdir tmp
export TMPDIR="$out/tmp" GLOG_logtostderr=1 PYTHONDONTWRITEBYTECODE=1
export INFINI_RUN_ID="tinymixtral-$$-${RANDOM}"
unset LOCAL_RANK RANK LOCAL_WORLD_SIZE WORLD_SIZE
python3 "$scripts/make_transformer_example_data.py" --output-dir data --tiny64
input=data/tiny64.bin
model=(--tiny_layers=2 --tiny_hidden=64 --tiny_ffn=128 --tiny_vocab=64)
shape=(--layers 2 --hidden 64 --ffn 128 --vocab 64)
compare=("$scripts/compare_tinymixtral.py")
if [[ "$mode" == full ]]; then
    input=data/llama3-mixtral-smoke.bin
    model=()
    shape=(--layers 32 --hidden 512 --ffn 1792 --vocab 128256)
elif (( ranks > 1 )); then
    compare=("$scripts/compare_tinymixtral_distributed.py" --mode "$mode" --world-size "$ranks")
    if [[ "$mode" == ep ]]; then model+=(--expert_parallel="$ranks"); fi
fi
common=(--device=dcu --dtype=float32 --num_iteration=3 --sequence_length=8 --micro_batch_size=1
        --global_batch_size="$ranks" --nthread_per_process="$ranks" --input_bin="$input" --adam_epsilon=1e-6)
run_probe() {
    local name="$1"
    shift
    "$build/mixtral" "${model[@]}" "${common[@]}" --validation_dir="$name" "$@" >"$name.log" 2>&1 || {
        tail -40 "$name.log" >&2
        return 1
    }
    grep 'train loss' "$name.log"
    python3 "${compare[@]}" "$name" "${shape[@]}" --steps 3 --threads "${REFERENCE_THREADS:-4}" \
        --adam-epsilon 1e-6 --output "$name.json"
}
run_probe snapshots
if [[ "$mode" == small ]]; then
    python3 "$scripts/export_tinymixtral_llmc.py" --snapshot snapshots/rank0/initial \
        "${shape[@]}" --output tiny64.llmc.bin
    run_probe reloaded --llmc_filepath="$out/tiny64.llmc.bin"
    diff -qr snapshots/rank0/initial reloaded/rank0/initial
fi
