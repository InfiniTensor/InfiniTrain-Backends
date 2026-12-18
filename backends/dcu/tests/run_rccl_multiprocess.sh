#!/usr/bin/env bash
set -u

if (( $# < 1 || $# > 2 )) || [[ ! -x "$1" ]]; then
    echo "Usage: bash run_rccl_multiprocess.sh /path/to/test_rccl_dcu [2|8]" >&2
    exit 2
fi
ranks="${2:-${DCU_TEST_RANKS:-2}}"
if [[ "$ranks" != 2 && "$ranks" != 8 ]]; then
    echo "The number of test ranks must be 2 or 8" >&2
    exit 2
fi
command -v timeout >/dev/null || exit 2
binary="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
tmp_root="$(cd -- "${TMPDIR:-$(dirname "$binary")}" && pwd)" || exit 2
run_directory="$(mktemp -d "$tmp_root/infinitrain-rccl-multiprocess.XXXXXXXX")" || exit 2
run_id="${run_directory##*/}"
pids=()

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [[ "$run_directory" == "$tmp_root"/infinitrain-rccl-multiprocess.* ]]; then
        rm -rf -- "$run_directory"
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ((rank=0; rank<ranks; rank++)); do
    (
        cd -- "$run_directory" || exit 2
        export WORLD_SIZE="$ranks" LOCAL_WORLD_SIZE="$ranks" RANK="$rank" LOCAL_RANK="$rank"
        export DCU_TEST_RANKS="$ranks" INFINI_RUN_ID="$run_id"
        exec timeout --signal=TERM --kill-after=5s 240s "$binary" --multiprocess
    ) >"$run_directory/rank$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for ((rank=0; rank<ranks; rank++)); do
    status=0
    wait "${pids[rank]}" || status=$?
    unset 'pids[rank]'
    printf 'RCCL process rank %s exit: %s\n' "$rank" "$status"
    cat -- "$run_directory/rank$rank.log"
    (( status == 0 )) || failed=1
done
(( failed == 0 )) || exit 1
printf '{"passed":true,"processes":%s,"cases_per_rank":42}\n' "$ranks"
