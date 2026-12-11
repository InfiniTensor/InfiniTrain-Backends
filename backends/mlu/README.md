# MLU backend (Cambricon)

`backends/mlu` registers a `PrivateUse1` backend named `mlu` for Cambricon MLU devices. It is a
single-card integration. The provider registers the GPT-2, Llama 3, Mixtral and Qwen 3 examples.

## Architecture in one paragraph

InfiniTrain exposes third-party devices through the `PrivateUse1` mechanism: no new
`DeviceType` enum and no InfiniTrain source file changes. This provider registers the backend
from `src/backend.cc` (`infini_train::backends::mlu::RegisterBackend`):

- `src/runtime/` - device guard, stream (CNRT queue), event (notifier), dispatch helpers;
- `src/kernels/*.mlu` - pure BANG C device code, compiled by `cncc`;
- `src/kernels/*.cc` - host-side integration (dispatch + `REGISTER_KERNEL`), compiled by the host compiler;
- `src/kernels/mlu_kernel_api.h` - the launcher interface between the two;
- `include/infini_train_mlu/backend.h` - the only public header: the registration entry point
  used by examples and tools;
- `third_party/bang_host/` - two MIT-licensed Cambricon headers (`bang_fp16.h`, `bang_bf16.h`)
  vendored for host compilation; see the README there for why and for the single local
  modification.

## Requirements

| Item | Version used during development |
|---|---|
| Device | MLU590 (tested on MLU590-M9) |
| Driver | v6.5.52 |
| CNRT | 7.7.3 |
| cncc | 5.7.6 (clang 11.1 based) |
| Host compiler | GCC 13 (the framework needs C++20; GCC 11 lacks `<format>`) |
| CMake / Ninja | CMake >= 3.28, Ninja |
| InfiniTrain | v0.7.0 (`c90338c`) |

`CNNL` is optional at configure time: if `cnnl.h` / `libcnnl` are not found the build prints a
warning and uses host GEMM. With CNNL, eligible contiguous BF16 linear operations use device matmul when CNNL supplies a zero-workspace algorithm. Other cases use host GEMM. Gather and Scatter currently use the release CPU implementation with explicit device transfers.

## Build and test

```bash
git submodule update --init --recursive
cmake -S . -B build-mlu -G Ninja -DINFINITRAIN_BACKEND=mlu -DUSE_CUDA=OFF \
  -DBUILD_TEST=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build-mlu -j8
ctest --test-dir build-mlu -L '^mlu$' -j1 --output-on-failure
```

Set `-DINFINITRAIN_MLU_WITH_CNNL=OFF` to build without CNNL. The public suites run against the MLU registrar on device 0. CNCL collectives are not implemented. This backend has no resettable pool peak; the framework displays zero for unavailable peak memory statistics.

## Model checks

From the repository root, copy `backends/mlu/scripts/single_card.json` outside the checkout and replace the model-specific input and weight paths. Run the pinned framework script (requires `jq`) for one or more model tags. The runner cleans the configured `BUILD_DIR`; use a dedicated build directory. The default build command assumes it is two levels below the repository root. Configure and run the shared tests separately as shown above.

```bash
bash third_party/InfiniTrain/scripts/run_models_and_profile.bash \
  --test-config /path/to/single_card.json --only-run gpt2
```

Tags: `gpt2`, `llama3`, `mixtral`, `qwen3`. Each model needs its own compatible tokenizer data and checkpoint. Compilation and small architecture tests do not establish full checkpoint training support. Embedding indices must lie in `[0, vocabulary_size)`; out-of-range handling is not covered by this provider's training results.

## v0.7.0 single-card results

After adding shape and label checks, GPT-2 124M completed one step at batch 1 and sequence length 8 in FP32 (loss 8.488958) and BF16 (loss 8.395541). The longer GPT-2 and synthetic model runs below were recorded before these additional checks.

On MLU590-M9, all nine MLU-labelled CTest suites passed. Both CNNL-enabled and CNNL-disabled builds passed checks for padded LayerNorm parameter gradients, negative-axis transpose, mixed BF16/FP32 equality, BF16 linear on a non-GPT-2 shape, signed 64-bit index casts, and the v0.7.0 Gather index convention.

| Training check | Inputs | Observed result |
| --- | --- | --- |
| GPT-2 124M, FP32 | Historical checkpoint and token data; batch 1, sequence 8 | One step; loss 8.488958 |
| GPT-2 124M, BF16 | Same assets; batch 4, sequence 64, total batch 256, two iterations | Loss 5.331841, 5.033720; both steps completed |
| Llama 3 and Qwen 3, FP32 | One-layer synthetic checkpoints and token data; batch 1, sequence 8 | One step each; absolute loss differences from CPU below 0.000003 |
| Mixtral, FP32 | Generated weights matching the release's 32-layer TinyMixtral configuration; one sequence of 8 tokens | One step; loss 11.733735 |

The FP32 model checks used the upstream model runner. The three synthetic cases exercise training and are not evaluations of pretrained checkpoints. For the two-step GPT-2 check use `--dtype bfloat16 --batch_size 4 --sequence_length 64 --total_batch_size 256 --num_iteration 2 --overfit_single_batch true --val_loss_every 0 --sample_every 0`.

On MLU590-M9, synchronized BF16 embedding backward for 256 tokens (106 unique), a vocabulary of 50,257 and width 768 took 58.23 s with one task and 1.47 s with row-parallel execution (median after warm-up, including output allocation and zeroing). All 38,597,376 gradient values matched the reference bit for bit. The GPT-2 BF16 single-step check at batch 1, sequence 8 used FP32 for both embedding gradients, so this operator result does not establish a GPT-2 training speedup.

## Previous single-card results

| Run on MLU590-M9 | Result |
| --- | --- |
| GPT-2 FP32, historical single-card run | 10/10 steps, exit 0 ([evidence](https://github.com/Nebulixeay/InfiniTrain-Backends/tree/4988ae053992b46f8d128c45c7f0299293b7147b/backends/mlu/docs/experiments/single-card/2026-11-05-fp32-10-steps)) |
| GPT-2 BF16, previous optimized revision (November 24) | 10/10 steps; 201.69 s/step. Maximum relative loss difference from the November 17 MLU baseline: 0.526%. |

Both ten-step results predate this v0.7.0 adaptation; they are not accuracy measurements for a new revision.
