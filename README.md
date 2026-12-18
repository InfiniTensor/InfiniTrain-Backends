# InfiniTrain Backends — Hygon DCU

English | [简体中文](README.zh-CN.md)

This branch provides an out-of-tree Hygon DCU backend for [InfiniTrain](https://github.com/InfiniTensor/InfiniTrain). It keeps Hygon DTK/HIP integration, device runtime, kernels, and optional collective communication in this repository while using InfiniTrain through its `PrivateUse1` extension interface.

The framework dependency is pinned to InfiniTrain **v0.7.0**, commit `c90338ceb2dc528816bf78c422f1f5483f2be1ae`. The Hygon provider is isolated under `backends/dcu`; this branch's build selector accepts `hygon` and the compatible legacy name `dcu`.

## Supported Backends

| Backend | Runtime and libraries | Collectives | Model examples |
| --- | --- | --- | --- |
| Hygon DCU (BW series) | DTK, HIP, hipBLAS, hipCUB | RCCL (optional) | FM9G4B-V, GPT-2, LLaMA 3, Mixtral |

The C++ training runtime does not link LibTorch. CMake requires Python 3.9 or later to verify the pinned sources. We recommend Python 3.10 or later for weight conversion and validation. Some conversions, reference runs, and optional multi-process launchers require PyTorch.

The GPT-2 and LLaMA 3 real-checkpoint runs are documented with their matching FP32 reference losses. The Mixtral example runs TinyMixtral on one device or with data or expert parallelism. Full Mixtral-8x7B is outside this validation.

## Common Requirements

- Linux
- CMake 3.28 or newer
- Git with submodule support, unless using a complete offline source bundle
- Python 3.9 or newer for the pinned-source verification step
- A C++20 compiler supplied by a compatible Hygon DTK installation (`hipcc`) with native `<format>` support (GCC 13+ when using libstdc++)
- Hygon DTK HIP runtime, hipBLAS, hipCUB, and the CPU-side dependencies required by InfiniTrain
- RCCL from the matching DTK installation for multi-GPU collective communication

The target machine must have a compatible Hygon DCU and driver/runtime. Install the SDK and model weights separately; they are not vendored in this repository. Detailed SDK setup and supported DTK combinations are in the [Hygon backend guide](backends/dcu/README.md).

## Build Options

| Option | Default | Description |
| --- | --- | --- |
| `INFINITRAIN_BACKEND` | `hygon` | Selects this branch's Hygon provider. `dcu` is accepted as a compatibility alias. |
| `INFINITRAIN_SOURCE_DIR` | `third_party/InfiniTrain` | InfiniTrain source tree; it must match the pinned v0.7.0 commit and source snapshot. |
| `INFINITRAIN_BACKENDS_BUILD_EXAMPLES` | `ON` for a top-level build | Builds the backend-enabled InfiniTrain examples. |
| `BUILD_TEST` | `OFF` | Enables InfiniTrain and backend tests. |
| `DCU_PATH` | `$DTK_PATH`, then `/opt/dtk` | Hygon DTK SDK root. |
| `DCU_ARCH` | SDK/compiler default | HIP offload architecture, for example `gfx936` on BW1000. Set it explicitly when targeting a known device. |
| `INFINITRAIN_DCU_WITH_RCCL` | `OFF` | Enables RCCL integration and multi-GPU communication tests. |
| `INFINITRAIN_DCU_TEST_EIGHT_RANKS` | `OFF` | With tests and RCCL enabled, register single-process and multi-process checks on eight devices. |
| `USE_CUDA` | `OFF` required | PrivateUse1 builds reject CUDA mode. Use a separate build directory for each provider/configuration. |

The root CMake configuration selects `hipcc` and initializes the vendor SDK before enabling C++. When embedding this repository with `add_subdirectory()`, select the Hygon compiler in the parent project before its first `project(... LANGUAGES CXX)` call. See the backend guide for the complete SDK environment and CMake command.

Run the following commands at the root of a checkout containing the Hygon provider. Set `DTK_PATH` to the installed DTK 26.04.1 directory first.

```bash
bash scripts/bootstrap_infinitrain.sh

: "${DTK_PATH:?Set DTK_PATH to the installed DTK 26.04.1 root}"
export DTK_PATH
export TMPDIR="$PWD/build-hygon-26.04.1/tmp"
mkdir -p "$TMPDIR"
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH ROCM_PATH HIP_PATH HIP_CLANG_PATH
source "${DTK_PATH}/env.sh"
export HIP_CLANG_PATH="${DTK_PATH}/llvm/bin"
cmake -S . -B build-hygon-26.04.1 \
  -DINFINITRAIN_BACKEND=hygon \
  -DDCU_PATH="$DTK_PATH" -DDCU_ARCH=gfx936 \
  -DINFINITRAIN_DCU_WITH_RCCL=OFF \
  -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON \
  -DUSE_CUDA=OFF -DBUILD_TEST=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-hygon-26.04.1 -j 8
ctest --test-dir build-hygon-26.04.1 -L dcu --output-on-failure -j 1
```

## Architecture

```text
cmake/select_hygon_backend.cmake   Hygon provider selection before project()
backends/dcu/
  cmake/                          DTK compiler and SDK setup
  include/                        public backend registration interface
  src/backend.cc                  PrivateUse1 backend registration
  src/runtime/                    device, stream, event, and allocator integration
  src/kernels/                    HIP and hipBLAS operators
  src/ccl/                        optional RCCL integration
  examples/                       FM9G4B-V code and upstream example adapters
  scripts/                        weight conversion, data preparation, and run helpers
  tests/                          DCU runtime and communication tests
third_party/InfiniTrain/          pinned, unmodified InfiniTrain v0.7.0 source
```

The provider registers through `PrivateUse1` and exposes the runtime device name `dcu`. Hygon-specific code and dependencies stay under `backends/dcu`; the pinned InfiniTrain source remains a separate third-party dependency. One process can register only one `PrivateUse1` provider.

## Validation

Release builds on BW1000 (gfx936) with DTK 26.04.1 passed 19 CTest targets with RCCL disabled and 24 with RCCL and eight-rank tests enabled.

| Model | Configuration | Result |
|---|---|---|
| FM9G4B-V | BF16, 20 steps each on one and eight devices | Maximum absolute loss errors against PyTorch of 0.040289 and 0.007164 with a 0.05 limit |
| GPT-2 124M | Pretrained, FP32, one device | Absolute first-step loss error of 1.44e-6 |
| LLaMA 3 8B Instruct | Pretrained, FP32, TP=2 | Absolute first-step loss error of 6.83e-6 |
| TinyMixtral | 32 layers on one device, 2 layers with eight-way DDP and EP, three FP32 steps each | Forward results, gradients and updated weights passed the PyTorch checks |

See the [hardware results and reproduction commands](backends/dcu/VALIDATION.md), [model training examples](backends/dcu/MODEL_EXAMPLES.md), and [provider guide](backends/dcu/README.md).

## License

InfiniTrain Backends is released under the [MIT License](LICENSE).
