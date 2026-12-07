# Ascend backend

The Ascend provider registers `ascend` in InfiniTrain's `PrivateUse1` slot.
It uses CANN for device contexts, streams, events, memory allocation and copies,
FP32, FP16 and BF16 `Fill` and `Cast`. FP32 and BF16 `Matmul` and `Linear`
support forward and backward. `Matmul` requires matching batch dimensions, and
`Linear` supports optional bias. FP32 `Embedding` supports INT64 and INT32
indices for forward lookup and dense weight gradients.
FP32 and BF16 `Add` use the left operand's shape and broadcast the right
operand to it. Backward reduces the right gradient along broadcast axes.
`NoOpForward` and `NoOpBackward` create Tensor views that share the original
storage. Aligned D2D copies and ACLNN calls are submitted asynchronously to the
selected Stream. ACLNN workspace is cached per device and Stream. A per-stream
lease covers workspace acquisition through launch submission. When a larger
workspace is needed, the old buffer is returned to the allocator in stream
order without waiting on the host. Transfers involving ordinary host buffers
complete synchronously.

BF16 `Matmul` and `Linear` return BF16 activations and their backward kernels
return FP32 gradients, following InfiniTrain's existing autocast training
convention with FP32 parameters. A BF16 `Linear` with bias adds the bias in
FP32 before converting the final output to BF16.

On 910B with CANN 9.2.0, creating a stream-ordered memory pool returns
`ACL_ERROR_RT_FEATURE_NOT_SUPPORT`. The backend therefore maintains a host-side
per-device allocation cache. `FreeAsync` records an event and returns a block to
that cache without blocking the host or calling `aclrtFree`. Reuse on the same
Stream is ordered by Stream submission order; reuse from another Stream waits on
the recorded event. If `aclrtMalloc` reports OOM, the backend synchronizes the
device, releases all free blocks, and retries once.
The OOM diagnostic includes pool live/free/reserved peaks, block counts, and
ACL-reported device HBM free/total bytes.
Tensor allocations request huge pages first and fall back to normal pages. On
910B the normal page pool can be exhausted while substantial HBM remains
available.
Physical blocks are otherwise released during backend shutdown.

`GetMemPoolPeakMB` reports the per-device peak of live and reserved bytes in
MiB. Reserved bytes can exceed live bytes because freed Tensor and workspace
blocks remain cached by the backend. This covers allocations made through the
backend; CANN internal memory remains outside this measurement. Resetting the
peak starts at the current live and reserved sizes.

## Build and run the single-device smoke test

Use CANN 9.2.0, CMake 3.28 or later, and a C++20 compiler and standard library
with `std::format` support. The backend links `ascendcl`, `nnopbase`,
`opapi_math` and `opapi_nn` from the CANN Toolkit. From the Backends repository root:

```sh
git submodule update --init --recursive
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cmake -S . -B build-ascend -G Ninja \
  -DINFINITRAIN_BACKEND=ascend -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=OFF \
  -DBUILD_TEST=OFF -DUSE_OMP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-ascend --target ascend_smoke
npu-smi info
# Set this to an idle physical NPU reported by npu-smi.
ASCEND_RT_VISIBLE_DEVICES=0 timeout 60s build-ascend/backends/ascend/ascend_smoke
```

CMake defaults to `ASCEND_HOME_PATH` after sourcing `set_env.sh`. Use
`-DCANN_PATH=/path/to/cann` to select a different toolkit location, or
`-DCMAKE_CXX_COMPILER=/path/to/g++` to select a newer host compiler.

The smoke test checks registration, empty and nonempty Tensor allocation,
copies and release after queued D2D, memory peak tracking and reset, explicit
Stream creation, priority and destruction, Event-based dependencies between
Streams, Event query and timing, FP32 and BF16 `Matmul`, `Linear`, and `Add`
forward and backward, FP32 `Embedding` with token and position addition,
FP32, FP16 and BF16 `Fill` through the Dispatcher, FP16/BF16 `Cast` round
trips, and a zero-copy `View`. It requires exactly one visible device.
Training requires additional kernels and runtime APIs. Distributed execution
also requires an HCCL implementation of InfiniTrain's `CclImpl`.

## Build and check the GPT-2 example entry point

With the same toolkit and host compiler environment, enable the example target:

```sh
cmake -S . -B build-ascend -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON
cmake --build build-ascend --target ascend_gpt2
build-ascend/ascend_gpt2 --version
```

The example compiles the upstream GPT-2 sources and calls the Ascend backend
registrar before handling command-line flags. The version command checks
startup through the registrar. Training validation requires the remaining
model kernels.
