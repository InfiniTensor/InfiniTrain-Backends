#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "common/common_dcu.h"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
using namespace infini_train::common::dcu;

template <typename T>
__global__ void SwiGLUForwardKernel(T *__restrict__ output, const T *__restrict__ input, int64_t hidden,
                                    size_t num_elements) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < num_elements; idx += stride) {
        const size_t row = idx / hidden;
        const size_t col = idx % hidden;
        const size_t input_base = row * 2 * hidden;
        const T gate = input[input_base + col];
        const T up = input[input_base + hidden + col];
        output[idx] = Mul(up, Mul(gate, Sigmoid(gate)));
    }
}

template <typename T, typename InputT, typename GradT>
__global__ void SwiGLUBackwardKernel(T *__restrict__ grad_input, const InputT *__restrict__ input,
                                     const GradT *__restrict__ grad_output, int64_t hidden, size_t num_elements) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < num_elements; idx += stride) {
        const size_t row = idx / hidden;
        const size_t col = idx % hidden;
        const size_t input_base = row * 2 * hidden;
        const T gate = Cast<T>(input[input_base + col]);
        const T up = Cast<T>(input[input_base + hidden + col]);
        const T grad = Cast<T>(grad_output[idx]);
        const T sigmoid = Sigmoid(gate);
        grad_input[input_base + col]
            = Mul(grad, Mul(up, Mul(sigmoid, Add(Cast<T>(1.0f), Mul(gate, Sub(Cast<T>(1.0f), sigmoid))))));
        grad_input[input_base + hidden + col] = Mul(grad, Mul(gate, sigmoid));
    }
}

hipStream_t StreamFor(const Tensor &tensor) {
    const auto device = tensor.GetDevice();
    auto *stream = dynamic_cast<core::dcu::DcuStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->hip_stream();
}
}

std::shared_ptr<Tensor> SwiGLUForward(const std::shared_ptr<Tensor> &input) {
    CHECK(input->IsContiguous());
    auto dims = input->Dims();
    CHECK_GT(dims.size(), 0);
    CHECK_EQ(dims.back() % 2, 0);
    const int64_t hidden = dims.back() / 2;
    CHECK_GT(hidden, 0);
    dims.back() = hidden;
    auto output = std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
    const size_t count = output->NumElements();
    if (count == 0) {
        return output;
    }
    const auto stream = StreamFor(*output);
    const dim3 block(256);
    const dim3 grid(std::min((count + block.x - 1) / block.x, size_t{65535}));
    core::dcu::DispatchDcuFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        input->Dtype(),
        [=]<typename T>() {
            SwiGLUForwardKernel<<<grid, block, 0, stream>>>(static_cast<T *>(output->DataPtr()),
                                                            static_cast<const T *>(input->DataPtr()), hidden, count);
        },
        "DCU SwiGLUForward");
    HIP_CHECK(hipGetLastError());
    return output;
}

std::shared_ptr<Tensor> SwiGLUBackward(const std::shared_ptr<Tensor> &input,
                                       const std::shared_ptr<Tensor> &grad_output) {
    CHECK(input->IsContiguous());
    CHECK(grad_output->IsContiguous());
    CHECK_GT(input->Dims().size(), 0);
    CHECK_EQ(input->Dims().back() % 2, 0);
    const int64_t hidden = input->Dims().back() / 2;
    CHECK_GT(hidden, 0);
    CHECK_EQ(grad_output->NumElements() * 2, input->NumElements());
    CHECK(input->GetDevice() == grad_output->GetDevice());
    const auto dtype = PromoteDataTypes(input->Dtype(), grad_output->Dtype());
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
    const size_t count = grad_output->NumElements();
    if (count == 0) {
        return output;
    }
    const auto stream = StreamFor(*output);
    const dim3 block(256);
    const dim3 grid(std::min((count + block.x - 1) / block.x, size_t{65535}));
    core::dcu::DispatchDcuFunc<DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
                               DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
        {input->Dtype(), grad_output->Dtype()},
        [=]<typename InputT, typename GradT>() {
            using T = std::conditional_t<std::is_same_v<InputT, float> || std::is_same_v<GradT, float>, float,
                                         hip_bfloat16>;
            SwiGLUBackwardKernel<<<grid, block, 0, stream>>>(
                static_cast<T *>(output->DataPtr()), static_cast<const InputT *>(input->DataPtr()),
                static_cast<const GradT *>(grad_output->DataPtr()), hidden, count);
        },
        "DCU SwiGLUBackward");
    HIP_CHECK(hipGetLastError());
    return output;
}
}

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SwiGLUForward,
                infini_train::kernels::dcu::SwiGLUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SwiGLUBackward,
                infini_train::kernels::dcu::SwiGLUBackward)
