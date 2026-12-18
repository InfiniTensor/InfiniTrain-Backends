#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>

#include "common/common_dcu.h"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
using namespace infini_train::common::dcu;

template <typename T, bool Backward>
__global__ void ExactGELUKernel(T *__restrict__ output, const T *__restrict__ input, const T *__restrict__ gradient,
                                size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count; index += stride) {
        const float value = Cast<float>(input[index]);
        const float cdf = 0.5f * (1.0f + erff(value * 0.7071067811865475244f));
        if constexpr (Backward) {
            const float density = 0.3989422804014326779f * expf(-0.5f * value * value);
            output[index] = Cast<T>(Cast<float>(gradient[index]) * (cdf + value * density));
        } else {
            output[index] = Cast<T>(value * cdf);
        }
    }
}

template <bool Backward>
std::shared_ptr<Tensor> LaunchExactGELU(const std::shared_ptr<Tensor> &input,
                                        const std::shared_ptr<Tensor> &gradient = nullptr) {
    core::DeviceGuard guard(input->GetDevice());
    const auto dense_input = input->Contiguous();
    std::shared_ptr<Tensor> dense_gradient;
    if constexpr (Backward) {
        CHECK_NOTNULL(gradient);
        CHECK(input->Dims() == gradient->Dims());
        CHECK(input->Dtype() == gradient->Dtype());
        CHECK(input->GetDevice() == gradient->GetDevice());
        dense_gradient = gradient->Contiguous();
    }
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const size_t count = output->NumElements();
    if (count == 0) {
        return output;
    }
    auto *stream = dynamic_cast<core::dcu::DcuStream *>(
        core::GetDeviceGuardImpl(input->GetDevice().type())->GetStream(input->GetDevice()));
    CHECK_NOTNULL(stream);
    const dim3 block(256);
    const dim3 grid(std::min((count + block.x - 1) / block.x, size_t{65535}));
    core::dcu::DispatchDcuFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        input->Dtype(),
        [=]<typename T>() {
            ExactGELUKernel<T, Backward><<<grid, block, 0, stream->hip_stream()>>>(
                static_cast<T *>(output->DataPtr()), static_cast<const T *>(dense_input->DataPtr()),
                dense_gradient ? static_cast<const T *>(dense_gradient->DataPtr()) : nullptr, count);
        },
        "DCU FM9GV exact GELU");
    HIP_CHECK(hipGetLastError());
    return output;
}
}

std::shared_ptr<Tensor> DcuExactGELUForward(const std::shared_ptr<Tensor> &input) {
    return LaunchExactGELU<false>(input);
}

std::shared_ptr<Tensor> DcuExactGELUBackward(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &gradient) {
    return LaunchExactGELU<true>(input, gradient);
}
}

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, DcuExactGELUForward,
                infini_train::kernels::dcu::DcuExactGELUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, DcuExactGELUBackward,
                infini_train::kernels::dcu::DcuExactGELUBackward)
