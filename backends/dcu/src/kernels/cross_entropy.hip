#include <cmath>
#include <limits>
#include <utility>

#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#include "common/common_dcu.h"
#include "common/cub_compat.cuh"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();

std::pair<int, int> CheckCrossEntropyShape(const Tensor &input, const Tensor &target, int64_t valid_count) {
    CHECK(input.GetDevice() == target.GetDevice());
    CHECK_GE(input.Dims().size(), 2);
    int elements = 1;
    for (int64_t dim : input.Dims()) {
        CHECK_GT(dim, 0);
        CHECK_LE(dim, std::numeric_limits<int>::max() / elements) << "CrossEntropy input exceeds tensor size limit";
        elements *= dim;
    }
    CHECK_EQ(input.NumElements(), elements);
    const int classes = input.Dims().back();
    const int rows = elements / classes;
    CHECK_EQ(target.NumElements(), rows) << "CrossEntropy expects one target per row";
    CHECK_GE(valid_count, 0);
    CHECK_LE(valid_count, rows);
    return {rows, classes};
}
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType>
__global__ void CrossEntropyForwardKernel(const InputType *__restrict__ input_ptr,
                                          const TargetType *__restrict__ target_ptr, float *__restrict__ loss_ptr,
                                          int bs, int num_classes, int64_t ignore_index, bool has_ignored) {
    __shared__ struct {
        float max_logit;
        float sum_exp;
        TargetType target_class;
        typename hipcub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
    } shared;

    const int sample_idx = blockIdx.x;
    if (sample_idx >= bs) {
        return;
    }

    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(sample_idx) * num_classes;

    if (tid == 0) {
        shared.target_class = target_ptr[sample_idx];
    }
    __syncthreads();

    const int64_t label = shared.target_class;
    const bool ignored = has_ignored && label == ignore_index;
    if (ignored || label < 0 || label >= num_classes) {
        if (tid == 0) {
            loss_ptr[sample_idx] = ignored ? 0.0f : kNegativeInfinity;
        }
        return;
    }

    float thread_max = kNegativeInfinity;
    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
        thread_max = fmaxf(thread_max, common::dcu::Cast<float>(input_ptr[base + i]));
    }
    const float block_max = hipcub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Reduce(thread_max, CubMaxOp());
    if (tid == 0) {
        shared.max_logit = block_max;
    }
    __syncthreads();

    float thread_sum = 0.0f;
    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
        thread_sum += expf(common::dcu::Cast<float>(input_ptr[base + i]) - shared.max_logit);
    }
    const float block_sum = hipcub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
    if (tid == 0) {
        shared.sum_exp = block_sum;
    }
    __syncthreads();

    if (tid == 0) {
        const float target_val = common::dcu::Cast<float>(input_ptr[base + label]) - shared.max_logit;
        loss_ptr[sample_idx] = logf(shared.sum_exp) - target_val;
    }
}

std::shared_ptr<Tensor> DcuMaskedCrossEntropyForward(const std::shared_ptr<Tensor> &input,
                                                     const std::shared_ptr<Tensor> &target, int64_t ignore_index,
                                                     int64_t valid_count) {
    const auto shape = CheckCrossEntropyShape(*input, *target, valid_count);
    const int bs = shape.first, num_classes = shape.second;

    auto batched_output = std::make_shared<Tensor>(std::vector<int64_t>{bs}, DataType::kFLOAT32, input->GetDevice());

    constexpr int threads_per_block = 256;
    int num_blocks = bs;

    auto device = target->GetDevice();
    const auto &hip_stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->hip_stream();

    return core::dcu::DispatchDcuFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                                      DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
        {target->Dtype(), input->Dtype()},
        [=]<typename Ttarget, typename Tinput>() {
            const Ttarget *target_ptr = static_cast<const Ttarget *>(target->DataPtr());
            const Tinput *input_ptr = static_cast<const Tinput *>(input->DataPtr());
            float *batched_loss_ptr = static_cast<float *>(batched_output->DataPtr());
            CrossEntropyForwardKernel<threads_per_block, Ttarget, Tinput>
                <<<num_blocks, threads_per_block, 0, hip_stream>>>(input_ptr, target_ptr, batched_loss_ptr, bs,
                                                                   num_classes, ignore_index, valid_count < bs);
            HIP_CHECK(hipGetLastError());

            auto loss_cpu = batched_output->To(Device());
            auto loss = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32, Device());
            auto loss_cpu_typed_ptr = static_cast<const float *>(loss_cpu.DataPtr());
            float sum = 0.0f;
            for (int row = 0; row < bs; ++row) {
                CHECK(loss_cpu_typed_ptr[row] != kNegativeInfinity)
                    << "CrossEntropy target out of range at row " << row;
                sum += loss_cpu_typed_ptr[row];
            }
            static_cast<float *>(loss->DataPtr())[0]
                = valid_count == 0 ? std::numeric_limits<float>::quiet_NaN() : sum / valid_count;

            return std::make_shared<Tensor>(loss->To(input->GetDevice()));
        },
        "HIP CrossEntropyForward");
}

template <size_t BLOCK_SIZE, typename TargetType, typename InputType, typename OutputGradType>
__global__ void CrossEntropyBackwardKernel(const InputType *__restrict__ input_ptr,
                                           InputType *__restrict__ input_grad_ptr,
                                           const TargetType *__restrict__ target_ptr,
                                           const OutputGradType *__restrict__ output_grad_ptr, int bs, int num_classes,
                                           int64_t ignore_index, int64_t valid_count) {
    __shared__ struct {
        float max_logit;
        float sum_exp;
        int64_t target_class;
        typename hipcub::BlockReduce<float, BLOCK_SIZE>::TempStorage reduce;
    } shared;

    const int tid = threadIdx.x;
    const int idx = blockIdx.x;

    if (idx >= bs) {
        return;
    }

    const size_t idx_base = static_cast<size_t>(idx) * num_classes;

    if (tid == 0) {
        shared.target_class = target_ptr[idx];
    }
    __syncthreads();

    if (valid_count < bs && shared.target_class == ignore_index) {
        for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
            input_grad_ptr[idx_base + i] = common::dcu::Cast<InputType>(0.0f);
        }
        return;
    }

    float thread_max = kNegativeInfinity;
    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
        thread_max = fmaxf(thread_max, common::dcu::Cast<float>(input_ptr[idx_base + i]));
    }
    const float block_max = hipcub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Reduce(thread_max, CubMaxOp());
    if (tid == 0) {
        shared.max_logit = block_max;
    }
    __syncthreads();

    float thread_sum = 0.0f;
    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
        thread_sum += expf(common::dcu::Cast<float>(input_ptr[idx_base + i]) - shared.max_logit);
    }

    const float block_sum = hipcub::BlockReduce<float, BLOCK_SIZE>(shared.reduce).Sum(thread_sum);
    if (tid == 0) {
        shared.sum_exp = block_sum;
    }
    __syncthreads();

    const float inv_bs = 1.0f / valid_count;
    const float scale = 1.0f / shared.sum_exp;
    const int64_t target = shared.target_class;

    for (int64_t i = tid; i < num_classes; i += BLOCK_SIZE) {
        const size_t global_idx = idx_base + i;
        const float exp_val = expf(common::dcu::Cast<float>(input_ptr[global_idx]) - shared.max_logit);
        input_grad_ptr[global_idx] = common::dcu::Cast<InputType>((exp_val * scale - (i == target)) * inv_bs
                                                                  * common::dcu::Cast<float>(output_grad_ptr[0]));
    }
}

std::shared_ptr<Tensor> DcuMaskedCrossEntropyBackward(const std::shared_ptr<Tensor> &input,
                                                      const std::shared_ptr<Tensor> &target,
                                                      const std::shared_ptr<Tensor> &grad_output, int64_t ignore_index,
                                                      int64_t valid_count) {
    const auto shape = CheckCrossEntropyShape(*input, *target, valid_count);
    const int bs = shape.first, num_classes = shape.second;

    CHECK(grad_output->GetDevice() == input->GetDevice());
    CHECK_EQ(grad_output->Dims().size(), 0);
    auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());

    constexpr int threads_per_block = 256;
    int num_blocks = bs;

    auto device = target->GetDevice();
    const auto &hip_stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->hip_stream();

    core::dcu::DispatchDcuFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>, DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
        {target->Dtype(), input->Dtype(), grad_output->Dtype()},
        [=]<typename Ttarget, typename Tinput, typename Toutput_grad>() {
            const Toutput_grad *output_grad_ptr = static_cast<const Toutput_grad *>(grad_output->DataPtr());
            const Ttarget *target_ptr = static_cast<const Ttarget *>(target->DataPtr());
            const Tinput *input_ptr = static_cast<const Tinput *>(input->DataPtr());
            Tinput *input_grad_ptr = static_cast<Tinput *>(grad_input->DataPtr());

            CrossEntropyBackwardKernel<threads_per_block, Ttarget, Tinput, Toutput_grad>
                <<<num_blocks, threads_per_block, 0, hip_stream>>>(
                    input_ptr, input_grad_ptr, target_ptr, output_grad_ptr, bs, num_classes, ignore_index, valid_count);
            HIP_CHECK(hipGetLastError());
        },
        "HIP CrossEntropyBackward");

    return {grad_input};
}

std::shared_ptr<Tensor> CrossEntropyForward(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &target) {
    return DcuMaskedCrossEntropyForward(input, target, std::numeric_limits<int64_t>::min(), target->NumElements());
}

std::shared_ptr<Tensor> CrossEntropyBackward(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &target,
                                             const std::shared_ptr<Tensor> &grad_output) {
    return DcuMaskedCrossEntropyBackward(input, target, grad_output, std::numeric_limits<int64_t>::min(),
                                         target->NumElements());
}
}

#define REGISTER_HIP_CROSS_ENTROPY_KERNEL(kernel_name)                                                                 \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_HIP_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)
REGISTER_HIP_CROSS_ENTROPY_KERNEL(DcuMaskedCrossEntropyForward)
REGISTER_HIP_CROSS_ENTROPY_KERNEL(DcuMaskedCrossEntropyBackward)

#undef REGISTER_HIP_CROSS_ENTROPY_KERNEL
