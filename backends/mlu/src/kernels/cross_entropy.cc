#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <vector>

#include "glog/logging.h"
#include <cnrt.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "kernels/mlu_kernel_api.h"
#include "runtime/mlu_dispatch.h"
#include "runtime/mlu_runtime_common.h"

namespace infini_train::kernels::mlu {
namespace {
cnrtQueue_t CurrentQueue(const Device &device) {
    return dynamic_cast<infini_train::core::mlu::MluStream *>(
               infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
        ->mlu_queue();
}
// Labels are small relative to the logits. Validate them before either kernel can index device memory.
int64_t CheckedSampleCount(const Tensor &input, Tensor &target) {
    CHECK_GE(input.Dims().size(), 2);
    CHECK(input.GetDevice() == target.GetDevice()) << "CrossEntropy tensors must be on the same device";
    CHECK(target.Dtype() == DataType::kUINT8 || target.Dtype() == DataType::kINT64)
        << "Invalid CrossEntropy label dtype";
    const int64_t classes = input.Dims().back();
    CHECK_GT(classes, 0) << "CrossEntropy requires at least one class";
    const int64_t samples = input.NumElements() / classes;
    CHECK_EQ(target.NumElements(), samples) << "CrossEntropy needs one label per sample";
    if (samples) {
        const auto host = target.To(Device());
        for (int64_t i = 0; i < samples; ++i) {
            const int64_t label = target.Dtype() == DataType::kUINT8 ? static_cast<const uint8_t *>(host.DataPtr())[i]
                                                                     : static_cast<const int64_t *>(host.DataPtr())[i];
            CHECK(label >= 0 && label < classes) << "CrossEntropy label outside class range at sample " << i;
        }
    }
    return samples;
}
} // namespace

std::shared_ptr<Tensor> CrossEntropyForward(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &target) {
    const int64_t bs = CheckedSampleCount(*input, *target);
    const int64_t num_classes = input->Dims().back();

    if (!bs) {
        auto loss = std::make_shared<Tensor>(std::vector<int64_t>{}, input->Dtype(), input->GetDevice());
        loss->Fill(std::numeric_limits<float>::quiet_NaN());
        return loss;
    }
    auto batched_output = std::make_shared<Tensor>(std::vector<int64_t>{bs}, input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());

    return core::mlu::DispatchMluFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                                      DataTypeList<INFINI_MLU_FLOATING_TYPES>>(
        {target->Dtype(), input->Dtype()},
        [=]<typename Ttarget, typename Tinput>() {
            CrossEntropyForwardLaunch(input->DataPtr(), target->DataPtr(), batched_output->DataPtr(), bs, num_classes,
                                      MluTypeTag<Ttarget>(), MluTypeTag<Tinput>(), queue);

            // Average losses in host FP64, matching CUDA.
            auto loss_cpu = batched_output->To(Device());
            auto loss = std::make_shared<Tensor>(std::vector<int64_t>{}, input->Dtype(), Device());
            const auto *loss_cpu_ptr = static_cast<const Tinput *>(loss_cpu.DataPtr());
            const double loss_sum
                = std::accumulate(loss_cpu_ptr, loss_cpu_ptr + bs, 0.0,
                                  [](double acc, const Tinput &val) { return acc + static_cast<double>(val); });
            const float loss_mean = static_cast<float>(loss_sum / static_cast<double>(bs));
            static_cast<Tinput *>(loss->DataPtr())[0] = static_cast<Tinput>(loss_mean);

            return std::make_shared<Tensor>(loss->To(input->GetDevice()));
        },
        "MLU CrossEntropyForward");
}

std::shared_ptr<Tensor> CrossEntropyBackward(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &target,
                                             const std::shared_ptr<Tensor> &grad_output) {
    const int64_t bs = CheckedSampleCount(*input, *target);
    const int64_t num_classes = input->Dims().back();

    CHECK_EQ(grad_output->Dims().size(), 0);
    CHECK(grad_output->GetDevice() == input->GetDevice()) << "CrossEntropy gradient device mismatch";
    auto input_casted = std::make_shared<Tensor>(input->To(grad_output->Dtype()));
    auto grad_input = std::make_shared<Tensor>(input_casted->Dims(), input_casted->Dtype(), grad_output->GetDevice());

    if (!bs) {
        return grad_input;
    }
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<DataTypeList<DataType::kUINT8, DataType::kINT64>,
                               DataTypeList<INFINI_MLU_FLOATING_TYPES>>(
        {target->Dtype(), input_casted->Dtype()},
        [=]<typename Ttarget, typename Tinput>() {
            CrossEntropyBackwardLaunch(input_casted->DataPtr(), grad_input->DataPtr(), target->DataPtr(),
                                       grad_output->DataPtr(), bs, num_classes, MluTypeTag<Ttarget>(),
                                       MluTypeTag<Tinput>(), queue);
        },
        "MLU CrossEntropyBackward");
    return {grad_input};
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, CrossEntropyForward,
                infini_train::kernels::mlu::CrossEntropyForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, CrossEntropyBackward,
                infini_train::kernels::mlu::CrossEntropyBackward)
