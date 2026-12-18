#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "common/common_dcu.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
void CheckDcuDevice(Device device) {
    CHECK(device.type() == Device::DeviceType::kPrivateUse1) << "Communication requires a DCU device";
}

int64_t NormalizeDim(int64_t dim, size_t rank) {
    CHECK_GT(rank, 0u) << "Communication requires a non-scalar tensor";
    const auto ndim = static_cast<int64_t>(rank);
    CHECK_GE(dim, -ndim) << "Communication dimension out of range";
    CHECK_LT(dim, ndim) << "Communication dimension out of range";
    return dim < 0 ? dim + ndim : dim;
}

std::shared_ptr<Tensor> CopyToDevice(const std::shared_ptr<Tensor> &input, Device destination) {
    CHECK_NOTNULL(input);
    CheckDcuDevice(input->GetDevice());
    CheckDcuDevice(destination);
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), destination);
    if (input->NumElements() > 0) {
        output->CopyFrom(input);
    }
    return output;
}
}

std::vector<std::shared_ptr<Tensor>> Broadcast(const std::vector<std::shared_ptr<Tensor>> &input_tensors,
                                               const std::vector<Device> &devices) {
    CHECK(!input_tensors.empty()) << "Broadcast requires input tensors";
    CHECK(!devices.empty()) << "Broadcast requires destination devices";
    std::vector<std::shared_ptr<Tensor>> outputs;
    for (int i = 0; i < devices.size(); ++i) {
        for (const auto &tensor : input_tensors) { outputs.push_back(CopyToDevice(tensor, devices[i])); }
    }
    return outputs;
}

std::vector<std::shared_ptr<Tensor>> ReduceAddCoalesced(const std::vector<std::vector<std::shared_ptr<Tensor>>> &grads,
                                                        Device destination) {
    CheckDcuDevice(destination);
    CHECK(!grads.empty()) << "ReduceAddCoalesced requires gradients";
    CHECK(!grads[0].empty()) << "ReduceAddCoalesced requires gradients";
    for (const auto &group : grads) {
        CHECK_EQ(group.size(), grads[0].size()) << "Gradient groups must have matching lengths";
        for (size_t index = 0; index < group.size(); ++index) {
            CHECK_NOTNULL(group[index]);
            CHECK_NOTNULL(grads[0][index]);
            CHECK(group[index]->Dims() == grads[0][index]->Dims()) << "Gradient shapes must match";
            CHECK(group[index]->Dtype() == grads[0][index]->Dtype()) << "Gradient dtypes must match";
        }
    }
    core::DeviceGuard guard(destination);
    std::vector<std::shared_ptr<Tensor>> outputs;
    std::vector<std::vector<std::shared_ptr<Tensor>>> to_destination_grads;
    for (int i = 0; i < grads[0].size(); ++i) {
        outputs.emplace_back(std::make_shared<Tensor>(grads[0][i]->Dims(), grads[0][i]->Dtype(), destination));
        if (outputs[i]->NumElements() > 0) {
            outputs[i]->Fill(0.0);
        }
    }
    for (int i = 0; i < grads.size(); ++i) {
        to_destination_grads.push_back(std::vector<std::shared_ptr<Tensor>>());
        for (int j = 0; j < grads[i].size(); ++j) {
            to_destination_grads[i].push_back(CopyToDevice(grads[i][j], destination));
        }
    }
    auto kernel = Dispatcher::Instance().GetKernel({destination.type(), "AccumulateGrad"});
    for (int i = 0; i < grads.size(); ++i) {
        for (int j = 0; j < grads[i].size(); ++j) {
            if (outputs[j]->NumElements() > 0) {
                kernel.Call<void>(to_destination_grads[i][j], static_cast<float>(1.0), outputs[j]);
            }
        }
    }
    return outputs;
}

std::vector<std::shared_ptr<Tensor>> Scatter(const std::shared_ptr<Tensor> &tensor, std::vector<Device> devices,
                                             int64_t dim) {
    CHECK_NOTNULL(tensor);
    CheckDcuDevice(tensor->GetDevice());
    CHECK(!devices.empty()) << "Scatter requires destination devices";
    for (const auto device : devices) { CheckDcuDevice(device); }
    dim = NormalizeDim(dim, tensor->Dims().size());
    const auto &dims = tensor->Dims();
    const int64_t count = static_cast<int64_t>(devices.size());
    const int64_t length = dims[dim];
    CHECK_EQ(length % count, 0) << "Scatter requires an evenly divisible dimension";
    core::DeviceGuard guard(tensor->GetDevice());
    auto *stream = dynamic_cast<core::dcu::DcuStream *>(
        core::GetDeviceGuardImpl(tensor->GetDevice().type())->GetStream(tensor->GetDevice()));
    CHECK_NOTNULL(stream);
    const int64_t outer = std::accumulate(dims.begin(), dims.begin() + dim, int64_t{1}, std::multiplies<int64_t>());
    const int64_t inner = std::accumulate(dims.begin() + dim + 1, dims.end(), int64_t{1}, std::multiplies<int64_t>());
    const size_t element_size = kDataTypeToSize.at(tensor->Dtype());
    int64_t start = 0;
    std::vector<std::shared_ptr<Tensor>> outputs;
    for (int64_t index = 0; index < count; ++index) {
        const int64_t chunk_length = length / count;
        auto chunk_dims = dims;
        chunk_dims[dim] = chunk_length;
        auto chunk = std::make_shared<Tensor>(chunk_dims, tensor->Dtype(), tensor->GetDevice());
        if (chunk->NumElements() > 0) {
            const size_t width = static_cast<size_t>(chunk_length * inner) * element_size;
            const size_t pitch = static_cast<size_t>(length * inner) * element_size;
            const auto *source
                = static_cast<const char *>(tensor->DataPtr()) + static_cast<size_t>(start * inner) * element_size;
            HIP_CHECK(hipMemcpy2DAsync(chunk->DataPtr(), width, source, pitch, width, static_cast<size_t>(outer),
                                       hipMemcpyDeviceToDevice, stream->hip_stream()));
        }
        outputs.push_back(CopyToDevice(chunk, devices[index]));
        start += chunk_length;
    }
    return outputs;
}

std::shared_ptr<Tensor> Gather(const std::vector<std::shared_ptr<Tensor>> &tensors, Device destination, int64_t dim) {
    CheckDcuDevice(destination);
    CHECK(!tensors.empty()) << "Gather requires input tensors";
    CHECK_NOTNULL(tensors[0]);
    const auto &base_dims = tensors[0]->Dims();
    dim = NormalizeDim(dim, base_dims.size());
    auto output_dims = base_dims;
    output_dims[dim] = 0;
    for (const auto &tensor : tensors) {
        CHECK_NOTNULL(tensor);
        CheckDcuDevice(tensor->GetDevice());
        CHECK(tensor->Dtype() == tensors[0]->Dtype()) << "Gather dtypes must match";
        CHECK(tensor->Dims() == base_dims) << "Gather requires equal-shaped inputs for Scatter backward compatibility";
        output_dims[dim] += tensor->Dims()[dim];
    }
    core::DeviceGuard guard(destination);
    if (std::any_of(output_dims.begin(), output_dims.end(), [](int64_t size) { return size == 0; })) {
        return std::make_shared<Tensor>(output_dims, tensors[0]->Dtype(), destination);
    }
    std::vector<std::shared_ptr<Tensor>> outputs;
    for (const auto &tensor : tensors) { outputs.push_back(CopyToDevice(tensor, destination)); }
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({destination.type(), "ConcatForward"}, outputs, dim);
}
}

#define REGISTER_HIP_COMM_KERNEL(kernel_name)                                                                          \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, Comm##kernel_name,                                 \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_COMM_KERNEL(Broadcast)
REGISTER_HIP_COMM_KERNEL(Scatter)
REGISTER_HIP_COMM_KERNEL(Gather)
REGISTER_HIP_COMM_KERNEL(ReduceAddCoalesced)

#undef REGISTER_HIP_COMM_KERNEL
