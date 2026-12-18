#include <limits>

#include "glog/logging.h"

#include "common/common_dcu.h"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {
size_t CheckedElements(const std::vector<int64_t> &dims) {
    int elements = 1;
    for (int64_t dim : dims) {
        CHECK_GE(dim, 0);
        if (elements > 0) {
            CHECK_LE(dim, std::numeric_limits<int>::max() / elements) << "Gather exceeds tensor size limit";
            elements *= dim;
        }
    }
    return elements;
}

int64_t CheckGatherShape(const std::vector<int64_t> &in_dims, const Tensor &index, int64_t dim) {
    const int64_t rank = in_dims.size();
    CHECK_EQ(rank, index.Dims().size());
    CHECK(index.Dtype() == DataType::kINT64);
    CHECK_EQ(CheckedElements(index.Dims()), index.NumElements());
    if (dim < 0) {
        dim += rank;
    }
    CHECK_GE(dim, 0);
    CHECK_LT(dim, rank);
    for (int64_t d = 0; d < rank; ++d) {
        if (d != dim) {
            CHECK_LE(index.Dims()[d], in_dims[d]) << "Gather index exceeds input on axis " << d;
        }
    }
    CHECK(index.NumElements() == 0 || in_dims[dim] > 0) << "Cannot gather from an empty axis";
    return dim;
}
}

template <typename T>
__global__ void IndexGatherForwardKernel(const T *__restrict__ input, const int64_t *__restrict__ norm_index,
                                         T *__restrict__ output, const int64_t *__restrict__ in_strides,
                                         const int64_t *__restrict__ out_strides, int num_dims, int gather_dim,
                                         int64_t dim_size_gather, int64_t total_elements) {
    int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= total_elements) {
        return;
    }

    int64_t gather_j = norm_index[out_idx];
    gather_j = (gather_j < 0) ? (gather_j + dim_size_gather) : gather_j;
    if (gather_j < 0) {
        gather_j = 0;
    }
    if (gather_j >= dim_size_gather) {
        gather_j = dim_size_gather - 1;
    }

    int64_t in_linear = 0, tmp = out_idx;
#pragma unroll
    for (int d = 0; d < num_dims; ++d) {
        int64_t coord = tmp / out_strides[d];
        tmp -= coord * out_strides[d];
        in_linear += ((d == gather_dim) ? gather_j : coord) * in_strides[d];
    }
    output[out_idx] = input[in_linear];
}

std::shared_ptr<Tensor> IndexGatherForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &index,
                                           int64_t dim) {
    const auto &in_dims = input->Dims();
    const auto &idx_dims = index->Dims();
    CHECK(input->GetDevice() == index->GetDevice());
    CHECK_EQ(CheckedElements(in_dims), input->NumElements());
    dim = CheckGatherShape(in_dims, *index, dim);
    const int64_t num_dims = in_dims.size();

    const auto device = input->GetDevice();
    const auto &stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                             infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                             ->hip_stream();

    auto dtype = input->Dtype();
    auto out = std::make_shared<Tensor>(idx_dims, dtype, device);
    if (index->NumElements() == 0) {
        return out;
    }

    auto in_strides = ComputeStrides(in_dims);
    auto out_strides = ComputeStrides(idx_dims);
    const int64_t total_elements = index->NumElements();

    const int64_t gather_dim_size = in_dims[dim];

    int64_t *dev_buf = nullptr;
    HIP_CHECK(hipMallocAsync(&dev_buf, (2 * num_dims) * sizeof(int64_t), stream));
    int64_t *in_strides_dev = dev_buf;
    int64_t *out_strides_dev = dev_buf + num_dims;

    HIP_CHECK(
        hipMemcpyAsync(in_strides_dev, in_strides.data(), num_dims * sizeof(int64_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(
        hipMemcpyAsync(out_strides_dev, out_strides.data(), num_dims * sizeof(int64_t), hipMemcpyHostToDevice, stream));

    const int threads = 256;
    const int blocks = (total_elements + threads - 1) / threads;

    core::dcu::DispatchDcuFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
            IndexGatherForwardKernel<T><<<blocks, threads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()), static_cast<const int64_t *>(index->DataPtr()),
                static_cast<T *>(out->DataPtr()), in_strides_dev, out_strides_dev, (int)num_dims, (int)dim,
                gather_dim_size, total_elements);
            HIP_CHECK(hipGetLastError());
        },
        "HIP IndexGatherForward");

    HIP_CHECK(hipFreeAsync(dev_buf, stream));
    return out;
}

template <typename T>
__global__ void IndexGatherBackwardKernel(const T *__restrict__ grad_output, const int64_t *__restrict__ index,
                                          T *__restrict__ grad_input, const int64_t *__restrict__ in_strides,
                                          const int64_t *__restrict__ out_strides, int num_dims, int gather_dim,
                                          int64_t dim_size_gather, int64_t total_elements) {
    int64_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= total_elements) {
        return;
    }

    int64_t gather_j = index[out_idx];
    gather_j = (gather_j < 0) ? (gather_j + dim_size_gather) : gather_j;
    if (gather_j < 0) {
        gather_j = 0;
    }
    if (gather_j >= dim_size_gather) {
        gather_j = dim_size_gather - 1;
    }

    int64_t in_linear = 0;
    int64_t tmp = out_idx;
#pragma unroll
    for (int d = 0; d < num_dims; ++d) {
        int64_t coord = tmp / out_strides[d];
        tmp -= coord * out_strides[d];
        if (d == gather_dim) {
            in_linear += gather_j * in_strides[d];
        } else {
            in_linear += coord * in_strides[d];
        }
    }
    common::dcu::AtomicAdd(&grad_input[in_linear], grad_output[out_idx]);
}

std::shared_ptr<Tensor> IndexGatherBackward(const std::shared_ptr<Tensor> &grad_output,
                                            const std::shared_ptr<Tensor> &index, int64_t dim,
                                            const std::vector<int64_t> &input_dims) {
    const auto &in_dims = input_dims;
    const auto &idx_dims = index->Dims();
    CHECK(grad_output->GetDevice() == index->GetDevice());
    CHECK(grad_output->Dims() == idx_dims) << "Gather gradient and index shapes must match";
    dim = CheckGatherShape(in_dims, *index, dim);
    const int64_t num_dims = in_dims.size();

    const size_t input_elements = CheckedElements(in_dims);
    auto dtype = grad_output->Dtype();
    auto grad_input = std::make_shared<Tensor>(in_dims, dtype, grad_output->GetDevice());
    if (input_elements == 0) {
        return grad_input;
    }

    auto device = grad_output->GetDevice();
    const auto &stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                             infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                             ->hip_stream();
    HIP_CHECK(hipMemsetAsync(grad_input->DataPtr(), 0, grad_input->SizeInBytes(), stream));
    if (index->NumElements() == 0) {
        return grad_input;
    }

    auto in_strides = ComputeStrides(in_dims);
    auto out_strides = ComputeStrides(idx_dims);
    const int64_t total_elements = index->NumElements();
    const int64_t gather_dim_size = in_dims[dim];

    int64_t *dev_buf = nullptr;
    HIP_CHECK(hipMallocAsync(&dev_buf, (2 * num_dims) * sizeof(int64_t), stream));
    int64_t *in_strides_dev = dev_buf;
    int64_t *out_strides_dev = dev_buf + num_dims;
    HIP_CHECK(
        hipMemcpyAsync(in_strides_dev, in_strides.data(), num_dims * sizeof(int64_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(
        hipMemcpyAsync(out_strides_dev, out_strides.data(), num_dims * sizeof(int64_t), hipMemcpyHostToDevice, stream));

    const int threads = 256;
    const int blocks = (int)((total_elements + threads - 1) / threads);

    core::dcu::DispatchDcuFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
            IndexGatherBackwardKernel<T><<<blocks, threads, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()), static_cast<const int64_t *>(index->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), in_strides_dev, out_strides_dev, (int)num_dims, (int)dim,
                gather_dim_size, total_elements);
            HIP_CHECK(hipGetLastError());
        },
        "HIP IndexGatherBackward");

    HIP_CHECK(hipFreeAsync(dev_buf, stream));
    return grad_input;
}

}

#define REGISTER_HIP_GATHER_KERNEL(kernel_name)                                                                        \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_GATHER_KERNEL(IndexGatherForward)
REGISTER_HIP_GATHER_KERNEL(IndexGatherBackward)

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GatherForward,
                infini_train::kernels::dcu::IndexGatherForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GatherBackward,
                infini_train::kernels::dcu::IndexGatherBackward)

#undef REGISTER_HIP_GATHER_KERNEL
