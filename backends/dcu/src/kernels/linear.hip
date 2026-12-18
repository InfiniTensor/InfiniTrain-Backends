#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <hipblas/hipblas.h>
#include <hipcub/hipcub.hpp>

#include "common/common_dcu.h"
#include "common/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {

namespace {
struct LinearGradFlags {
    bool input = false;
    bool weight = false;
    bool bias = false;
};
}

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    const auto &input_dims = input->Dims();
    const auto &other_dims = other->Dims();

    CHECK_GE(input_dims.size(), 2);
    CHECK_GE(other_dims.size(), 2);
    CHECK_EQ(input_dims.size(), other_dims.size());

    const int64_t m = input_dims[input_dims.size() - 2];
    const int64_t k = input_dims[input_dims.size() - 1];
    CHECK_EQ(k, other_dims[other_dims.size() - 2]);
    const int64_t n = other_dims[other_dims.size() - 1];

    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});
    for (int64_t i = 0; i < input_dims.size() - 2; ++i) {
        CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
    }

    auto dtype = input->Dtype();
    std::vector<int64_t> output_dims = input_dims;
    output_dims[output_dims.size() - 1] = n;
    auto output = std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

    auto device = input->GetDevice();
    const float alpha = 1.0f, beta = 0.0f;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    int lda = n;
    int ldb = k;
    int ldc = n;
    int64_t stride_a = n * k;
    int64_t stride_b = k * m;
    int64_t stride_c = m * n;

    switch (dtype) {
        DISPATCH_CASE(WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                          handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha, other->DataPtr(), HIPBLAS_R_32F, lda,
                          stride_a, input->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta, output->DataPtr(),
                          HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                      DataType::kFLOAT32)
        DISPATCH_CASE(WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                          handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m, k, &alpha, other->DataPtr(), HIPBLAS_R_16B, lda,
                          stride_a, input->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta, output->DataPtr(),
                          HIPBLAS_R_16B, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                      DataType::kBFLOAT16)
    default:
        LOG_UNSUPPORTED_DTYPE(dtype, "HIP MatmulForward");
    }

    return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
MatmulBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
               const std::shared_ptr<Tensor> &grad_output) {

    auto input_dtype = input->Dtype();
    auto other_dtype = other->Dtype();
    auto grad_output_dtype = grad_output->Dtype();
    DataType compute_dtype = PromoteDataTypes(input_dtype, other_dtype);

    auto input_promoted = input_dtype == compute_dtype ? input : std::make_shared<Tensor>(input->To(compute_dtype));
    auto other_promoted = other_dtype == compute_dtype ? other : std::make_shared<Tensor>(other->To(compute_dtype));
    auto grad_output_promoted
        = grad_output_dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));

    const auto &input_dims = input->Dims();
    const auto &other_dims = other->Dims();
    const auto &grad_output_dims = grad_output->Dims();

    CHECK_GE(input_dims.size(), 2);
    CHECK_EQ(input_dims.size(), other_dims.size());
    CHECK_EQ(input_dims.size(), grad_output_dims.size());

    const int64_t m = input_dims[input_dims.size() - 2];
    const int64_t k = input_dims[input_dims.size() - 1];
    const int64_t n = other_dims[other_dims.size() - 1];
    CHECK_EQ(k, other_dims[other_dims.size() - 2]);
    CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
    CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);

    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});
    for (int64_t i = 0; i < input_dims.size() - 2; ++i) {
        CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
        CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    }

    auto output_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;
    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype, grad_output->GetDevice());

    auto device = input_promoted->GetDevice();
    const float alpha = 1.0f, beta = 0.0f;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    {
        const int lda = n, ldb = n, ldc = k;
        const int64_t stride_a = k * n;
        const int64_t stride_b = n * m;
        const int64_t stride_c = m * k;
        switch (compute_dtype) {
            DISPATCH_CASE(
                WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    handle, HIPBLAS_OP_T, HIPBLAS_OP_N, k, m, n, &alpha, other_promoted->DataPtr(), HIPBLAS_R_32F, lda,
                    stride_a, grad_output_promoted->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta,
                    grad_input->DataPtr(), HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                DataType::kFLOAT32)
            DISPATCH_CASE(
                WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    handle, HIPBLAS_OP_T, HIPBLAS_OP_N, k, m, n, &alpha, other_promoted->DataPtr(), HIPBLAS_R_16B, lda,
                    stride_a, grad_output_promoted->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta,
                    grad_input->DataPtr(), HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                DataType::kBFLOAT16)
        }
    }

    {
        const int lda = n, ldb = k, ldc = n;
        const int64_t stride_a = n * m;
        const int64_t stride_b = k * m;
        const int64_t stride_c = n * k;
        switch (compute_dtype) {
            DISPATCH_CASE(
                WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, k, m, &alpha, grad_output_promoted->DataPtr(), HIPBLAS_R_32F,
                    lda, stride_a, input_promoted->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta,
                    grad_other->DataPtr(), HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                DataType::kFLOAT32)
            DISPATCH_CASE(
                WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, k, m, &alpha, grad_output_promoted->DataPtr(), HIPBLAS_R_16B,
                    lda, stride_a, input_promoted->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta,
                    grad_other->DataPtr(), HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
                DataType::kBFLOAT16)
        }
    }

    return {grad_input, grad_other};
}

std::shared_ptr<Tensor> MatmulBackwardInput(const std::shared_ptr<Tensor> &other,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &input_dims) {
    const auto &other_dims = other->Dims();
    const auto &grad_output_dims = grad_output->Dims();

    CHECK_GE(other_dims.size(), 2);
    CHECK_EQ(other_dims.size(), grad_output_dims.size());

    const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
    const int64_t k = other_dims[other_dims.size() - 2];
    const int64_t n = other_dims[other_dims.size() - 1];
    CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);

    const int64_t bs = std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(), int64_t{1},
                                       std::multiplies<int64_t>{});
    for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2; ++i) {
        CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
    }

    auto compute_dtype = other->Dtype();
    auto grad_output_dtype = grad_output->Dtype();
    auto grad_output_promoted
        = grad_output_dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    auto output_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;
    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());

    auto device = grad_output->GetDevice();
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    const float alpha = 1.0f, beta = 0.0f;
    const int lda = n, ldb = n, ldc = k;
    const int64_t stride_a = k * n;
    const int64_t stride_b = n * m;
    const int64_t stride_c = m * k;
    switch (compute_dtype) {
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_T, HIPBLAS_OP_N, k, m, n, &alpha, other->DataPtr(), HIPBLAS_R_32F, lda, stride_a,
                grad_output_promoted->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta, grad_input->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kFLOAT32)
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_T, HIPBLAS_OP_N, k, m, n, &alpha, other->DataPtr(), HIPBLAS_R_16B, lda, stride_a,
                grad_output_promoted->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta, grad_input->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kBFLOAT16)
    }

    return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &other_dims) {
    const auto &input_dims = input->Dims();
    const auto &grad_output_dims = grad_output->Dims();

    CHECK_GE(input_dims.size(), 2);
    CHECK_EQ(input_dims.size(), grad_output_dims.size());

    const int64_t m = input_dims[input_dims.size() - 2];
    const int64_t k = input_dims[input_dims.size() - 1];
    const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
    CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
    CHECK_EQ(k, other_dims[other_dims.size() - 2]);

    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});
    for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
        CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
        CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
    }

    auto compute_dtype = input->Dtype();
    auto grad_output_dtype = grad_output->Dtype();
    auto grad_output_promoted
        = grad_output_dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    auto output_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;
    auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype, grad_output->GetDevice());

    auto device = grad_output->GetDevice();
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    const float alpha = 1.0f, beta = 0.0f;
    const int lda = n, ldb = k, ldc = n;
    const int64_t stride_a = n * m;
    const int64_t stride_b = k * m;
    const int64_t stride_c = n * k;
    switch (compute_dtype) {
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, k, m, &alpha, grad_output_promoted->DataPtr(), HIPBLAS_R_32F,
                lda, stride_a, input->DataPtr(), HIPBLAS_R_32F, ldb, stride_b, &beta, grad_other->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kFLOAT32)
        DISPATCH_CASE(
            WRAP(HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, k, m, &alpha, grad_output_promoted->DataPtr(), HIPBLAS_R_16B,
                lda, stride_a, input->DataPtr(), HIPBLAS_R_16B, ldb, stride_b, &beta, grad_other->DataPtr(),
                HIPBLAS_R_32F, ldc, stride_c, bs, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));),
            DataType::kBFLOAT16)
    }

    return grad_other;
}

template <typename T> __global__ void BiasCopyKernel(T *output, const T *bias, int bs, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * out_features) {
        return;
    }
    int j = idx % out_features;
    output[idx] = bias[j];
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                      bool transpose, const std::shared_ptr<Tensor> &bias) {

    const auto &input_dims = input->Dims();
    CHECK_GE(input_dims.size(), 2);
    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});
    const int64_t in_features = *input_dims.rbegin();

    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2);
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

    const int64_t out_features = weight_dims[transpose ? 0 : 1];

    auto dtype = input->Dtype();
    auto output_dims = input_dims;
    *output_dims.rbegin() = out_features;
    auto output = std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

    auto device = input->GetDevice();
    const auto &hip_stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->hip_stream();

    if (bias) {
        CHECK_EQ(bias->Dims().size(), 1);
        CHECK_EQ(bias->Dims()[0], out_features);
        int threads_per_block = 256;
        int num_blocks = (bs * out_features + threads_per_block - 1) / threads_per_block;

        core::dcu::DispatchDcuFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
                BiasCopyKernel<<<num_blocks, threads_per_block, 0, hip_stream>>>(
                    static_cast<T *>(output->DataPtr()), static_cast<const T *>(bias->DataPtr()), bs, out_features);
            },
            "HIP LinearForward");
    }

    const float alpha = 1.0f;
    const float beta = bias ? 1.0f : 0.0f;
    auto trans_a = transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    auto trans_b = HIPBLAS_OP_N;
    auto lda = transpose ? in_features : out_features;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    switch (input->Dtype()) {
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasSgemm(handle, trans_a, trans_b, out_features, bs, in_features, &alpha,
                                                     static_cast<const float *>(weight->DataPtr()), lda,
                                                     static_cast<const float *>(input->DataPtr()), in_features, &beta,
                                                     static_cast<float *>(output->DataPtr()), out_features));
                      }),
                      DataType::kFLOAT32)
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasGemmEx(
                              handle, trans_a, trans_b, out_features, bs, in_features, &alpha, weight->DataPtr(),
                              HIPBLAS_R_16B, lda, input->DataPtr(), HIPBLAS_R_16B, in_features, &beta,
                              output->DataPtr(), HIPBLAS_R_16B, out_features, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                      }),
                      DataType::kBFLOAT16)
    }

    return output;
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void ReduceBiasKernel(const TIn *__restrict__ input, TOut *__restrict__ output, int batch_size,
                                 int out_features) {
    using BlockReduce = hipcub::BlockReduce<float, BLOCK_SIZE>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    const int feature = blockIdx.x;
    float sum = 0.0f;

    for (int batch = threadIdx.x; batch < batch_size; batch += blockDim.x) {
        sum += common::dcu::Cast<float>(input[static_cast<size_t>(batch) * out_features + feature]);
    }

    float reduced = BlockReduce(temp_storage).Sum(sum);

    if (threadIdx.x == 0) {
        output[feature] = reduced;
    }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
LinearBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight, bool transpose,
               int64_t in_features, int64_t out_features, const std::vector<int64_t> &input_dims,
               const std::shared_ptr<Tensor> &grad_output, bool bias, LinearGradFlags grad_flags) {
    const auto compute_grad_input = grad_flags.input;
    const auto compute_grad_weight = grad_flags.weight;
    const auto compute_grad_bias = grad_flags.bias;

    CHECK_GE(input_dims.size(), 2);
    const int64_t bs
        = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), int64_t{1}, std::multiplies<int64_t>{});

    const std::vector<int64_t> weight_dims
        = transpose ? std::vector<int64_t>{out_features, in_features} : std::vector<int64_t>{in_features, out_features};

    auto dtype = grad_output->Dtype();

    DataType input_dtype = input ? input->Dtype() : (weight ? weight->Dtype() : dtype);
    DataType weight_dtype = weight ? weight->Dtype() : (input ? input->Dtype() : dtype);
    DataType compute_dtype = PromoteDataTypes(input_dtype, weight_dtype);

    auto grad_output_promoted
        = dtype == compute_dtype ? grad_output : std::make_shared<Tensor>(grad_output->To(compute_dtype));

    auto grad_input_dtype = compute_dtype;
    auto parameter_grad_dtype = (compute_dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : compute_dtype;

    std::shared_ptr<Tensor> grad_input = nullptr;
    std::shared_ptr<Tensor> grad_weight = nullptr;
    std::shared_ptr<Tensor> grad_bias = nullptr;

    if (compute_grad_input) {
        grad_input = std::make_shared<Tensor>(input_dims, grad_input_dtype, grad_output->GetDevice());
    }
    if (compute_grad_weight) {
        grad_weight = std::make_shared<Tensor>(weight_dims, parameter_grad_dtype, grad_output->GetDevice());
    }
    if (compute_grad_bias && bias) {
        grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features}, parameter_grad_dtype,
                                             grad_output->GetDevice());
    }

    auto device = grad_output->GetDevice();
    const auto &hip_stream = dynamic_cast<infini_train::core::dcu::DcuStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->hip_stream();

    float alpha = 1.0f;
    float beta = 0.0f;

    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    switch (compute_dtype) {
        DISPATCH_CASE(
            WRAP({
                if (compute_grad_input) {
                    CHECK(weight != nullptr)
                        << "compute_grad_input=true but weight is nullptr (selective save mismatch)";
                    auto weight_promoted
                        = weight_dtype == compute_dtype ? weight : std::make_shared<Tensor>(weight->To(compute_dtype));
                    auto trans_a1 = transpose ? HIPBLAS_OP_N : HIPBLAS_OP_T;
                    auto lda1 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasSgemm(handle, trans_a1, HIPBLAS_OP_N, in_features, bs, out_features, &alpha,
                                               static_cast<const float *>(weight_promoted->DataPtr()), lda1,
                                               static_cast<const float *>(grad_output_promoted->DataPtr()),
                                               out_features, &beta, static_cast<float *>(grad_input->DataPtr()),
                                               in_features));
                }
                if (compute_grad_weight) {
                    CHECK(input != nullptr)
                        << "compute_grad_weight=true but input is nullptr (selective save mismatch)";
                    auto input_promoted
                        = input_dtype == compute_dtype ? input : std::make_shared<Tensor>(input->To(compute_dtype));
                    auto trans_a2 = HIPBLAS_OP_N;
                    auto trans_b2 = HIPBLAS_OP_T;
                    int m2 = transpose ? in_features : out_features;
                    int n2 = transpose ? out_features : in_features;
                    const void *a2 = transpose ? input_promoted->DataPtr() : grad_output_promoted->DataPtr();
                    const void *b2 = transpose ? grad_output_promoted->DataPtr() : input_promoted->DataPtr();
                    auto lda2 = transpose ? in_features : out_features;
                    auto ldb2 = transpose ? out_features : in_features;
                    auto ldc2 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasSgemm(handle, trans_a2, trans_b2, m2, n2, bs, &alpha,
                                               static_cast<const float *>(a2), lda2, static_cast<const float *>(b2),
                                               ldb2, &beta, static_cast<float *>(grad_weight->DataPtr()), ldc2));
                }
                if (compute_grad_bias && bias) {
                    constexpr int BLOCK_SIZE = 256;
                    int threads_per_block = BLOCK_SIZE;
                    int num_blocks = out_features;
                    ReduceBiasKernel<BLOCK_SIZE><<<num_blocks, threads_per_block, 0, hip_stream>>>(
                        static_cast<const float *>(grad_output_promoted->DataPtr()),
                        static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
                }
            }),
            DataType::kFLOAT32)
        DISPATCH_CASE(
            WRAP({
                if (compute_grad_input) {
                    CHECK(weight != nullptr)
                        << "compute_grad_input=true but weight is nullptr (selective save mismatch)";
                    auto weight_promoted
                        = weight_dtype == compute_dtype ? weight : std::make_shared<Tensor>(weight->To(compute_dtype));
                    auto trans_a1 = transpose ? HIPBLAS_OP_N : HIPBLAS_OP_T;
                    auto lda1 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasGemmEx(handle, trans_a1, HIPBLAS_OP_N, in_features, bs, out_features, &alpha,
                                                weight_promoted->DataPtr(), HIPBLAS_R_16B, lda1,
                                                grad_output_promoted->DataPtr(), HIPBLAS_R_16B, out_features, &beta,
                                                grad_input->DataPtr(), HIPBLAS_R_16B, in_features, HIPBLAS_R_32F,
                                                HIPBLAS_GEMM_DEFAULT));
                }
                if (compute_grad_weight) {
                    CHECK(input != nullptr)
                        << "compute_grad_weight=true but input is nullptr (selective save mismatch)";
                    auto input_promoted
                        = input_dtype == compute_dtype ? input : std::make_shared<Tensor>(input->To(compute_dtype));
                    auto trans_a2 = HIPBLAS_OP_N;
                    auto trans_b2 = HIPBLAS_OP_T;
                    int m2 = transpose ? in_features : out_features;
                    int n2 = transpose ? out_features : in_features;
                    const void *a2 = transpose ? input_promoted->DataPtr() : grad_output_promoted->DataPtr();
                    const void *b2 = transpose ? grad_output_promoted->DataPtr() : input_promoted->DataPtr();
                    auto lda2 = transpose ? in_features : out_features;
                    auto ldb2 = transpose ? out_features : in_features;
                    auto ldc2 = transpose ? in_features : out_features;
                    HIPBLAS_CHECK(hipblasGemmEx(handle, trans_a2, trans_b2, m2, n2, bs, &alpha, a2, HIPBLAS_R_16B, lda2,
                                                b2, HIPBLAS_R_16B, ldb2, &beta, grad_weight->DataPtr(), HIPBLAS_R_32F,
                                                ldc2, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                }
                if (compute_grad_bias && bias) {
                    constexpr int BLOCK_SIZE = 256;
                    int threads_per_block = BLOCK_SIZE;
                    int num_blocks = out_features;
                    ReduceBiasKernel<BLOCK_SIZE><<<num_blocks, threads_per_block, 0, hip_stream>>>(
                        static_cast<const hip_bfloat16 *>(grad_output_promoted->DataPtr()),
                        static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
                }
            }),
            DataType::kBFLOAT16)
    }

    return {grad_input, grad_weight, grad_bias};
}

std::shared_ptr<Tensor> LinearBackwardInput(const std::shared_ptr<Tensor> &weight,
                                            const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                            int64_t in_features, int64_t out_features,
                                            const std::vector<int64_t> &input_dims) {
    auto [grad_input, grad_weight, grad_bias]
        = LinearBackward(nullptr, weight, transpose, in_features, out_features, input_dims, grad_output, false,
                         LinearGradFlags{.input = true});
    return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                             int64_t in_features, int64_t out_features) {
    auto [grad_input, grad_weight, grad_bias]
        = LinearBackward(input, nullptr, transpose, in_features, out_features, input->Dims(), grad_output, false,
                         LinearGradFlags{.weight = true});
    return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
    auto [grad_input, grad_weight, grad_bias] = LinearBackward(
        nullptr, nullptr, true, 0, out_features, grad_output->Dims(), grad_output, true, LinearGradFlags{.bias = true});
    return grad_bias;
}
}

#define REGISTER_HIP_LINEAR_KERNEL(kernel_name)                                                                        \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_LINEAR_KERNEL(MatmulForward)
REGISTER_HIP_LINEAR_KERNEL(MatmulBackwardInput)
REGISTER_HIP_LINEAR_KERNEL(MatmulBackwardOther)
REGISTER_HIP_LINEAR_KERNEL(LinearForward)
REGISTER_HIP_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_HIP_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_HIP_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_HIP_LINEAR_KERNEL
