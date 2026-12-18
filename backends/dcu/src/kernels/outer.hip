#include <memory>
#include <tuple>
#include <vector>

#include <hipblas/hipblas.h>

#include "glog/logging.h"

#include "common/common_dcu.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "runtime/dcu_dispatch.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
std::shared_ptr<Tensor> OuterForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {

    const auto &in_dims = input->Dims();
    const auto &ot_dims = other->Dims();
    CHECK_EQ(in_dims.size(), 1);
    CHECK_EQ(ot_dims.size(), 1);

    const int64_t M = in_dims[0];
    const int64_t N = ot_dims[0];

    auto output = std::make_shared<Tensor>(std::vector<int64_t>{M, N}, input->Dtype(), input->GetDevice());

    auto device = input->GetDevice();
    float alpha = 1.0f;
    float beta = 0.0f;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    switch (input->Dtype()) {
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, 1, &alpha,
                                                     static_cast<const float *>(other->DataPtr()), N,
                                                     static_cast<const float *>(input->DataPtr()), 1, &beta,
                                                     static_cast<float *>(output->DataPtr()), N));
                      }),
                      DataType::kFLOAT32)
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, 1, &alpha,
                                                      other->DataPtr(), HIPBLAS_R_16B, N, input->DataPtr(),
                                                      HIPBLAS_R_16B, 1, &beta, output->DataPtr(), HIPBLAS_R_16B, N,
                                                      HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                      }),
                      DataType::kBFLOAT16)
    }

    return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> OuterBackward(const std::shared_ptr<Tensor> &input,
                                                                           const std::shared_ptr<Tensor> &other,
                                                                           const std::shared_ptr<Tensor> &grad_output) {
    const int64_t M = input->Dims()[0];
    const int64_t N = other->Dims()[0];
    CHECK_EQ(grad_output->Dims().size(), 2);
    CHECK_EQ(grad_output->Dims()[0], M);
    CHECK_EQ(grad_output->Dims()[1], N);

    auto input_dtype = input->Dtype();
    auto other_dtype = other->Dtype();
    auto grad_output_dtype = grad_output->Dtype();

    DataType promoted_type = PromoteDataTypes(input_dtype, other_dtype);

    auto input_promoted = input_dtype == promoted_type ? input : std::make_shared<Tensor>(input->To(promoted_type));
    auto other_promoted = other_dtype == promoted_type ? other : std::make_shared<Tensor>(other->To(promoted_type));
    auto grad_output_promoted
        = grad_output_dtype == promoted_type ? grad_output : std::make_shared<Tensor>(grad_output->To(promoted_type));

    auto output_dtype = (promoted_type == DataType::kBFLOAT16) ? DataType::kFLOAT32 : promoted_type;
    auto grad_input = std::make_shared<Tensor>(std::vector<int64_t>{M}, output_dtype, grad_output->GetDevice());
    auto grad_other = std::make_shared<Tensor>(std::vector<int64_t>{N}, output_dtype, grad_output->GetDevice());

    core::dcu::DispatchDcuFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        promoted_type,
        [=]<typename T>() {
            grad_input->Fill(0.0);
            grad_other->Fill(0.0);
        },
        "HIP OuterBackward");

    auto device = input->GetDevice();
    float alpha = 1.0f;
    float beta = 0.0f;
    hipblasHandle_t handle = dynamic_cast<infini_train::core::dcu::DcuBlasHandle *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
                                 ->hipblas_handle();

    switch (promoted_type) {
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasSgemv(handle, HIPBLAS_OP_T, N, M, &alpha,
                                                     static_cast<const float *>(grad_output_promoted->DataPtr()), N,
                                                     static_cast<const float *>(other_promoted->DataPtr()), 1, &beta,
                                                     static_cast<float *>(grad_input->DataPtr()), 1));

                          HIPBLAS_CHECK(hipblasSgemv(handle, HIPBLAS_OP_N, N, M, &alpha,
                                                     static_cast<const float *>(grad_output_promoted->DataPtr()), N,
                                                     static_cast<const float *>(input_promoted->DataPtr()), 1, &beta,
                                                     static_cast<float *>(grad_other->DataPtr()), 1));
                      }),
                      DataType::kFLOAT32)
        DISPATCH_CASE(WRAP({
                          HIPBLAS_CHECK(hipblasGemmEx(
                              handle, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, M, N, &alpha, other_promoted->DataPtr(),
                              HIPBLAS_R_16B, 1, grad_output_promoted->DataPtr(), HIPBLAS_R_16B, N, &beta,
                              grad_input->DataPtr(), HIPBLAS_R_32F, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                          HIPBLAS_CHECK(hipblasGemmEx(
                              handle, HIPBLAS_OP_N, HIPBLAS_OP_T, 1, N, M, &alpha, input_promoted->DataPtr(),
                              HIPBLAS_R_16B, 1, grad_output_promoted->DataPtr(), HIPBLAS_R_16B, N, &beta,
                              grad_other->DataPtr(), HIPBLAS_R_32F, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                      }),
                      DataType::kBFLOAT16)
    }

    return {grad_input, grad_other};
}

}

#define REGISTER_HIP_OUTER_KERNEL(kernel_name)                                                                         \
    REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, kernel_name,                                       \
                    infini_train::kernels::dcu::kernel_name)

REGISTER_HIP_OUTER_KERNEL(OuterForward)
REGISTER_HIP_OUTER_KERNEL(OuterBackward)

#undef REGISTER_HIP_OUTER_KERNEL
