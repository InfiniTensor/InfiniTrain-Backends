#include "kernels/common/gemm.h"

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"

#include "common/common_dcu.h"
#include "runtime/dcu_runtime_common.h"

namespace infini_train::kernels::dcu {
namespace {

hipblasOperation_t ToHipblasOperation(GemmTranspose transpose) {
    switch (transpose) {
    case GemmTranspose::kNoTranspose:
        return HIPBLAS_OP_N;
    case GemmTranspose::kTranspose:
        return HIPBLAS_OP_T;
    }
    LOG(FATAL) << "Gemm: unsupported transpose flag " << static_cast<int>(transpose);
    return HIPBLAS_OP_N;
}

hipblasDatatype_t ToHipblasDataType(DataType dtype) {
    switch (dtype) {
    case DataType::kFLOAT32:
        return HIPBLAS_R_32F;
    case DataType::kBFLOAT16:
        return HIPBLAS_R_16B;
    default:
        LOG(FATAL) << "Gemm: unsupported DataType " << static_cast<int>(dtype);
        return HIPBLAS_R_32F;
    }
}

}

void Gemm(Device device, GemmParams params) {
    const auto handle
        = dynamic_cast<core::dcu::DcuBlasHandle *>(core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device))
              ->hipblas_handle();
    CHECK_GT(params.batch_count, 0);
    if (params.batch_count == 1) {
        DCHECK_EQ(params.stride_a, 0LL);
        DCHECK_EQ(params.stride_b, 0LL);
        DCHECK_EQ(params.stride_c, 0LL);
    }

    const auto trans_a = ToHipblasOperation(params.trans_a);
    const auto trans_b = ToHipblasOperation(params.trans_b);
    const auto input_type = ToHipblasDataType(params.input_dtype);
    const auto output_type = ToHipblasDataType(params.output_dtype);
    if (params.batch_count == 1) {
        HIPBLAS_CHECK(hipblasGemmEx(handle, trans_a, trans_b, params.m, params.n, params.k, &params.alpha, params.A,
                                    input_type, params.lda, params.B, input_type, params.ldb, &params.beta, params.C,
                                    output_type, params.ldc, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    } else {
        HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
            handle, trans_a, trans_b, params.m, params.n, params.k, &params.alpha, params.A, input_type, params.lda,
            params.stride_a, params.B, input_type, params.ldb, params.stride_b, &params.beta, params.C, output_type,
            params.ldc, params.stride_c, params.batch_count, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Gemm, infini_train::kernels::dcu::Gemm)

}
