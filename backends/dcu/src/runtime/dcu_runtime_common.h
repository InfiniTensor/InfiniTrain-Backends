#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "infini_train/include/core/runtime/runtime_common.h"

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::dcu {

class DcuEvent final : public Event {
public:
    explicit DcuEvent(EventFlag flags = EventFlag::kDefault);
    ~DcuEvent() override;

    hipEvent_t hip_event() const;

private:
    hipEvent_t event_ = nullptr;
};

class DcuStream : public Stream {
public:
    DcuStream();
    explicit DcuStream(int priority);

    ~DcuStream() override;

    hipStream_t hip_stream() const;

private:
    hipStream_t stream_ = nullptr;
};

class DcuBlasHandle : public BlasHandle {
public:
    explicit DcuBlasHandle(Stream *stream);

    ~DcuBlasHandle() override;

    hipblasHandle_t hipblas_handle() const;

private:
    hipblasHandle_t hipblas_handle_;
};

}
