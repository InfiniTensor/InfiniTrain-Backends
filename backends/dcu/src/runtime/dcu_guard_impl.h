#pragma once

#include <mutex>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"

namespace infini_train::core {
class Stream;
class BlasHandle;
}

namespace infini_train::core::dcu {

class DcuGuardImpl final : public DeviceGuardImpl {
public:
    static void InitSingleStream(Device device);

    static void InitSingleHandle(Device device);

    DcuGuardImpl() = default;
    void Initialize() override;

    Device GetDevice() const override;

    void SetDevice(Device device) const override;

    int DeviceCount() const override;

    Device::DeviceType Type() const override;

    Stream *GetStream(Device device) const override;

    Stream *CreateStream(Device device) const override;

    Stream *CreateStreamWithPriority(Device device, int priority) const override;

    void DestroyStream(Stream *stream) const override;

    void GetStreamPriorityRange(int *low, int *high) const override;

    void EventCreate(Event **event) const override;

    void EventCreateWithFlags(Event **event, EventFlag flags) const override;

    void EventDestroy(Event *event) const override;

    void EventRecord(Event *event, Stream *stream) const override;

    void StreamWaitEvent(Stream *stream, Event *event, uint32_t flags) const override;

    RuntimeStatus EventSynchronize(Event *event) const override;

    RuntimeStatus EventQuery(Event *event) const override;

    float EventElapsedTime(Event *start_event, Event *stop_event) const override;

    void SynchronizeDevice(Device device) const override;
    void SynchronizeStream(Stream *stream) const override;

    BlasHandle *GetBlasHandle(Device device) const override;

    void Malloc(void **dev_ptr, size_t size) override;

    void MallocAsync(void **dev_ptr, size_t size, Stream *stream) override;

    void Free(void *dev_ptr) override;

    void FreeAsync(void *dev_ptr, Stream *stream) override;

    void Memcpy(void *dst, const void *src, size_t count, MemcpyKind kind) override;

    void MemcpyAsync(void *dst, const void *src, size_t count, MemcpyKind kind, Stream *stream) override;

    void ResetMemPoolHighWatermarks(Device device) const override;

    std::pair<size_t, size_t> GetMemPoolPeakMB(Device device) const override;

private:
    std::once_flag initialize_flag_;
};

}
