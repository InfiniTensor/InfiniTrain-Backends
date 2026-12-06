#include "runtime/ascend_memory_pool.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "acl/acl.h"

#include "runtime/ascend_runtime.h"

namespace infini_train::core::ascend {
namespace {

constexpr size_t kBytesPerMB = 1024 * 1024;

struct MemoryBlock {
    void *ptr = nullptr;
    size_t capacity = 0;
    aclrtStream last_stream = nullptr;
    aclrtEvent reuse_event = nullptr;
    bool in_use = false;
    bool has_event = false;
};

struct DeviceMemoryPool {
    std::mutex mutex;
    std::shared_ptr<void> context;
    std::unordered_map<void *, std::unique_ptr<MemoryBlock>> blocks;
    std::multimap<size_t, void *> free_blocks;

    size_t live_bytes = 0;
    size_t live_peak_bytes = 0;
    size_t reserved_bytes = 0;
    size_t reserved_peak_bytes = 0;
};

} // namespace

namespace detail {

struct AscendMemoryPoolState {
    mutable std::mutex pools_mutex;
    std::map<int8_t, std::unique_ptr<DeviceMemoryPool>> pools;
};

} // namespace detail

namespace {

DeviceMemoryPool &GetDevicePool(detail::AscendMemoryPoolState &state, Device device) {
    std::lock_guard lock(state.pools_mutex);
    auto &pool = state.pools[device.index()];
    if (pool == nullptr) {
        pool = std::make_unique<DeviceMemoryPool>();
    }
    return *pool;
}

DeviceMemoryPool *FindDevicePool(detail::AscendMemoryPoolState &state, Device device) {
    std::lock_guard lock(state.pools_mutex);
    const auto it = state.pools.find(device.index());
    return it == state.pools.end() ? nullptr : it->second.get();
}

} // namespace

AscendMemoryPool::AscendMemoryPool() : impl_(std::make_unique<detail::AscendMemoryPoolState>()) {}

AscendMemoryPool::~AscendMemoryPool() = default;

void *AscendMemoryPool::Allocate(Device device, Stream *stream, size_t size) {
    if (size == 0) {
        return nullptr;
    }

    auto &pool = GetDevicePool(*impl_, device);
    std::lock_guard lock(pool.mutex);

    if (pool.context == nullptr) {
        pool.context = RetainAclContext(stream);
    }

    auto free_it = pool.free_blocks.lower_bound(size);
    if (free_it != pool.free_blocks.end()) {
        void *ptr = free_it->second;
        auto *block = pool.blocks.at(ptr).get();
        pool.free_blocks.erase(free_it);

        ScopedAclContext context_guard(pool.context.get());
        if (block->has_event && block->last_stream != GetAclStream(stream)) {
            INFINI_ASCEND_CHECK(aclrtStreamWaitEvent(GetAclStream(stream), block->reuse_event));
        }

        block->in_use = true;
        block->last_stream = GetAclStream(stream);
        pool.live_bytes += block->capacity;
        pool.live_peak_bytes = std::max(pool.live_peak_bytes, pool.live_bytes);
        return block->ptr;
    }

    void *ptr = nullptr;
    {
        ScopedAclContext context_guard(pool.context.get());
        INFINI_ASCEND_CHECK(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
    }

    auto block = std::make_unique<MemoryBlock>();
    block->ptr = ptr;
    block->capacity = size;
    block->last_stream = GetAclStream(stream);
    block->in_use = true;
    {
        ScopedAclContext context_guard(pool.context.get());
        INFINI_ASCEND_CHECK(aclrtCreateEventExWithFlag(&block->reuse_event, ACL_EVENT_SYNC));
    }

    pool.blocks.emplace(ptr, std::move(block));
    pool.live_bytes += size;
    pool.live_peak_bytes = std::max(pool.live_peak_bytes, pool.live_bytes);
    pool.reserved_bytes += size;
    pool.reserved_peak_bytes = std::max(pool.reserved_peak_bytes, pool.reserved_bytes);
    return ptr;
}

void AscendMemoryPool::Release(Device device, Stream *stream, void *ptr) {
    if (ptr == nullptr) {
        return;
    }

    auto *pool = FindDevicePool(*impl_, device);
    CHECK(pool != nullptr) << "Ascend memory pool is not initialized for the device";
    std::lock_guard lock(pool->mutex);

    const auto it = pool->blocks.find(ptr);
    CHECK(it != pool->blocks.end()) << "Attempted to free an unknown Ascend allocation";
    auto &block = it->second;
    CHECK(block->in_use) << "Attempted to free an Ascend allocation that is already free";

    {
        ScopedAclContext context_guard(pool->context.get());
        INFINI_ASCEND_CHECK(aclrtRecordEvent(block->reuse_event, GetAclStream(stream)));
    }

    block->in_use = false;
    block->last_stream = GetAclStream(stream);
    block->has_event = true;
    CHECK_GE(pool->live_bytes, block->capacity);
    pool->live_bytes -= block->capacity;
    pool->free_blocks.emplace(block->capacity, ptr);
}

void AscendMemoryPool::ResetHighWatermarks(Device device) const {
    auto *pool = FindDevicePool(*impl_, device);
    if (pool == nullptr) {
        return;
    }

    std::lock_guard lock(pool->mutex);
    pool->live_peak_bytes = pool->live_bytes;
    pool->reserved_peak_bytes = pool->reserved_bytes;
}

std::pair<size_t, size_t> AscendMemoryPool::GetPeakMB(Device device) const {
    auto *pool = FindDevicePool(*impl_, device);
    if (pool == nullptr) {
        return {0, 0};
    }

    std::lock_guard lock(pool->mutex);
    return {
        pool->live_peak_bytes / kBytesPerMB,
        pool->reserved_peak_bytes / kBytesPerMB,
    };
}

void AscendMemoryPool::ReleaseAll() {
    std::map<int8_t, std::unique_ptr<DeviceMemoryPool>> pools;
    {
        std::lock_guard lock(impl_->pools_mutex);
        pools.swap(impl_->pools);
    }

    for (auto &[device_index, pool] : pools) {
        if (pool->context == nullptr) {
            continue;
        }

        std::lock_guard lock(pool->mutex);
        ScopedAclContext context_guard(pool->context.get());
        INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());
        for (auto &[ptr, block] : pool->blocks) {
            INFINI_ASCEND_CHECK(aclrtDestroyEvent(block->reuse_event));
            INFINI_ASCEND_CHECK(aclrtFree(ptr));
        }
        pool->blocks.clear();
        pool->free_blocks.clear();
        pool->live_bytes = 0;
        pool->reserved_bytes = 0;
    }
}

} // namespace infini_train::core::ascend
