#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"

namespace {
using infini_train::Device;
using infini_train::core::DeviceGuard;
using infini_train::core::GetDeviceGuardImpl;
using infini_train::core::MemcpyKind;

TEST(DcuHostTransfers, PageableCheckpointSizedReadback) {
    constexpr std::size_t bytes = 128ULL * 1024 * 1024 + 37;
    constexpr std::size_t offset = 17;
    constexpr std::uint8_t guard_byte = 0xa5;
    const Device device(Device::DeviceType::kPrivateUse1, 0);
    DeviceGuard guard(device);
    auto *impl = GetDeviceGuardImpl(device.type());
    auto *stream = impl->CreateStreamWithPriority(device, 0);
    void *producer = nullptr;
    void *snapshot = nullptr;
    impl->Malloc(&producer, bytes);
    impl->Malloc(&snapshot, bytes);

    std::vector<std::uint8_t> expected(bytes);
    std::vector<std::uint8_t> pageable(bytes + 2 * offset, guard_byte);
    auto *destination = pageable.data() + offset;
    auto verify = [&] {
        EXPECT_EQ(std::memcmp(destination, expected.data(), bytes), 0);
        auto intact = [=](std::uint8_t value) { return value == guard_byte; };
        EXPECT_TRUE(std::all_of(pageable.begin(), pageable.begin() + offset, intact));
        EXPECT_TRUE(std::all_of(pageable.end() - offset, pageable.end(), intact));
    };
    std::uint32_t state = 0x12345678U;
    for (int pass = 0; pass < 3; ++pass) {
        SCOPED_TRACE(pass);
        for (auto &byte : expected) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            byte = static_cast<std::uint8_t>(state);
        }
        constexpr std::size_t upload_size = 1024 * 1024;
        for (std::size_t pos = 0; pos < bytes; pos += upload_size) {
            impl->MemcpyAsync(static_cast<std::uint8_t *>(producer) + pos, expected.data() + pos,
                              std::min(upload_size, bytes - pos), MemcpyKind::kH2D, stream);
        }
        impl->MemcpyAsync(snapshot, producer, bytes, MemcpyKind::kD2D, stream);
        impl->MemcpyAsync(destination, snapshot, bytes, MemcpyKind::kD2H, stream);
        verify();

        std::fill(pageable.begin(), pageable.end(), guard_byte);
        impl->Memcpy(destination, producer, bytes, MemcpyKind::kD2H);
        verify();
    }

    impl->DestroyStream(stream);
    impl->Free(snapshot);
    impl->Free(producer);
}
}
