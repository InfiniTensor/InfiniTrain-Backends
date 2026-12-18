#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "gtest/gtest.h"

namespace {
using namespace infini_train;
using TensorPtr = std::shared_ptr<Tensor>;

Device Dcu(int index = 0) { return Device(Device::DeviceType::kPrivateUse1, index); }

TensorPtr Values(const std::vector<float> &values, const std::vector<int64_t> &shape,
                 DataType dtype = DataType::kFLOAT32, int index = 0) {
    auto host = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, Device());
    auto result = std::make_shared<Tensor>(host->To(Dcu(index)));
    if (dtype != DataType::kFLOAT32) {
        result = std::make_shared<Tensor>(result->To(dtype));
    }
    return result;
}

std::vector<float> HostValues(const TensorPtr &value) {
    auto fp32 = value->Dtype() == DataType::kFLOAT32 ? value : std::make_shared<Tensor>(value->To(DataType::kFLOAT32));
    auto cpu = fp32->To(Device());
    auto *runtime = core::GetDeviceGuardImpl(value->GetDevice().type());
    runtime->SynchronizeStream(runtime->GetStream(value->GetDevice()));
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    return {data, data + cpu.NumElements()};
}

TensorPtr Gather(const std::vector<TensorPtr> &inputs, Device target, int64_t axis) {
    return Dispatcher::Instance().Call<TensorPtr>({Dcu().type(), "CommGather"}, inputs, target, axis);
}

std::vector<TensorPtr> Scatter(const TensorPtr &input, const std::vector<Device> &targets, int64_t axis) {
    return Dispatcher::Instance().Call<std::vector<TensorPtr>>({Dcu().type(), "CommScatter"}, input, targets, axis);
}

TEST(DcuCommContract, GatherPreservesLogicalAxisAndNormalizesNegativeAxis) {
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        auto left = Values({1, 2, 3, 4, 5, 6}, {2, 3}, dtype);
        auto right = Values({7, 8, 9, 10, 11, 12}, {2, 3}, dtype);
        for (const int64_t axis : {int64_t{1}, int64_t{-1}}) {
            auto output = Gather({left, right}, Dcu(), axis);
            EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 6}));
            EXPECT_EQ(output->Dtype(), dtype);
            EXPECT_EQ(HostValues(output), (std::vector<float>{1, 2, 3, 7, 8, 9, 4, 5, 6, 10, 11, 12}));
        }
        auto output = Gather({left, right}, Dcu(), 0);
        EXPECT_EQ(output->Dims(), (std::vector<int64_t>{4, 3}));
        EXPECT_EQ(HostValues(output), (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    }
}

TEST(DcuCommContract, ScatterAndItsGatherInversePreserveEveryElement) {
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        auto input = Values({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4}, dtype);
        input->set_requires_grad(true);
        for (const int64_t axis : {int64_t{1}, int64_t{-1}}) {
            auto parts = Scatter(input, {Dcu(), Dcu()}, axis);
            ASSERT_EQ(parts.size(), 2u);
            EXPECT_EQ(parts[0]->Dims(), (std::vector<int64_t>{2, 2}));
            EXPECT_EQ(parts[1]->Dims(), (std::vector<int64_t>{2, 2}));
            EXPECT_EQ(HostValues(parts[0]), (std::vector<float>{1, 2, 5, 6}));
            EXPECT_EQ(HostValues(parts[1]), (std::vector<float>{3, 4, 7, 8}));
            auto reconstructed = Gather(parts, Dcu(), axis);
            EXPECT_EQ(reconstructed->Dims(), input->Dims());
            EXPECT_EQ(HostValues(reconstructed), HostValues(input));
            for (const auto &part : parts) {
                EXPECT_FALSE(part->requires_grad());
                EXPECT_EQ(part->grad_fn(), nullptr);
                EXPECT_EQ(part->grad(), nullptr);
            }
            EXPECT_EQ(reconstructed->grad_fn(), nullptr);
        }
    }
}

TEST(DcuCommContract, ThreeDimensionalNegativeAxisPreservesPlaneOrder) {
    auto left = Values({1, 2, 3, 4}, {2, 2, 1});
    auto right = Values({5, 6, 7, 8}, {2, 2, 1});
    auto output = Gather({left, right}, Dcu(), -1);
    EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 2, 2}));
    EXPECT_EQ(HostValues(output), (std::vector<float>{1, 5, 2, 6, 3, 7, 4, 8}));
}

TEST(DcuCommContract, ByteCopiesPreserveInt64BeyondFloatPrecision) {
    const std::vector<int64_t> values
        = {(int64_t{1} << 50) + 3, -(int64_t{1} << 49) + 5, (int64_t{1} << 45) + 7, -(int64_t{1} << 40) + 9};
    auto host = std::make_shared<Tensor>(std::vector<int64_t>{2, 2}, DataType::kINT64, Device());
    std::copy(values.begin(), values.end(), static_cast<int64_t *>(host->DataPtr()));
    auto input = std::make_shared<Tensor>(host->To(Dcu()));
    auto output = Gather(Scatter(input, {Dcu(), Dcu()}, -1), Dcu(), -1);
    auto cpu = output->To(Device());
    EXPECT_EQ(output->Dtype(), DataType::kINT64);
    EXPECT_EQ(output->Dims(), input->Dims());
    const auto *actual = static_cast<const int64_t *>(cpu.DataPtr());
    for (size_t index = 0; index < values.size(); ++index) { EXPECT_EQ(actual[index], values[index]); }
}

TEST(DcuCommContract, ZeroSizedDimensionsNeedNoKernelLaunch) {
    for (const auto shape : {std::vector<int64_t>{2, 0}, std::vector<int64_t>{0, 4}}) {
        auto empty = std::make_shared<Tensor>(shape, DataType::kFLOAT32, Dcu());
        auto parts = Scatter(empty, {Dcu(), Dcu()}, -1);
        ASSERT_EQ(parts.size(), 2u);
        for (const auto &part : parts) { EXPECT_EQ(part->NumElements(), 0u); }
        auto gathered = Gather(parts, Dcu(), -1);
        EXPECT_EQ(gathered->Dims(), shape);
        EXPECT_EQ(gathered->NumElements(), 0u);
    }
}

TEST(DcuCommContract, InvalidInputsFailBeforeDeviceWork) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto input = Values({1, 2, 3, 4, 5, 6}, {2, 3});
    auto wrong_shape = Values({1, 2}, {2, 1});
    auto wrong_dtype = Values({1, 2, 3, 4, 5, 6}, {2, 3}, DataType::kBFLOAT16);
    EXPECT_DEATH(Gather({}, Dcu(), 0), "requires input tensors");
    EXPECT_DEATH(Gather({input, wrong_shape}, Dcu(), 1), "equal-shaped");
    EXPECT_DEATH(Gather({input, wrong_dtype}, Dcu(), 1), "dtypes must match");
    EXPECT_DEATH(Gather({input}, Dcu(), -3), "dimension out of range");
    EXPECT_DEATH(Gather({input}, Device(), 0), "requires a DCU device");
    EXPECT_DEATH(Scatter(input, {}, 0), "requires destination devices");
    EXPECT_DEATH(Scatter(input, {Dcu(), Dcu()}, -3), "dimension out of range");
    EXPECT_DEATH(Scatter(input, {Dcu(), Dcu()}, 1), "evenly divisible");
}

TEST(DcuCommMultiDevice, ScatterGatherCopyAcrossBothDeviceDirections) {
    ASSERT_GE(core::GetDeviceGuardImpl(Dcu().type())->DeviceCount(), 2)
        << "Cross-device communication acceptance requires two visible DCUs";
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        for (const int source : {0, 1}) {
            auto input = Values({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4}, dtype, source);
            auto parts = Scatter(input, {Dcu(0), Dcu(1)}, -1);
            EXPECT_EQ(parts[0]->GetDevice(), Dcu(0));
            EXPECT_EQ(parts[1]->GetDevice(), Dcu(1));
            auto gathered = Gather(parts, Dcu(1 - source), 1);
            EXPECT_EQ(gathered->GetDevice(), Dcu(1 - source));
            EXPECT_EQ(gathered->Dims(), input->Dims());
            EXPECT_EQ(HostValues(gathered), (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}));
        }
    }
}

TEST(DcuCommMultiDevice, BroadcastAndReductionUseDestinationOwnedCopies) {
    ASSERT_GE(core::GetDeviceGuardImpl(Dcu().type())->DeviceCount(), 2)
        << "Cross-device communication acceptance requires two visible DCUs";
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        auto input = Values({1, 2, 3, 4}, {2, 2}, dtype, 1);
        input->set_requires_grad(true);
        input->set_grad(Values({9, 9, 9, 9}, {2, 2}, dtype, 1));
        input->Fill(3);
        auto broadcast = Dispatcher::Instance().Call<std::vector<TensorPtr>>(
            {Dcu().type(), "CommBroadcast"}, std::vector<TensorPtr>{input}, std::vector<Device>{Dcu(0), Dcu(1)});
        input->Fill(8);
        ASSERT_EQ(broadcast.size(), 2u);
        for (const auto &copy : broadcast) {
            EXPECT_EQ(HostValues(copy), (std::vector<float>{3, 3, 3, 3}));
            EXPECT_EQ(copy->grad(), nullptr);
            EXPECT_EQ(copy->grad_fn(), nullptr);
        }
        auto other = Values({5, 5, 5, 5}, {2, 2}, dtype, 0);
        const std::vector<std::vector<TensorPtr>> gradients = {{other}, {broadcast[1]}};
        for (const int target : {0, 1}) {
            auto sum = Dispatcher::Instance().Call<std::vector<TensorPtr>>({Dcu().type(), "CommReduceAddCoalesced"},
                                                                           gradients, Dcu(target));
            ASSERT_EQ(sum.size(), 1u);
            EXPECT_EQ(sum[0]->GetDevice(), Dcu(target));
            EXPECT_EQ(HostValues(sum[0]), (std::vector<float>{8, 8, 8, 8}));
        }
    }
}
}
