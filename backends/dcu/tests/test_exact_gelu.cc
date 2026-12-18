#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "gtest/gtest.h"

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::Dispatcher;
using infini_train::Tensor;

Device Dcu() { return Device(Device::DeviceType::kPrivateUse1, 0); }

std::shared_ptr<Tensor> Values(const std::vector<float> &values, DataType dtype) {
    auto host = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{static_cast<int64_t>(values.size())},
                                         DataType::kFLOAT32, Device());
    auto device = std::make_shared<Tensor>(host->To(Dcu()));
    return dtype == DataType::kFLOAT32 ? device : std::make_shared<Tensor>(device->To(dtype));
}

std::vector<float> Host(const std::shared_ptr<Tensor> &value) {
    auto dense = value->Contiguous();
    auto fp32 = dense->Dtype() == DataType::kFLOAT32 ? dense : std::make_shared<Tensor>(dense->To(DataType::kFLOAT32));
    auto host = fp32->To(Device());
    auto *impl = infini_train::core::GetDeviceGuardImpl(Dcu().type());
    impl->SynchronizeStream(impl->GetStream(Dcu()));
    const auto *data = static_cast<const float *>(host.DataPtr());
    return {data, data + host.NumElements()};
}

class ExactGELUTest : public ::testing::TestWithParam<DataType> {};

TEST_P(ExactGELUTest, ForwardAndDerivativeMatchErfDefinition) {
    const auto dtype = GetParam();
    std::vector<float> values;
    std::vector<float> upstream;
    for (int index = -64; index <= 64; ++index) {
        values.push_back(index / 16.0f);
        upstream.push_back(index % 3 == 0 ? -0.75f : 1.25f);
    }
    auto input = Values(values, dtype);
    auto grad = Values(upstream, dtype);
    auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({Dcu().type(), "DcuExactGELUForward"}, input);
    auto backward
        = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({Dcu().type(), "DcuExactGELUBackward"}, input, grad);
    const auto actual = Host(output);
    const auto actual_backward = Host(backward);
    const auto quantized_input = Host(input);
    std::vector<float> expected(values.size());
    std::vector<float> expected_backward(values.size());
    for (size_t index = 0; index < values.size(); ++index) {
        const double value = quantized_input[index];
        const double cdf = 0.5 * (1.0 + std::erf(value / std::sqrt(2.0)));
        expected[index] = static_cast<float>(value * cdf);
        expected_backward[index] = static_cast<float>(
            upstream[index] * (cdf + value * std::exp(-0.5 * value * value) / std::sqrt(2.0 * std::acos(-1.0))));
    }
    if (dtype == DataType::kBFLOAT16) {
        expected = Host(Values(expected, dtype));
        expected_backward = Host(Values(expected_backward, dtype));
    }
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_EQ(actual_backward.size(), expected_backward.size());
    for (size_t index = 0; index < values.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "x=" << values[index]);
        const double forward_atol = dtype == DataType::kFLOAT32 ? 3e-7 : 4e-5;
        const double backward_atol = dtype == DataType::kFLOAT32 ? 4e-7 : 4e-5;
        EXPECT_NEAR(actual[index], expected[index], forward_atol);
        EXPECT_NEAR(actual_backward[index], expected_backward[index], backward_atol);
    }
}

TEST_P(ExactGELUTest, EmptyTensorsAvoidKernelLaunch) {
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{0}, GetParam(), Dcu());
    auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({Dcu().type(), "DcuExactGELUForward"}, input);
    auto backward
        = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({Dcu().type(), "DcuExactGELUBackward"}, input, input);
    EXPECT_EQ(output->NumElements(), 0u);
    EXPECT_EQ(backward->NumElements(), 0u);
    EXPECT_EQ(output->Dtype(), GetParam());
}

INSTANTIATE_TEST_SUITE_P(Dcu, ExactGELUTest, ::testing::Values(DataType::kFLOAT32, DataType::kBFLOAT16));
}
