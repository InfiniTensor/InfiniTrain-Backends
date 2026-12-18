#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::Dispatcher;
using infini_train::Tensor;

Device Dcu() { return Device(Device::DeviceType::kPrivateUse1, 0); }

void Synchronize() {
    auto *impl = infini_train::core::GetDeviceGuardImpl(Dcu().type());
    impl->SynchronizeStream(impl->GetStream(Dcu()));
}

std::shared_ptr<Tensor> Values(const std::vector<float> &values, const std::vector<int64_t> &dims, DataType dtype) {
    auto host = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, Device());
    auto device = std::make_shared<Tensor>(host->To(Dcu()));
    auto result = dtype == DataType::kFLOAT32 ? device : std::make_shared<Tensor>(device->To(dtype));
    Synchronize();
    return result;
}

std::vector<float> HostFloat(const std::shared_ptr<Tensor> &tensor) {
    auto fp32
        = tensor->Dtype() == DataType::kFLOAT32 ? tensor : std::make_shared<Tensor>(tensor->To(DataType::kFLOAT32));
    auto host = fp32->To(Device());
    Synchronize();
    const auto *data = static_cast<const float *>(host.DataPtr());
    return {data, data + host.NumElements()};
}

std::vector<int64_t> HostIndex(const std::shared_ptr<Tensor> &tensor) {
    auto host = tensor->To(Device());
    Synchronize();
    const auto *data = static_cast<const int64_t *>(host.DataPtr());
    return {data, data + host.NumElements()};
}

struct Row {
    std::array<float, 8> values;
    std::array<int64_t, 8> largest;
    std::array<int64_t, 8> smallest;
};

Row AllNaN() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return {{{nan, nan, nan, nan, nan, nan, nan, nan}}, {{0, 1, 2, 3, 4, 5, 6, 7}}, {{0, 1, 2, 3, 4, 5, 6, 7}}};
}

Row Mixed() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    return {{{3.0f, nan, -inf, 5.0f, nan, inf, 5.0f, inf}}, {{1, 4, 5, 7, 3, 6, 0, 2}}, {{2, 0, 3, 6, 5, 7, 1, 4}}};
}

Row Equal() {
    return {{{-2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f}},
            {{0, 1, 2, 3, 4, 5, 6, 7}},
            {{0, 1, 2, 3, 4, 5, 6, 7}}};
}

Row InfinityTies() {
    const float inf = std::numeric_limits<float>::infinity();
    return {{{inf, -inf, 7.0f, 7.0f, inf, -inf, 0.0f, -0.0f}}, {{0, 4, 2, 3, 6, 7, 1, 5}}, {{1, 5, 6, 7, 2, 3, 0, 4}}};
}

Row Finite() {
    return {{{2.0f, 1.0f, 4.0f, 3.0f, 6.0f, 5.0f, 8.0f, 7.0f}}, {{6, 7, 4, 5, 2, 3, 0, 1}}, {{1, 0, 3, 2, 5, 4, 7, 6}}};
}

Row NaNAndFiniteTies() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    return {{{nan, -1.0f, -1.0f, 0.0f, 1.0f, inf, -inf, nan}}, {{0, 7, 5, 4, 3, 1, 2, 6}}, {{6, 1, 2, 3, 4, 5, 0, 7}}};
}

void CheckTopK(const std::vector<Row> &rows, int64_t outer_size, int64_t inner_size, int64_t topk, int64_t dim,
               bool largest, DataType dtype) {
    infini_train::core::DeviceGuard guard(Dcu());
    ASSERT_EQ(static_cast<int64_t>(rows.size()), outer_size * inner_size);
    const std::vector<int64_t> input_dims{outer_size, 8, inner_size};
    const std::vector<int64_t> output_dims{outer_size, topk, inner_size};
    std::vector<float> input_values(static_cast<size_t>(outer_size * 8 * inner_size));
    std::vector<int64_t> expected_indices(static_cast<size_t>(outer_size * topk * inner_size));
    std::vector<float> expected_values(expected_indices.size());
    std::vector<float> upstream(expected_indices.size());
    std::vector<float> expected_gradient(input_values.size(), 0.0f);
    for (int64_t outer = 0; outer < outer_size; ++outer) {
        for (int64_t inner = 0; inner < inner_size; ++inner) {
            const auto &row = rows[static_cast<size_t>(outer * inner_size + inner)];
            for (int64_t axis = 0; axis < 8; ++axis) {
                input_values[static_cast<size_t>((outer * 8 + axis) * inner_size + inner)] = row.values[axis];
            }
            const auto &order = largest ? row.largest : row.smallest;
            for (int64_t selected = 0; selected < topk; ++selected) {
                const auto offset = static_cast<size_t>((outer * topk + selected) * inner_size + inner);
                const int64_t index = order[selected];
                expected_indices[offset] = index;
                expected_values[offset] = row.values[index];
                upstream[offset] = static_cast<float>(offset + 1) * (offset % 2 == 0 ? 0.25f : -0.25f);
                expected_gradient[static_cast<size_t>((outer * 8 + index) * inner_size + inner)] = upstream[offset];
            }
        }
    }
    auto input = Values(input_values, input_dims, dtype);
    auto outputs = Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>({Dcu().type(), "TopKForward"},
                                                                                     input, topk, dim, largest, true);
    ASSERT_EQ(outputs.size(), 2u);
    ASSERT_EQ(outputs[0]->Dims(), output_dims);
    ASSERT_EQ(outputs[1]->Dims(), output_dims);
    ASSERT_EQ(outputs[0]->Dtype(), dtype);
    ASSERT_EQ(outputs[1]->Dtype(), DataType::kINT64);
    const auto actual_indices = HostIndex(outputs[1]);
    const auto actual_values = HostFloat(outputs[0]);
    ASSERT_EQ(actual_indices.size(), expected_indices.size());
    ASSERT_EQ(actual_values.size(), expected_values.size());
    for (size_t offset = 0; offset < expected_indices.size(); ++offset) {
        SCOPED_TRACE(::testing::Message() << "offset=" << offset << " largest=" << largest << " dim=" << dim);
        ASSERT_GE(actual_indices[offset], 0);
        ASSERT_LT(actual_indices[offset], 8);
        ASSERT_EQ(actual_indices[offset], expected_indices[offset]);
        if (std::isnan(expected_values[offset])) {
            EXPECT_TRUE(std::isnan(actual_values[offset]));
        } else {
            EXPECT_EQ(actual_values[offset], expected_values[offset]);
            if (expected_values[offset] == 0.0f) {
                EXPECT_EQ(std::signbit(actual_values[offset]), std::signbit(expected_values[offset]));
            }
        }
    }
    auto grad_values = Values(upstream, output_dims, dtype);
    auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({Dcu().type(), "TopKBackward"}, grad_values,
                                                                           outputs[1], input_dims, dim);
    ASSERT_EQ(grad_input->Dims(), input_dims);
    ASSERT_EQ(grad_input->Dtype(), dtype);
    const auto actual_gradient = HostFloat(grad_input);
    ASSERT_EQ(actual_gradient.size(), expected_gradient.size());
    for (size_t offset = 0; offset < expected_gradient.size(); ++offset) {
        SCOPED_TRACE(::testing::Message() << "gradient offset=" << offset << " largest=" << largest << " dim=" << dim);
        EXPECT_EQ(actual_gradient[offset], expected_gradient[offset]);
    }
}

class TinyMixtralTopKRegression : public ::testing::TestWithParam<DataType> {};

TEST_P(TinyMixtralTopKRegression, AllNaNHasCompleteIndicesAndExactGradient) {
    for (bool largest : {false, true}) {
        CheckTopK({AllNaN()}, 1, 1, 8, 1, largest, GetParam());
        CheckTopK({AllNaN()}, 1, 1, 2, 1, largest, GetParam());
    }
}

TEST_P(TinyMixtralTopKRegression, NaNsOrderBeforeOrAfterFiniteWithStableTies) {
    for (bool largest : {false, true}) {
        CheckTopK({Mixed()}, 1, 1, 8, 1, largest, GetParam());
        CheckTopK({NaNAndFiniteTies()}, 1, 1, 2, 1, largest, GetParam());
    }
}

TEST_P(TinyMixtralTopKRegression, EqualAndInfiniteValuesUseAscendingSourceIndices) {
    for (bool largest : {false, true}) {
        CheckTopK({Equal()}, 1, 1, 8, 1, largest, GetParam());
        CheckTopK({InfinityTies()}, 1, 1, 8, 1, largest, GetParam());
    }
}

TEST_P(TinyMixtralTopKRegression, ArbitraryAxisTopTwoScattersEveryGradientExactly) {
    const std::vector<Row> rows{AllNaN(), Mixed(), Equal(), InfinityTies(), Finite(), NaNAndFiniteTies()};
    for (bool largest : {false, true}) {
        CheckTopK(rows, 2, 3, 2, 1, largest, GetParam());
        CheckTopK(rows, 2, 3, 2, -2, largest, GetParam());
    }
}

INSTANTIATE_TEST_SUITE_P(Dcu, TinyMixtralTopKRegression, ::testing::Values(DataType::kFLOAT32, DataType::kBFLOAT16),
                         [](const ::testing::TestParamInfo<DataType> &info) {
                             return info.param == DataType::kFLOAT32 ? std::string("FP32") : std::string("BF16");
                         });
}
