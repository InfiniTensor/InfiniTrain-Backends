#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::test::ExpectTensorFloatEqual;

Device DcuDevice() { return Device(Device::DeviceType::kPrivateUse1, 0); }

std::shared_ptr<Tensor> DeviceValues(const std::vector<float> &values, DataType dtype) {
    auto host = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{static_cast<int64_t>(values.size())},
                                         DataType::kFLOAT32, Device());
    auto device = std::make_shared<Tensor>(host->To(DcuDevice()));
    if (dtype == DataType::kFLOAT32) {
        return device;
    }
    return std::make_shared<Tensor>(device->To(dtype));
}

std::shared_ptr<Tensor> AsFloat32(const std::shared_ptr<Tensor> &tensor) {
    if (tensor->Dtype() == DataType::kFLOAT32) {
        return tensor;
    }
    return std::make_shared<Tensor>(tensor->To(DataType::kFLOAT32));
}

struct CastPair {
    DataType source;
    DataType destination;
    const char *name;
};

class DcuCastAlignmentTest : public ::testing::TestWithParam<CastPair> {};

TEST_P(DcuCastAlignmentTest, ConvertsAlignedAndOffsetViewsWithoutChangingSource) {
    const CastPair pair = GetParam();
    constexpr std::array<size_t, 9> lengths = {0, 1, 3, 4, 5, 17, 1023, 1024, 1025};
    constexpr size_t vector_elements = 4;
    constexpr size_t suffix_elements = 8;
    const size_t source_size = infini_train::kDataTypeToSize.at(pair.source);
    for (size_t offset = 0; offset <= vector_elements; ++offset) {
        for (size_t length : lengths) {
            SCOPED_TRACE(::testing::Message() << pair.name << " offset=" << offset << " length=" << length);
            std::vector<float> values(offset + length + suffix_elements);
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.25f;
            }
            auto source = DeviceValues(values, pair.source);
            ASSERT_EQ(reinterpret_cast<std::uintptr_t>(source->DataPtr()) % (source_size * vector_elements), 0u);
            auto view = std::make_shared<Tensor>(*source, offset * source_size,
                                                 std::vector<int64_t>{static_cast<int64_t>(length)});
            if (offset > 0 && offset < vector_elements) {
                ASSERT_NE(reinterpret_cast<std::uintptr_t>(view->DataPtr()) % (source_size * vector_elements), 0u);
            }
            auto canary = DeviceValues(std::vector<float>(16, 91.75f), DataType::kFLOAT32);
            auto converted = std::make_shared<Tensor>(view->To(pair.destination));
            EXPECT_EQ(converted->Dtype(), pair.destination);
            EXPECT_EQ(converted->GetDevice(), DcuDevice());
            ASSERT_EQ(converted->NumElements(), length);
            if (length != 0) {
                const std::vector<float> expected(values.begin() + offset, values.begin() + offset + length);
                ExpectTensorFloatEqual(AsFloat32(converted), expected);
            }
            ExpectTensorFloatEqual(AsFloat32(source), values);
            ExpectTensorFloatEqual(canary, 91.75f);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Dcu, DcuCastAlignmentTest,
                         ::testing::Values(CastPair{DataType::kBFLOAT16, DataType::kFLOAT32, "Bfloat16ToFloat32"},
                                           CastPair{DataType::kFLOAT16, DataType::kFLOAT32, "Float16ToFloat32"},
                                           CastPair{DataType::kFLOAT32, DataType::kBFLOAT16, "Float32ToBfloat16"},
                                           CastPair{DataType::kFLOAT32, DataType::kFLOAT16, "Float32ToFloat16"}),
                         [](const ::testing::TestParamInfo<CastPair> &info) { return std::string(info.param.name); });

TEST(DcuCastScalarRegression, OffsetBoolConversionAndZeroLengthView) {
    auto source = DeviceValues({3.0f, 0.0f, -2.0f, 1.0f, 0.0f, -1.0f, 7.0f}, DataType::kBOOL);
    auto view = std::make_shared<Tensor>(*source, 1, std::vector<int64_t>{5});
    auto converted = std::make_shared<Tensor>(view->To(DataType::kFLOAT32));
    ExpectTensorFloatEqual(converted, {0.0f, 1.0f, 1.0f, 0.0f, 1.0f});
    ExpectTensorFloatEqual(AsFloat32(source), {1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f});
    auto empty = std::make_shared<Tensor>(*source, 1, std::vector<int64_t>{0});
    auto empty_cast = std::make_shared<Tensor>(empty->To(DataType::kBFLOAT16));
    EXPECT_EQ(empty_cast->NumElements(), 0u);
    EXPECT_EQ(empty_cast->Dtype(), DataType::kBFLOAT16);
}
}
