#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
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
using TensorPtr = std::shared_ptr<Tensor>;
using TensorTriple = std::tuple<TensorPtr, TensorPtr, TensorPtr>;

Device Dcu() { return Device(Device::DeviceType::kPrivateUse1, 0); }

void Synchronize() {
    auto *impl = infini_train::core::GetDeviceGuardImpl(Dcu().type());
    impl->SynchronizeStream(impl->GetStream(Dcu()));
}

TensorPtr Values(const std::vector<float> &values, const std::vector<int64_t> &dims, DataType dtype) {
    Tensor host(values.data(), dims, DataType::kFLOAT32, Device());
    auto device = std::make_shared<Tensor>(host.To(Dcu()));
    Synchronize();
    return dtype == DataType::kFLOAT32 ? device : std::make_shared<Tensor>(device->To(dtype));
}

void CheckGradient(const char *name, const TensorPtr &grad, const TensorPtr &source,
                   const std::vector<double> &expected) {
    SCOPED_TRACE(name);
    ASSERT_NE(grad, nullptr);
    ASSERT_EQ(grad->Dtype(), source->Dtype());
    ASSERT_EQ(grad->Dims(), source->Dims());
    ASSERT_EQ(grad->GetDevice(), source->GetDevice());
    ASSERT_EQ(grad->NumElements(), expected.size());
    const bool bf16 = grad->Dtype() == DataType::kBFLOAT16;
    auto fp32 = bf16 ? std::make_shared<Tensor>(grad->To(DataType::kFLOAT32)) : grad;
    auto host = fp32->To(Device());
    Synchronize();
    const auto *actual = static_cast<const float *>(host.DataPtr());
    for (size_t i = 0; i < expected.size(); ++i) {
        const double tolerance = 2e-6 + (bf16 ? std::abs(expected[i]) / 256.0 : 0.0);
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "flat index " << i;
    }
}

void CheckBackward(DataType dtype, DataType gradient_dtype) {
    constexpr float eps = 1e-5f;
    constexpr size_t width = 4;
    const std::vector<int64_t> shape{2, 2, width};
    const std::vector<float> x{1, 3, -2, 2, -3, -1, 0, 2, 4, 1, 0, -1, 2, -2, 3, 0};
    const std::vector<float> dy{0.5f, -1, 1, 0.25f, 1, -0.5f, 0, 1, -1, 0.75f, -0.5f, 1, 0.5f, -1, 1, -0.75f};
    const std::vector<float> scale{dtype == DataType::kFLOAT32 ? 1.0009765625f : 1.0f, -0.5f, 0.75f, 1.25f};
    auto input = Values(x, shape, dtype);
    auto weight = Values(scale, {width}, dtype);
    auto bias = Values({0.5f, 1, -1, 0}, {width}, dtype);
    auto grad_output = Values(dy, shape, gradient_dtype);
    auto &dispatcher = Dispatcher::Instance();
    auto [output, mean, rstd]
        = dispatcher.Call<TensorTriple>({Dcu().type(), "LayerNormForward"}, input, weight, bias, eps);
    ASSERT_EQ(output->Dtype(), dtype);
    auto [dx, dw, db] = dispatcher.Call<TensorTriple>({Dcu().type(), "LayerNormBackward"}, input, weight, bias, mean,
                                                      rstd, grad_output);

    std::vector<double> expected_dx(x.size()), expected_dw(width), expected_db(width);
    for (size_t offset = 0; offset < x.size(); offset += width) {
        double average = 0.0;
        for (size_t j = 0; j < width; ++j) { average += x[offset + j]; }
        average /= width;
        double variance = 0.0;
        for (size_t j = 0; j < width; ++j) {
            const double centered = x[offset + j] - average;
            variance += centered * centered / width;
        }
        const double inv_std = 1.0 / std::sqrt(variance + eps);
        double sum = 0.0, dot = 0.0;
        for (size_t j = 0; j < width; ++j) {
            const double normalized = (x[offset + j] - average) * inv_std;
            const double upstream = dy[offset + j];
            sum += upstream * scale[j];
            dot += upstream * scale[j] * normalized;
            expected_dw[j] += upstream * normalized;
            expected_db[j] += upstream;
        }
        for (size_t j = 0; j < width; ++j) {
            const double normalized = (x[offset + j] - average) * inv_std;
            expected_dx[offset + j] = inv_std * (dy[offset + j] * scale[j] - (sum + normalized * dot) / width);
        }
    }
    CheckGradient("grad_input", dx, input, expected_dx);
    CheckGradient("grad_weight", dw, weight, expected_dw);
    CheckGradient("grad_bias", db, bias, expected_db);
}

TEST(DcuLayerNormBackward, Fp32WithBf16Gradient) { CheckBackward(DataType::kFLOAT32, DataType::kBFLOAT16); }
TEST(DcuLayerNormBackward, Bf16) { CheckBackward(DataType::kBFLOAT16, DataType::kBFLOAT16); }
TEST(DcuLayerNormBackward, Fp32) { CheckBackward(DataType::kFLOAT32, DataType::kFLOAT32); }
}
