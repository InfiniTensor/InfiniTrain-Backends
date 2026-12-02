#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"
#include "gtest/gtest.h"

namespace infini_train {
namespace {
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
class OrderedGradientTest : public test::InfiniTrainTest {};
TEST_P(OrderedGradientTest, TokenCollisionsAndMissingRows) {
    auto device = GetDevice();
    for (int n : {0, 17, 6001}) {
        constexpr int width = 9, vocab = 17;
        std::vector<int64_t> ids(n);
        std::vector<float> dy(n * width), expected(vocab * width, 0.f);
        for (int i = 0; i < n; ++i) {
            ids[i] = (i * 7) % 13 - 1;
            if (i % 31 == 0) {
                ids[i] = vocab;
            }
            for (int j = 0; j < width; ++j) {
                auto g = static_cast<float>((i * 17 + j * 3) % 89 - 44) * .037f;
                dy[i * width + j] = g;
                if (ids[i] >= 0 && ids[i] < vocab) {
                    expected[ids[i] * width + j] += g;
                }
            }
        }
        auto gi = std::make_shared<Tensor>(Shape{n, width}, DataType::kFLOAT32, device);
        auto ii = std::make_shared<Tensor>(Shape{n}, DataType::kINT64, device);
        if (n) {
            Tensor host(Shape{n}, DataType::kINT64);
            std::memcpy(host.DataPtr(), ids.data(), n * sizeof(int64_t));
            ii = std::make_shared<Tensor>(host.To(device));
            gi = std::make_shared<Tensor>(dy.data(), Shape{n, width}, DataType::kFLOAT32, device);
        }
        for (int rep = 0; rep < 2; ++rep) {
            auto out
                = Dispatcher::Instance().Call<Ptr>({device.type(), "EmbeddingBackward"}, ii, Shape{vocab, width}, gi);
            auto cpu = out->To(Device());
            ASSERT_EQ(std::memcmp(cpu.DataPtr(), expected.data(), expected.size() * sizeof(float)), 0);
        }
    }
}
TEST_P(OrderedGradientTest, BroadcastGradientMatchesSerialSum) {
    auto device = GetDevice();
    Shape shape{5, 11, 7};
    std::vector<float> dy(5 * 11 * 7);
    for (int i = 0; i < dy.size(); ++i) { dy[i] = ((i * 13) % 53 - 26) * .019f; }
    auto g = std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
    for (Shape b : {Shape{}, Shape{7}, Shape{1, 11, 7}, Shape{1, 1, 1}}) {
        int k = 1;
        for (auto n : b) { k *= n; }
        std::vector<float> ref(k, 0.f);
        for (int i = 0; i < dy.size(); ++i) { ref[i % k] += dy[i]; }
        auto [left, right]
            = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>({device.type(), "AddBackward"}, g, shape, b);
        auto a = left->To(Device()), c = right->To(Device());
        ASSERT_EQ(std::memcmp(a.DataPtr(), dy.data(), dy.size() * sizeof(float)), 0);
        ASSERT_EQ(std::memcmp(c.DataPtr(), ref.data(), ref.size() * sizeof(float)), 0);
    }
}
TEST_P(OrderedGradientTest, MultiplyBroadcastRowsColumnsAndInteriorAxis) {
    const auto device = GetDevice();
    const Shape shape{3, 5, 257};
    const int count = 3 * 5 * 257;
    std::vector<float> x(count), dy(count);
    for (int i = 0; i < count; ++i) {
        x[i] = ((i * 7) % 29 - 14) * .125f;
        dy[i] = ((i * 17) % 43 - 21) * .0625f;
    }
    auto a = std::make_shared<Tensor>(x.data(), shape, DataType::kFLOAT32, device);
    auto grad = std::make_shared<Tensor>(dy.data(), shape, DataType::kFLOAT32, device);
    for (const Shape &rhs : {Shape{3, 5, 1}, Shape{257}, Shape{1, 5, 1}, Shape{}}) {
        const size_t groups = std::accumulate(rhs.begin(), rhs.end(), size_t{1}, std::multiplies<size_t>());
        std::vector<float> y(groups), da(count), db(groups);
        for (size_t j = 0; j < groups; ++j) { y[j] = (int(j % 13) - 6) * .25f; }
        for (int i = 0; i < count; ++i) {
            const auto group = rhs.empty() ? 0 : rhs.size() == 1 ? i % 257 : rhs.front() == 3 ? i / 257 : i / 257 % 5;
            da[i] = dy[i] * y[group];
            db[group] += dy[i] * x[i];
        }
        auto b = std::make_shared<Tensor>(y.data(), rhs, DataType::kFLOAT32, device);
        for (int repeat = 0; repeat < 3; ++repeat) {
            auto [left, right]
                = Dispatcher::Instance().Call<std::pair<Ptr, Ptr>>({device.type(), "MulBackward"}, grad, a, b);
            auto host_left = left->To(Device()), host_right = right->To(Device());
            auto lhs = static_cast<const float *>(host_left.DataPtr()),
                 rhs_grad = static_cast<const float *>(host_right.DataPtr());
            for (int i = 0; i < count; ++i) { ASSERT_EQ(lhs[i], da[i]); }
            for (size_t i = 0; i < groups; ++i) { ASSERT_EQ(rhs_grad[i], db[i]); }
        }
    }
}
INFINI_TRAIN_REGISTER_TEST(OrderedGradientTest);
} // namespace
} // namespace infini_train
