#include <cstdint>
#include <cstring>
#include <memory>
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
INFINI_TRAIN_REGISTER_TEST(OrderedGradientTest);
} // namespace
} // namespace infini_train
