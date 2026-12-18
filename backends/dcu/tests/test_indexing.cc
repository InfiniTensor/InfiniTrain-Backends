#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/scatter_add.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace {
using namespace infini_train;
using test::ExpectTensorFloatEqual;
using test::ExpectTensorNear;
using TensorPtr = std::shared_ptr<Tensor>;

Device Dcu() { return Device(Device::DeviceType::kPrivateUse1, 0); }

TensorPtr Values(const std::vector<float> &values, const std::vector<int64_t> &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, Dcu());
}

TensorPtr Indices(const std::vector<int64_t> &values, const std::vector<int64_t> &dims) {
    Tensor host(dims, DataType::kINT64, Device());
    std::copy(values.begin(), values.end(), static_cast<int64_t *>(host.DataPtr()));
    return std::make_shared<Tensor>(host.To(Dcu()));
}

TEST(DcuIndexing, GatherAndScatterAddAccumulateDuplicatesOnPartialRows) {
    auto input = Values({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {3, 4});
    auto index = Indices({1, 1, 3, 0}, {2, 2});
    auto values = Values({1, 2, 4, 8}, {2, 2});
    input->set_requires_grad(true);
    auto gathered = input->Gather(-1, index);
    EXPECT_EQ(gathered->Dims(), index->Dims());
    ExpectTensorFloatEqual(gathered, {2, 2, 8, 5});
    gathered->Backward(values);
    const std::vector<float> expected{0, 3, 0, 0, 8, 0, 0, 4, 0, 0, 0, 0};
    ExpectTensorFloatEqual(input->grad(), expected);

    values->set_requires_grad(true);
    auto scattered = std::make_shared<autograd::ScatterAdd>(1, input->Dims())->Apply({values, index})[0];
    EXPECT_EQ(scattered->Dims(), input->Dims());
    ExpectTensorFloatEqual(scattered, expected);
    scattered->Backward(input);
    ExpectTensorFloatEqual(values->grad(), {2, 2, 8, 5});
}

TEST(DcuIndexing, EmptyGatherDoesNotLaunchZeroBlocks) {
    auto input = Values({1, 2, 3, 4}, {2, 2});
    auto index = std::make_shared<Tensor>(std::vector<int64_t>{1, 0}, DataType::kINT64, Dcu());
    auto empty = input->Gather(1, index);
    EXPECT_EQ(empty->Dims(), index->Dims());
    auto dx = Dispatcher::Instance().Call<TensorPtr>({Dcu().type(), "GatherBackward"}, empty, index, int64_t{1},
                                                     input->Dims());
    ExpectTensorFloatEqual(dx, {0, 0, 0, 0});
}

TEST(DcuIndexing, RejectsInvalidGatherBeforeAccessOrAllocation) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 0}, DataType::kFLOAT32, Dcu());
    auto index = Indices({0}, {1, 1});
    auto values = Values({1}, {1, 1});
    EXPECT_DEATH(input->Gather(1, index), "Cannot gather from an empty axis");
    const std::vector<int64_t> oversized{65536, 65537};
    EXPECT_DEATH(
        Dispatcher::Instance().Call<TensorPtr>({Dcu().type(), "GatherBackward"}, values, index, int64_t{1}, oversized),
        "Gather exceeds tensor size limit");
}

TEST(DcuIndexing, MaskedLossPreservesInt64IgnoreIndexAndZeroesItsGradient) {
    constexpr int64_t ignore = (int64_t{1} << 40) + 1;
    auto logits = Values({0, 0, 0, 0, 0, 0}, {3, 2});
    auto labels = Indices({1, ignore, 0}, {3});
    auto upstream = Values({2}, {});
    auto &dispatcher = Dispatcher::Instance();
    auto loss = dispatcher.Call<TensorPtr>({Dcu().type(), "DcuMaskedCrossEntropyForward"}, logits, labels, ignore,
                                           int64_t{2});
    ExpectTensorNear(loss, std::log(2.0f), 1e-6f);
    auto dx = dispatcher.Call<TensorPtr>({Dcu().type(), "DcuMaskedCrossEntropyBackward"}, logits, labels, upstream,
                                         ignore, int64_t{2});
    ExpectTensorNear(dx, {0.5f, -0.5f, 0, 0, -0.5f, 0.5f}, 1e-6f);
}

TEST(DcuIndexing, RejectsMissingAndOutOfRangeLabels) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    auto logits = Values({0, 0, 0, 0}, {2, 2});
    auto labels = Indices({1}, {1});
    auto &dispatcher = Dispatcher::Instance();
    EXPECT_DEATH(dispatcher.Call<TensorPtr>({Dcu().type(), "CrossEntropyForward"}, logits, labels),
                 "one target per row");
    for (int64_t invalid : {int64_t{-1}, int64_t{2}, std::numeric_limits<int64_t>::min()}) {
        auto bad = Indices({0, invalid}, {2});
        EXPECT_DEATH(dispatcher.Call<TensorPtr>({Dcu().type(), "CrossEntropyForward"}, logits, bad),
                     "CrossEntropy target out of range at row 1");
    }
}
}
