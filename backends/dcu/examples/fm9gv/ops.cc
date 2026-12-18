#include "fm9gv/ops.h"

#include <string>

#include "glog/logging.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace fm9gv::ops {
using namespace infini_train;
namespace {
class Activation final : public autograd::Function {
public:
    explicit Activation(std::string name) : Function(name), name_(std::move(name)) {}
    std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &inputs) override {
        CHECK_EQ(inputs.size(), 1);
        compute_input_ = inputs[0];
        if (name_ == "GELU" && ctx_.forward_autocast_context().enabled
            && compute_input_->Dtype() != DataType::kFLOAT32) {
            compute_input_ = std::make_shared<Tensor>(compute_input_->To(DataType::kFLOAT32));
        }
        return {Dispatcher::Instance().Call<TensorPtr>({compute_input_->GetDevice().type(), name_ + "Forward"},
                                                       compute_input_)};
    }
    void SetupContext(const std::vector<TensorPtr> &, const std::vector<TensorPtr> &) override {
        ctx_.SaveForBackward({compute_input_});
        compute_input_.reset();
    }
    std::vector<TensorPtr> Backward(const std::vector<TensorPtr> &gradients) override {
        auto input = ctx_.GetSavedTensors().at(0);
        auto gradient = gradients.at(0);
        if (gradient->Dtype() != input->Dtype()) {
            gradient = std::make_shared<Tensor>(gradient->To(input->Dtype()));
        }
        return {
            Dispatcher::Instance().Call<TensorPtr>({input->GetDevice().type(), name_ + "Backward"}, input, gradient)};
    }

private:
    std::string name_;
    TensorPtr compute_input_;
};

class ScatterSource final : public autograd::Function {
public:
    explicit ScatterSource(int64_t dim) : Function("FM9GVScatterSource"), dim_(dim) {}
    std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &inputs) override {
        CHECK_EQ(inputs.size(), 3);
        return {Dispatcher::Instance().Call<TensorPtr>({inputs[0]->GetDevice().type(), "ScatterSrcForward"}, inputs[0],
                                                       dim_, inputs[1], inputs[2])};
    }
    void SetupContext(const std::vector<TensorPtr> &inputs, const std::vector<TensorPtr> &) override {
        ctx_.SaveForBackward({inputs[1]});
    }
    std::vector<TensorPtr> Backward(const std::vector<TensorPtr> &gradients) override {
        auto indices = ctx_.GetSavedTensors().at(0);
        auto result = Dispatcher::Instance().Call<std::vector<TensorPtr>>(
            {gradients.at(0)->GetDevice().type(), "ScatterSrcBackward"}, gradients[0], dim_, indices);
        return {result.at(0), nullptr, result.at(1)};
    }

private:
    int64_t dim_;
};

class MaskedCrossEntropy final : public autograd::Function {
public:
    explicit MaskedCrossEntropy(int64_t ignore_index)
        : Function("FM9GVMaskedCrossEntropy"), ignore_index_(ignore_index) {}
    std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &inputs) override {
        CHECK_EQ(inputs.size(), 2);
        const auto &input = inputs[0];
        const auto &target = inputs[1];
        CHECK(target->Dtype() == DataType::kINT64);
        CHECK_EQ(input->Dims().size(), 2);
        CHECK_EQ(target->NumElements(), input->Dims()[0]);
        auto host = target->To(Device());
        auto *guard = core::GetDeviceGuardImpl(target->GetDevice().type());
        guard->SynchronizeStream(guard->GetStream(target->GetDevice()));
        valid_count_ = 0;
        auto *labels = static_cast<const int64_t *>(host.DataPtr());
        for (size_t index = 0; index < host.NumElements(); ++index) {
            if (labels[index] == ignore_index_) {
                continue;
            }
            CHECK_GE(labels[index], 0);
            CHECK_LT(labels[index], input->Dims().back());
            ++valid_count_;
        }
        CHECK_GT(valid_count_, 0) << "The sample contains no supervised tokens";
        return {Dispatcher::Instance().Call<TensorPtr>({input->GetDevice().type(), "DcuMaskedCrossEntropyForward"},
                                                       input, target, ignore_index_, valid_count_)};
    }
    void SetupContext(const std::vector<TensorPtr> &inputs, const std::vector<TensorPtr> &) override {
        ctx_.SaveForBackward(inputs);
    }
    std::vector<TensorPtr> Backward(const std::vector<TensorPtr> &gradients) override {
        auto inputs = ctx_.GetSavedTensors();
        return {Dispatcher::Instance().Call<TensorPtr>({inputs[0]->GetDevice().type(), "DcuMaskedCrossEntropyBackward"},
                                                       inputs[0], inputs[1], gradients.at(0), ignore_index_,
                                                       valid_count_),
                nullptr};
    }

private:
    int64_t ignore_index_;
    int64_t valid_count_ = 0;
};
}

TensorPtr GELU(const TensorPtr &input) { return std::make_shared<Activation>("GELU")->Apply({input})[0]; }
TensorPtr ExactGELU(const TensorPtr &input) { return std::make_shared<Activation>("DcuExactGELU")->Apply({input})[0]; }
TensorPtr SiLU(const TensorPtr &input) { return std::make_shared<Activation>("SiLU")->Apply({input})[0]; }
TensorPtr Scatter(const TensorPtr &input, int64_t dim, const TensorPtr &indices, const TensorPtr &source) {
    return std::make_shared<ScatterSource>(dim)->Apply({input, indices, source})[0];
}
TensorPtr CrossEntropy(const TensorPtr &input, const TensorPtr &target, int64_t ignore_index) {
    return std::make_shared<MaskedCrossEntropy>(ignore_index)->Apply({input, target})[0];
}
}
