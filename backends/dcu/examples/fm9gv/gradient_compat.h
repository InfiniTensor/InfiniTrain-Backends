#pragma once

#include <memory>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace fm9gv::compat {

class LeafGradientDtypeHook final : public infini_train::autograd::PreAccumulateGradHook {
public:
    void operator()(const std::shared_ptr<infini_train::Tensor> &) override {}

    bool TryBypassAccumulate(const std::shared_ptr<infini_train::Tensor> &tensor,
                             const std::shared_ptr<infini_train::Tensor> &gradient, bool overwrite,
                             float rate) override {
        CHECK(tensor != nullptr);
        CHECK(gradient != nullptr);
        CHECK(tensor->GetDevice() == gradient->GetDevice());
        CHECK_EQ(tensor->NumElements(), gradient->NumElements());
        auto contribution = gradient->Dtype() == tensor->Dtype()
                              ? gradient
                              : std::make_shared<infini_train::Tensor>(gradient->To(tensor->Dtype()));
        auto accumulated = tensor->grad();
        if (accumulated) {
            CHECK(accumulated->Dtype() == tensor->Dtype());
            CHECK_EQ(accumulated->NumElements(), contribution->NumElements());
            if (overwrite) {
                accumulated->CopyFrom(contribution);
            } else {
                infini_train::Dispatcher::Instance().Call<void>({tensor->GetDevice().type(), "AccumulateGrad"},
                                                                contribution, rate, accumulated);
            }
        } else {
            tensor->set_grad(std::make_shared<infini_train::Tensor>(*contribution, 0, contribution->Dims()));
        }
        if (auto *post_hook = tensor->post_accumulate_grad_hook()) {
            (*post_hook)(tensor->grad());
        }
        return true;
    }
};

inline void InstallLeafGradientDtypeHook(const std::shared_ptr<infini_train::Tensor> &tensor) {
    if (!tensor || !tensor->requires_grad()) {
        return;
    }
    CHECK(tensor->is_leaf());
    CHECK(tensor->pre_accumulate_grad_hook() == nullptr)
        << "FM9GV leaf dtype preservation requires an unused pre-accumulate hook";
    tensor->RegisterPreAccumulateGradHook(std::make_shared<LeafGradientDtypeHook>());
}

inline void InstallModuleLeafGradientDtypeHooks(const std::shared_ptr<infini_train::nn::Module> &module) {
    if (!module) {
        return;
    }
    for (const auto &[name, parameter] : module->NamedParameters()) { InstallLeafGradientDtypeHook(parameter); }
}

}
