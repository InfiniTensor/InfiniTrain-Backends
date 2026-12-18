#include "fm9gv/nncompat/mlp.h"
#include "fm9gv/ops.h"

#include <cmath>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "fm9gv/nncompat/transformer_config.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/sparse.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_utils.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/tensor.h"

namespace fm9gv::nncompat {
using namespace infini_train;
using namespace infini_train::nn;

namespace {
class ModelGELU : public CloneableModule<ModelGELU> {
public:
    ModelGELU() : CloneableModule("FM9GNewGELU") {}
    std::vector<std::shared_ptr<Tensor>> Forward(const std::vector<std::shared_ptr<Tensor>> &x) override {
        return {fm9gv::ops::GELU(x.at(0))};
    }
};

class ModelSiLU : public CloneableModule<ModelSiLU> {
public:
    ModelSiLU() : CloneableModule("FM9GSiLU") {}
    std::vector<std::shared_ptr<Tensor>> Forward(const std::vector<std::shared_ptr<Tensor>> &x) override {
        return {fm9gv::ops::SiLU(x.at(0))};
    }
};
}

MLP::MLP(const TransformerConfig &config) : CloneableModule(kType) {
    int64_t ffn_hidden = config.ffn_hidden_size.value_or(4 * config.n_embd);

    if (config.ffn_type == FFNType::kMoE) {
        const auto &moe_config = moe::RequireMoEConfig(config);
        CHECK_GT(moe_config.moe_ffn_hidden_size, 0);

        ffn_hidden = moe_config.moe_ffn_hidden_size;
    }
    CHECK_GT(ffn_hidden, 0);

    modules_[kCFcLayerName] = std::make_shared<parallel::ColumnParallelLinear>(
        config.n_embd, ffn_hidden, config.add_bias_linear, false, false, false,
        parallel::global::GetSequenceParallelEnabled());

    if (config.activation_type == MLPType::kSwiGLU) {
        modules_[kCFc2LayerName] = std::make_shared<nn::parallel::ColumnParallelLinear>(
            config.n_embd, ffn_hidden, config.add_bias_linear, false, false, false,
            nn::parallel::global::GetSequenceParallelEnabled());
    }

    if (config.activation_type == MLPType::kGELU) {
        modules_[kGeluLayerName] = std::make_shared<ModelGELU>();
    } else if (config.activation_type == MLPType::kSwiGLU) {
        modules_[kSiluLayerName] = std::make_shared<ModelSiLU>();
    }

    modules_[kCProjLayerName] = std::make_shared<nn::parallel::RowParallelLinear>(
        ffn_hidden, config.n_embd, config.add_bias_linear, true, true, false,
        nn::parallel::global::GetSequenceParallelEnabled());
}

std::vector<std::shared_ptr<infini_train::Tensor>>
MLP::Forward(const std::vector<std::shared_ptr<infini_train::Tensor>> &x) {
    bool is_swiglu = modules_.contains(kCFc2LayerName) && modules_.contains(kSiluLayerName);

    if (is_swiglu) {
        auto x1 = (*modules_[kCFcLayerName])(x)[0];
        auto x2 = (*modules_[kCFc2LayerName])(x)[0];
        x2 = (*modules_[kSiluLayerName])({x2})[0];
        auto x3 = x1 * x2;
        auto x4 = (*modules_[kCProjLayerName])({x3});
        return x4;
    } else {
        auto x1 = (*modules_[kCFcLayerName])(x);
        auto x2 = (*modules_[kGeluLayerName])(x1);
        auto x3 = (*modules_[kCProjLayerName])(x2);
        return x3;
    }
}

}
