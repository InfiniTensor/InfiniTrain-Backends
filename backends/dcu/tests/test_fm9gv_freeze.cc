#include <memory>
#include <string>
#include <unordered_map>

#include "gtest/gtest.h"

#include "fm9gv/config.h"
#include "fm9gv/gradient_compat.h"
#include "fm9gv/model.h"
#include "fm9gv/multimodal_model.h"
#include "fm9gv/resampler.h"
#include "fm9gv/vision_encoder.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;

fm9gv::nncompat::TransformerConfig SmallTextConfig() {
    auto text = fm9gv::FM9GVTinyTextConfig();
    text.vocab_size = text.original_vocab_size = 32;
    text.n_layer = 1;
    text.n_embd = 32;
    text.n_head = text.n_kv_head = 2;
    text.ffn_hidden_size = 64;
    text.q_lora_rank = text.kv_lora_rank = 8;
    text.qk_nope_head_dim = 8;
    text.qk_rope_head_dim = 4;
    text.v_head_dim = 16;
    text.rope_short_factors.resize(2);
    return text;
}

std::shared_ptr<fm9gv::MultimodalModel> SmallMultimodalModel(DataType dtype) {
    auto text = SmallTextConfig();
    fm9gv::VisionConfig vision;
    vision.hidden_size = 16;
    vision.intermediate_size = 32;
    vision.num_hidden_layers = 1;
    vision.num_attention_heads = 4;
    vision.image_size = 4;
    vision.patch_size = 2;
    auto model = std::make_shared<fm9gv::MultimodalModel>(std::make_shared<fm9gv::Model>(text),
                                                          std::make_shared<fm9gv::VisionTransformer>(vision),
                                                          std::make_shared<fm9gv::Resampler>(4, 32, 4, 16));
    model->To(dtype);
    model->To(Device(Device::DeviceType::kPrivateUse1, 0));
    return model;
}

void ExpectTrainableGroups(const std::shared_ptr<fm9gv::MultimodalModel> &model, bool visual, bool llm) {
    size_t llm_count = 0, vision_count = 0, resampler_count = 0;
    for (const auto &[name, parameter] : model->NamedParameters()) {
        SCOPED_TRACE(name);
        EXPECT_EQ(parameter->GetDevice(), Device(Device::DeviceType::kPrivateUse1, 0));
        if (name.starts_with("llm.")) {
            ++llm_count;
            EXPECT_EQ(parameter->requires_grad(), llm);
        } else if (name.starts_with("vpm.")) {
            ++vision_count;
            EXPECT_EQ(parameter->requires_grad(), visual);
        } else if (name.starts_with("resampler.")) {
            ++resampler_count;
            EXPECT_EQ(parameter->requires_grad(), visual);
        } else {
            ADD_FAILURE() << "Unexpected parameter group: " << name;
        }
    }
    EXPECT_GT(llm_count, 0u);
    EXPECT_GT(vision_count, 0u);
    EXPECT_GT(resampler_count, 0u);
}

class DcuFm9gvFreezeTest : public ::testing::TestWithParam<DataType> {};

TEST_P(DcuFm9gvFreezeTest, LeafGradientPolicyPreservesDtypeAndOverwriteStorage) {
    const Device device(Device::DeviceType::kPrivateUse1, 0);
    auto parameter = std::make_shared<Tensor>(std::vector<int64_t>{32}, GetParam(), device)->RequiresGrad();
    fm9gv::compat::InstallLeafGradientDtypeHook(parameter);
    auto accumulator = parameter->grad_accumulator();
    const auto accumulate = [&](float value) {
        auto contribution = std::make_shared<Tensor>(parameter->Dims(), DataType::kFLOAT32, device);
        contribution->Fill(value);
        accumulator->Backward({contribution});
    };

    const auto expect_gradient = [&](float expected) {
        ASSERT_NE(parameter->grad(), nullptr);
        EXPECT_EQ(parameter->grad()->Dtype(), GetParam());
        auto gradient = parameter->grad()->To(DataType::kFLOAT32).To(Device());
        const auto *values = static_cast<const float *>(gradient.DataPtr());
        for (size_t index = 0; index < gradient.NumElements(); ++index) { EXPECT_FLOAT_EQ(values[index], expected); }
    };
    accumulate(1.5f);
    expect_gradient(1.5f);
    const void *storage = parameter->grad()->DataPtr();
    accumulate(2.0f);
    expect_gradient(3.5f);
    EXPECT_EQ(parameter->grad()->DataPtr(), storage);
    parameter->MarkGradOverwriteOnNextAccum();
    accumulate(0.25f);
    expect_gradient(0.25f);
    EXPECT_EQ(parameter->grad()->DataPtr(), storage);
}

std::shared_ptr<Tensor> ExpectTiedWeight(const std::shared_ptr<fm9gv::Model> &model) {
    auto state = model->StateDict();
    auto embedding = state.at("transformer.wte.weight");
    EXPECT_EQ(embedding.get(), state.at("lm_head.weight").get());
    size_t occurrences = 0;
    for (const auto &[name, parameter] : model->NamedParameters()) {
        if (parameter.get() == embedding.get()) {
            ++occurrences;
        }
    }
    EXPECT_EQ(occurrences, 1u);
    return embedding;
}

TEST_P(DcuFm9gvFreezeTest, TiedEmbeddingsSurviveConversionsAndLoading) {
    auto config = SmallTextConfig();
    ASSERT_TRUE(config.tie_weights);
    auto model = std::make_shared<fm9gv::Model>(config);
    auto tied_weight = ExpectTiedWeight(model);
    size_t tied_elements = 0;
    for (const auto &parameter : model->Parameters()) { tied_elements += parameter->NumElements(); }
    config.tie_weights = false;
    auto untied = std::make_shared<fm9gv::Model>(config);
    size_t untied_elements = 0;
    for (const auto &parameter : untied->Parameters()) { untied_elements += parameter->NumElements(); }
    EXPECT_EQ(untied_elements - tied_elements, tied_weight->NumElements());
    EXPECT_EQ(untied->Parameters().size(), model->Parameters().size() + 1);

    model->To(GetParam());
    ExpectTiedWeight(model);
    model->To(Device(Device::DeviceType::kPrivateUse1, 0));
    EXPECT_EQ(ExpectTiedWeight(model)->GetDevice(), Device(Device::DeviceType::kPrivateUse1, 0));
    model->To(Device());
    ExpectTiedWeight(model);
    model->To(DataType::kFLOAT32);
    ExpectTiedWeight(model);

    std::unordered_map<std::string, std::shared_ptr<Tensor>> loaded;
    for (const auto &[name, value] : model->StateDict()) {
        auto copy = std::make_shared<Tensor>(value->Dims(), value->Dtype());
        copy->Fill(0.25f);
        loaded.emplace(name, copy);
    }
    model->LoadStateDict(loaded);
    EXPECT_FLOAT_EQ(static_cast<const float *>(ExpectTiedWeight(model)->DataPtr())[0], 0.25f);
}

TEST(DcuFm9gvWeightTying, EmbeddingAndHeadGradientsAccumulateIntoOneParameter) {
    auto model = std::make_shared<fm9gv::Model>(SmallTextConfig());
    const Device device(Device::DeviceType::kPrivateUse1, 0);
    model->To(device);
    auto weight = ExpectTiedWeight(model);
    weight->Fill(0.25f);
    weight->ZeroGrad();
    auto tokens = std::make_shared<Tensor>(std::vector<int64_t>{1, 1}, DataType::kINT64, device);
    tokens->Fill(0);
    auto hidden = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 32}, DataType::kFLOAT32, device);
    hidden->Fill(1.0f);
    auto embedding = model->mutable_module("transformer")->mutable_module("wte");
    auto head = model->mutable_module("lm_head");
    auto embedded = (*embedding)({tokens})[0];
    auto projected = (*head)({hidden})[0];
    auto loss = embedded->View({static_cast<int64_t>(embedded->NumElements())})
                    ->Sum(0)
                    ->Add(projected->View({static_cast<int64_t>(projected->NumElements())})->Sum(0));
    loss->Backward();
    ASSERT_NE(weight->grad(), nullptr);
    EXPECT_EQ(weight->grad().get(), head->parameter("weight")->grad().get());
    auto gradient = weight->grad()->To(Device());
    const auto *values = static_cast<const float *>(gradient.DataPtr());
    for (size_t i = 0; i < gradient.NumElements(); ++i) {
        EXPECT_FLOAT_EQ(values[i], i < 32 ? 2.0f : 1.0f) << "element " << i;
    }
}

TEST_P(DcuFm9gvFreezeTest, VisualOnlyIncludesEncoderAndResampler) {
    auto model = SmallMultimodalModel(GetParam());
    model->SetLLMRequiresGrad(false);
    model->SetVisionRequiresGrad(true);
    ExpectTrainableGroups(model, true, false);
}

TEST_P(DcuFm9gvFreezeTest, LlmOnlyFreezesBothVisualModules) {
    auto model = SmallMultimodalModel(GetParam());
    model->SetVisionRequiresGrad(true);
    model->SetLLMRequiresGrad(true);
    model->SetVisionRequiresGrad(false);
    ExpectTrainableGroups(model, false, true);
}

TEST_P(DcuFm9gvFreezeTest, VisualToggleDoesNotChangeLlmSelection) {
    auto model = SmallMultimodalModel(GetParam());
    model->SetLLMRequiresGrad(false);
    for (bool enabled : {false, true, false, true}) {
        model->SetVisionRequiresGrad(enabled);
        ExpectTrainableGroups(model, enabled, false);
    }
}

INSTANTIATE_TEST_SUITE_P(Dcu, DcuFm9gvFreezeTest, ::testing::Values(DataType::kFLOAT32, DataType::kBFLOAT16));
}
