#pragma once

#include <vector>

#include "infini_train/include/nn/modules/transformer/transformer_config.h"

namespace fm9gv::nncompat {
using infini_train::nn::FFNType;
using infini_train::nn::MLPType;
using infini_train::nn::NormType;
using infini_train::nn::PositionEmbeddingType;

enum class AttentionVariant { kPackedQKV, kFM9G };

struct TransformerConfig : infini_train::nn::TransformerConfig {
    AttentionVariant attention_variant = AttentionVariant::kPackedQKV;
    int64_t q_lora_rank = 0;
    int64_t kv_lora_rank = 0;
    int64_t qk_nope_head_dim = 0;
    int64_t qk_rope_head_dim = 0;
    int64_t v_head_dim = 0;
    float scale_emb = 1.0f;
    float scale_depth = 1.0f;
    int64_t dim_model_base = 0;
    std::vector<float> rope_short_factors;
};
}
