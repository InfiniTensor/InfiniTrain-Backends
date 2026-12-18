#pragma once

#include "glog/logging.h"

#include "fm9gv/nncompat/transformer_config.h"

namespace nn = infini_train::nn;
namespace fm9gv {

inline nncompat::TransformerConfig FM9GVTextConfig() {
    nncompat::TransformerConfig config;
    config.block_size = 32768;
    config.vocab_size = 73448;
    config.original_vocab_size = 73448;
    config.n_layer = 62;
    config.n_head = 40;
    config.n_kv_head = 40;
    config.n_embd = 2560;
    config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
    config.activation_type = nn::MLPType::kSwiGLU;
    config.ffn_type = nn::FFNType::kDense;
    config.norm_type = nn::NormType::kRMSNorm;
    config.attention_variant = nncompat::AttentionVariant::kFM9G;
    config.add_bias_linear = false;
    config.add_bias_lm_head = false;
    config.tie_weights = true;
    config.ffn_hidden_size = 6400;
    config.moe_config = std::nullopt;
    config.rope_theta = 10000.0f;
    config.use_scaled_rope = false;
    config.q_lora_rank = 768;
    config.kv_lora_rank = 256;
    config.qk_nope_head_dim = 64;
    config.qk_rope_head_dim = 32;
    config.v_head_dim = 64;
    config.scale_emb = 12.0f;
    config.scale_depth = 1.4f;
    config.dim_model_base = 256;
    config.rope_short_factors
        = {1.0591234f,  1.1241891f,  1.2596936f,  1.5380380f,  2.0939825f,  3.1446936f,  4.9379526f,  7.5245420f,
           10.4754580f, 13.0620474f, 14.8553066f, 15.9060173f, 16.4619617f, 16.7403069f, 16.8758106f, 16.9408760f};
    config.norm_eps = 1e-5f;
    return config;
}

inline nncompat::TransformerConfig FM9GVTinyTextConfig() {
    auto config = FM9GVTextConfig();
    config.block_size = 128;
    config.n_layer = 2;
    config.n_head = 4;
    config.n_kv_head = 4;
    config.n_embd = 128;
    config.ffn_hidden_size = 256;
    config.q_lora_rank = 32;
    config.kv_lora_rank = 16;
    config.qk_nope_head_dim = 16;
    config.qk_rope_head_dim = 8;
    config.v_head_dim = 32;
    config.rope_short_factors.resize(config.qk_rope_head_dim / 2);
    return config;
}

inline void SanitizeFM9GVTextConfig(const nncompat::TransformerConfig &c) {
    CHECK(c.position_embedding_type == nn::PositionEmbeddingType::kRoPE);
    CHECK(c.attention_variant == nncompat::AttentionVariant::kFM9G);
    CHECK(c.activation_type == nn::MLPType::kSwiGLU);
    CHECK(c.norm_type == nn::NormType::kRMSNorm);
    CHECK(c.ffn_hidden_size.has_value());
    CHECK_GT(c.ffn_hidden_size.value(), 0);
    CHECK_GT(c.q_lora_rank, 0);
    CHECK_GT(c.kv_lora_rank, 0);
    CHECK_GT(c.qk_nope_head_dim, 0);
    CHECK_GT(c.qk_rope_head_dim, 0);
    CHECK_GT(c.v_head_dim, 0);
}

}
