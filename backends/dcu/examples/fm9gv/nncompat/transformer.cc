#include "fm9gv/nncompat/transformer.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

#include "glog/logging.h"

#include "fm9gv/nncompat/causal_self_attention.h"
#include "fm9gv/nncompat/mlp.h"
#include "fm9gv/nncompat/utils.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/sparse.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_layer.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/tensor.h"

namespace fm9gv::nncompat {
using namespace infini_train;
using namespace infini_train::nn;

TransformerFirstStage::TransformerFirstStage(const TransformerConfig &config)
    : CloneableModule(kType), config_(config) {
    modules_[kWTELayerName] = std::make_shared<parallel::VocabParallelEmbedding>(
        config_.vocab_size, config_.n_embd, parallel::global::GetSequenceParallelEnabled());

    if (config_.position_embedding_type == PositionEmbeddingType::kLearnedAbsolute) {
        modules_[kWPELayerName] = std::make_shared<Embedding>(config_.block_size, config_.n_embd);
    } else if (config_.position_embedding_type != PositionEmbeddingType::kRoPE) {
        LOG(FATAL) << "Unsupported position embedding type";
    }
}

std::vector<std::shared_ptr<Tensor>> TransformerFirstStage::Forward(const std::vector<std::shared_ptr<Tensor>> &input) {
    auto x1 = input[0];
    CHECK_LE(x1->Dims()[1], config_.block_size)
        << "Cannot forward sequence of length " << x1->Dims()[1] << ", block size is only " << config_.block_size;
    const auto device = x1->GetDevice();

    auto tok_emb = (*modules_[kWTELayerName])({x1});

    if (modules_.contains(kWPELayerName)) {
        auto tp_world_size = nn::parallel::global::GetTensorParallelSize();
        auto sequence_parallel_enabled = nn::parallel::global::GetSequenceParallelEnabled();
        int tp_rank = 0;
        if (tp_world_size > 1) {
            auto tp_group = nn::parallel::ProcessGroupFactory::Instance()->Get(
                nn::parallel::GetTensorParallelProcessGroupName(device.Rank().GlobalRank()));
            tp_rank = tp_group->GetGroupRank(device.Rank().GlobalRank());
        }
        int64_t t_local = sequence_parallel_enabled ? x1->Dims()[1] / tp_world_size : x1->Dims()[1];
        int64_t start = sequence_parallel_enabled ? tp_rank * t_local : 0;
        auto pos = nn::init::Arange(start, start + t_local, infini_train::DataType::kINT64, device);

        auto pos_emb = (*modules_[kWPELayerName])({pos});
        return {tok_emb[0] + pos_emb[0]};
    } else {
        if (config_.attention_variant == AttentionVariant::kFM9G) {
            return {tok_emb[0] * config_.scale_emb};
        }
        return tok_emb;
    }
}

TransformerLayer::TransformerLayer(const TransformerConfig &config) : CloneableModule(kType), config_(config) {
    switch (config.norm_type) {
    case NormType::kLayerNorm:
        modules_[kLn1LayerName] = std::make_shared<nn::LayerNorm>(std::vector<int64_t>{config.n_embd});
        modules_[kLn2LayerName] = std::make_shared<nn::LayerNorm>(std::vector<int64_t>{config.n_embd});
        break;
    case NormType::kRMSNorm:
        modules_[kLn1LayerName] = std::make_shared<RMSNorm>(config.n_embd, config.norm_eps);
        modules_[kLn2LayerName] = std::make_shared<RMSNorm>(config.n_embd, config.norm_eps);
        break;
    default:
        LOG(FATAL) << "Unsupported norm type";
    }

    modules_[kAttnLayerName] = std::make_shared<CausalSelfAttention>(config);
    if (config.ffn_type == FFNType::kMoE) {
        modules_[kMlpLayerName] = std::make_shared<moe::MoELayer>(config);
    } else {
        modules_[kMlpLayerName] = std::make_shared<MLP>(config);
    }
}

std::vector<std::shared_ptr<Tensor>> TransformerLayer::Forward(const std::vector<std::shared_ptr<Tensor>> &x) {
    auto ln1_out = (*modules_[kLn1LayerName])({x[0]})[0];

    std::vector<std::shared_ptr<Tensor>> attn_input = {ln1_out};
    if (x.size() > 1) {
        attn_input.push_back(x[1]);
    }
    if (x.size() > 2) {
        attn_input.push_back(x[2]);
    }
    if (x.size() > 3) {
        attn_input.push_back(x[3]);
    }

    auto attn_out = (*modules_[kAttnLayerName])(attn_input)[0];
    const float residual_scale = config_.attention_variant == AttentionVariant::kFM9G
                                   ? config_.scale_depth / std::sqrt(static_cast<float>(config_.n_layer))
                                   : 1.0f;
    auto x1 = x[0] + attn_out * residual_scale;

    auto x2 = x1 + (*modules_[kMlpLayerName])((*modules_[kLn2LayerName])({x1}))[0] * residual_scale;

    return {x2};
}

TransformerChunk::TransformerChunk(const TransformerConfig &config, int start_layer, int end_layer)
    : CloneableModule(kType), config_(config) {
    std::vector<std::shared_ptr<nn::Module>> h;
    for (int64_t i = start_layer; i < end_layer; ++i) {
        auto layer = std::make_shared<TransformerLayer>(config);
        h.push_back(layer);
    }
    modules_[kHLayerName] = std::make_shared<nn::ModuleList>(std::move(h));
}

std::vector<std::shared_ptr<Tensor>> TransformerChunk::Forward(const std::vector<std::shared_ptr<Tensor>> &x) {
    auto x1 = x[0];

    if (config_.position_embedding_type == PositionEmbeddingType::kRoPE) {
        const auto device = x1->GetDevice();

        if (buffers_[kFreqsCisName] == nullptr) {
            int64_t rope_dim = config_.attention_variant == AttentionVariant::kFM9G ? config_.qk_rope_head_dim
                                                                                    : config_.n_embd / config_.n_head;
            buffers_[kFreqsCisName] = fm9gv::nncompat::PrecomputeFreqsCis(
                rope_dim, config_.block_size * 2, config_.rope_theta, config_.use_scaled_rope, device,
                config_.attention_variant == AttentionVariant::kFM9G ? config_.rope_short_factors
                                                                     : std::vector<float>{});
        }

        const auto t = x1->Dims()[1] * nn::parallel::global::GetSequenceParallelSize();

        int64_t start_pos = 0;
        auto freqs_view = buffers_[kFreqsCisName]->Slice(0, start_pos, start_pos + t, 1);

        std::shared_ptr<Tensor> ones = std::make_shared<Tensor>(nn::function::Ones({t, t})->To(device));
        std::shared_ptr<Tensor> mask = nn::function::Triu(ones, 1)->View({1, 1, t, t});

        std::shared_ptr<Tensor> start_pos_ptr = nullptr;

        for (auto &h : *std::dynamic_pointer_cast<nn::ModuleList>(modules_[kHLayerName])) {
            x1 = (*h)({x1, freqs_view, start_pos_ptr, mask})[0];
        }
    } else if (config_.position_embedding_type == PositionEmbeddingType::kLearnedAbsolute) {
        for (auto &h : *std::dynamic_pointer_cast<nn::ModuleList>(modules_[kHLayerName])) { x1 = (*h)({x1})[0]; }
    } else {
        LOG(FATAL) << "Unsupported position embedding type";
    }

    return {x1};
}

TransformerLastStage::TransformerLastStage(const TransformerConfig &config) : CloneableModule(kType), config_(config) {
    switch (config.norm_type) {
    case NormType::kLayerNorm:
        modules_[kLnFLayerName] = std::make_shared<nn::LayerNorm>(std::vector<int64_t>{config_.n_embd});
        break;
    case NormType::kRMSNorm:
        modules_[kLnFLayerName] = std::make_shared<RMSNorm>(config.n_embd, config.norm_eps);
        break;
    default:
        LOG(FATAL) << "Unsupported norm type";
    }
    modules_[kLMHeadLayerName] = std::make_shared<parallel::ColumnParallelLinear>(
        config_.n_embd, config_.vocab_size, config_.add_bias_lm_head, false, false, false,
        nn::parallel::global::GetSequenceParallelEnabled());
}

std::vector<std::shared_ptr<Tensor>> TransformerLastStage::Forward(const std::vector<std::shared_ptr<Tensor>> &x) {
    auto x1 = (*modules_[kLnFLayerName])(x);

    if (config_.dim_model_base > 0) {
        x1[0] = x1[0] / (static_cast<float>(config_.n_embd) / config_.dim_model_base);
    }

    return (*modules_[kLMHeadLayerName])(x1);
}

TransformerModel::TransformerModel(const TransformerConfig config)
    : CloneableModule(kType), config_(config),
      stage_info_(nn::parallel::PipelineParallel::GetStageInfo(
          config_.n_layer, nn::parallel::global::GetPipelineParallelSize(), nn::parallel::pp_rank,
          nn::parallel::global::GetVirtualPipelineParallelSize())) {
    auto tp_world_size = nn::parallel::global::GetTensorParallelSize();

    CHECK_EQ(config.vocab_size % tp_world_size, 0) << "Vocab size should be divisible by TP world size";

    std::unordered_map<std::string, std::shared_ptr<nn::Module>> transformer;
    if (stage_info_.is_first_stage) {
        modules_[kPPFirstStageName] = std::make_shared<TransformerFirstStage>(config_);
        transformer[TransformerFirstStage::kWTELayerName]
            = modules_[kPPFirstStageName]->mutable_module(TransformerFirstStage::kWTELayerName);
        if (config_.position_embedding_type == PositionEmbeddingType::kLearnedAbsolute) {
            transformer[TransformerFirstStage::kWPELayerName]
                = modules_[kPPFirstStageName]->mutable_module(TransformerFirstStage::kWPELayerName);
        }
    }

    {
        std::map<int, std::pair<int, std::shared_ptr<TransformerChunk>>> start_layer_to_layer_size_and_chunk;
        for (int chunk_idx = 0; chunk_idx < stage_info_.layer_ranges_per_chunk.size(); ++chunk_idx) {
            const auto [start_layer, end_layer] = stage_info_.layer_ranges_per_chunk[chunk_idx];
            auto chunk = std::make_shared<TransformerChunk>(config_, start_layer, end_layer);
            start_layer_to_layer_size_and_chunk[start_layer] = std::make_pair(end_layer - start_layer, chunk);
        }
        std::vector<std::shared_ptr<nn::Module>> h;
        int chunk_idx = 0;
        for (auto &[start_layer, layer_size_and_chunk] : start_layer_to_layer_size_and_chunk) {
            auto [layer_size, chunk] = layer_size_and_chunk;
            for (int idx = 0; idx < layer_size; ++idx) {
                h.push_back(chunk->mutable_module(TransformerChunk::kHLayerName)->mutable_module(std::to_string(idx)));
            }
            modules_[kPPChunkNamePrefix + std::to_string(chunk_idx)] = std::move(chunk);
            ++chunk_idx;
        }
        transformer[TransformerChunk::kHLayerName] = std::make_shared<nn::ModuleList>(std::move(h));
    }

    if (stage_info_.is_last_stage) {
        modules_[kPPLastStageName] = std::make_shared<TransformerLastStage>(config_);
        transformer[TransformerLastStage::kLnFLayerName]
            = modules_[kPPLastStageName]->mutable_module(TransformerLastStage::kLnFLayerName);
        modules_[TransformerLastStage::kLMHeadLayerName]
            = modules_[kPPLastStageName]->mutable_module(TransformerLastStage::kLMHeadLayerName);
    }
    modules_[kTransformerModelName] = std::make_shared<nn::ModuleDict>(std::move(transformer));

    TieWeights();
}

void TransformerModel::TieWeights() {
    if (config_.tie_weights && nn::parallel::global::GetPipelineParallelSize() == 1) {
        auto embedding = mutable_module(kTransformerModelName)
                             ->mutable_module(TransformerFirstStage::kWTELayerName)
                             ->parameter(nn::parallel::VocabParallelEmbedding::kParamWeightName);
        *mutable_module(TransformerLastStage::kLMHeadLayerName)
             ->mutable_parameter(nn::parallel::ColumnParallelLinear::kParamWeightName)
            = embedding;
    }
}

void TransformerModel::To(Device device) {
    Module::To(device);
    TieWeights();
}

void TransformerModel::To(DataType dtype) {
    Module::To(dtype);
    TieWeights();
}

std::vector<std::shared_ptr<Tensor>> TransformerModel::Forward(const std::vector<std::shared_ptr<Tensor>> &x) {
    auto x1 = (*modules_[kPPFirstStageName])(x);
    for (int chunk_idx = 0; chunk_idx < stage_info_.layer_ranges_per_chunk.size(); ++chunk_idx) {
        x1 = (*modules_[kPPChunkNamePrefix + std::to_string(chunk_idx)])(x1);
    }

    auto res = (*modules_[kPPLastStageName])(x1);
    return res;
}

}
