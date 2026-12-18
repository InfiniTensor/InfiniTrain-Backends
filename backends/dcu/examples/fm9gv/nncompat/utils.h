#pragma once

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "infini_train/include/tensor.h"

namespace fm9gv::nncompat {
using namespace infini_train;
std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end, float theta = 10000.0f, bool use_scaled = false,
                                           Device device = Device(), const std::vector<float> &freq_factors = {});

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq, const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis);

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyFM9GRotaryEmbedding(const std::shared_ptr<Tensor> &xq, const std::shared_ptr<Tensor> &xk,
                         const std::shared_ptr<Tensor> &freqs_cis);
}
