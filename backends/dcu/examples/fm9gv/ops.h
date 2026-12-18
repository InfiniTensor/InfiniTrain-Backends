#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace fm9gv::ops {
using TensorPtr = std::shared_ptr<infini_train::Tensor>;

TensorPtr GELU(const TensorPtr &input);
TensorPtr ExactGELU(const TensorPtr &input);
TensorPtr SiLU(const TensorPtr &input);
TensorPtr Scatter(const TensorPtr &input, int64_t dim, const TensorPtr &indices, const TensorPtr &source);
TensorPtr CrossEntropy(const TensorPtr &input, const TensorPtr &target, int64_t ignore_index = -100);

class NewGELU : public infini_train::nn::CloneableModule<NewGELU> {
public:
    static constexpr char kType[] = "FM9GVGELU";
    NewGELU() : CloneableModule(kType) {}
    std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &inputs) override { return {GELU(inputs.at(0))}; }
};

class ExactGELUModule : public infini_train::nn::CloneableModule<ExactGELUModule> {
public:
    static constexpr char kType[] = "FM9GVExactGELU";
    ExactGELUModule() : CloneableModule(kType) {}
    std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &inputs) override { return {ExactGELU(inputs.at(0))}; }
};
}
