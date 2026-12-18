#pragma once

#include <memory>
#include <vector>

#include "fm9gv/nncompat/transformer.h"

namespace fm9gv {

class Model : public fm9gv::nncompat::TransformerModel {
public:
    explicit Model(const fm9gv::nncompat::TransformerConfig &config);

    std::vector<std::shared_ptr<infini_train::Tensor>>
    Forward(const std::vector<std::shared_ptr<infini_train::Tensor>> &inputs) override;
};

}
