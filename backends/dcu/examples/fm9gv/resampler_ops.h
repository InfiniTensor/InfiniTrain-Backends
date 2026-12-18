#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace fm9gv {

class InterpolateFunction : public infini_train::autograd::Function {
public:
    InterpolateFunction(std::vector<int64_t> size, std::string mode, std::optional<bool> align_corners, bool antialias);

    std::vector<std::shared_ptr<infini_train::Tensor>>
    Forward(const std::vector<std::shared_ptr<infini_train::Tensor>> &inputs) override;
    void SetupContext(const std::vector<std::shared_ptr<infini_train::Tensor>> &inputs,
                      const std::vector<std::shared_ptr<infini_train::Tensor>> &outputs) override;
    std::vector<std::shared_ptr<infini_train::Tensor>>
    Backward(const std::vector<std::shared_ptr<infini_train::Tensor>> &grad_outputs) override;

private:
    std::vector<int64_t> size_;
    std::string mode_;
    std::optional<bool> align_corners_;
    bool antialias_;
    std::vector<int64_t> input_dims_;
};

class RoiAlignFunction : public infini_train::autograd::Function {
public:
    RoiAlignFunction(std::vector<int64_t> output_size, double spatial_scale, int64_t sampling_ratio, bool aligned);

    std::vector<std::shared_ptr<infini_train::Tensor>>
    Forward(const std::vector<std::shared_ptr<infini_train::Tensor>> &inputs) override;
    void SetupContext(const std::vector<std::shared_ptr<infini_train::Tensor>> &inputs,
                      const std::vector<std::shared_ptr<infini_train::Tensor>> &outputs) override;
    std::vector<std::shared_ptr<infini_train::Tensor>>
    Backward(const std::vector<std::shared_ptr<infini_train::Tensor>> &grad_outputs) override;

private:
    std::vector<int64_t> output_size_;
    double spatial_scale_;
    int64_t sampling_ratio_;
    bool aligned_;
    std::vector<int64_t> input_dims_;
};

std::shared_ptr<infini_train::Tensor> Interpolate(const std::shared_ptr<infini_train::Tensor> &input,
                                                  const std::optional<std::vector<int64_t>> &size = std::nullopt,
                                                  const std::optional<std::vector<double>> &scale_factor = std::nullopt,
                                                  const std::string &mode = "nearest",
                                                  std::optional<bool> align_corners = std::nullopt,
                                                  std::optional<bool> recompute_scale_factor = std::nullopt,
                                                  bool antialias = false);

std::shared_ptr<infini_train::Tensor> RoiAlign(const std::shared_ptr<infini_train::Tensor> &input,
                                               const std::shared_ptr<infini_train::Tensor> &boxes,
                                               const std::vector<int64_t> &output_size, double spatial_scale = 1.0,
                                               int64_t sampling_ratio = -1, bool aligned = false);

}
