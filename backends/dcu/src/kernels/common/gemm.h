#pragma once

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::dcu {

void Gemm(Device device, GemmParams params);

}
