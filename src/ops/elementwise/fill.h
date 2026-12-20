#pragma once

#include "plamatrix/core/scalar.h"
#include "plamatrix/internal/ops/tensor_ops.h"

namespace plamatrix::internal::tensorops
{
    bool fillNative(Tensor& target, Scalar value);
#ifdef PLAMATRIX_WITH_CUDA
    void fillCuda(Tensor& target, std::uint64_t bits, bool dense, bool serial);
#endif
}
