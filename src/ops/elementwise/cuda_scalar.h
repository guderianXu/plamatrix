#pragma once

#include "plamatrix/internal/ops/tensor_ops.h"

namespace plamatrix::internal::tensorops
{
#ifdef PLAMATRIX_WITH_CUDA
    // Declines unsupported layouts/promotions; callers retain the general Tensor operand path.
    bool scalarBinaryCuda(const Tensor& input, Scalar value, Op op, Tensor& output);
    bool scalarClampCuda(const Tensor& input, std::optional<Scalar> lower,
                         std::optional<Scalar> upper, Tensor& output);
#endif
}
