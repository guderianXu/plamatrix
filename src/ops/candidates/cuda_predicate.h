#pragma once

#include "plamatrix/internal/ops/candidates.h"

namespace plamatrix::internal::candidates
{
#ifdef PLAMATRIX_WITH_CUDA
    // Scalar wrapping/promotion matches the public comparison overloads; unsupported layouts decline.
    bool scalarPredicateCuda(const Tensor& input, Scalar value, Predicate predicate, Tensor& output);
#endif
}
