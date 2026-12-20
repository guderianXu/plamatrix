#pragma once

#include "plamatrix/internal/ops/candidates.h"

namespace plamatrix::internal::candidates
{
#ifdef PLAMATRIX_WITH_CUDA
    // Public validation/materialization precedes this optional 3x3, stride-one CUDA path.
    bool pool2dCuda(const Tensor& input, Tensor& output, const Neighborhood& plan);
#endif
}
