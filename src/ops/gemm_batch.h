#pragma once

#include "plamatrix/internal/core/device.h"

namespace plamatrix::internal::detail
{
    // Column-major inputs with nonnegative batch strides (zero denotes broadcast).
    // Each output matrix occupies its own contiguous rows * columns elements.
    template <typename Scalar>
    void cpuGemmBatch(const Scalar* left, const Scalar* right, Scalar* output,
                      Index rows, Index columns, Index inner, Index count, Index left_step, Index right_step);
}
