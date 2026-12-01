#pragma once

#include "plamatrix/internal/ops/small_matrix.h"

namespace plamatrix::backend::v1
{
    using internal::SymmetricEigh3x3Workspace;
    using internal::svd3x3;
    using internal::symmetricEigh3x3BatchedAsync;
} // namespace plamatrix::backend::v1
