#pragma once

#include "plamatrix/internal/dense/matrix_view.h"

namespace plamatrix::backend::v1
{
    using internal::ConstMatrixView;
    using internal::MatrixView;
    using internal::makeColumnMajorView;
} // namespace plamatrix::backend::v1
