#pragma once

#include "plamatrix/internal/device/device_csr_matrix.h"
#include "plamatrix/internal/device/device_vector.h"
#include "plamatrix/internal/sparse/iterative_solver.h"

namespace plamatrix::backend::v1
{
    using internal::IterativeSolverReport;
    using internal::ResidentCsrMatrix;
    using internal::ResidentVector;
    using internal::SolveOptions;
    using internal::pcg;
} // namespace plamatrix::backend::v1
