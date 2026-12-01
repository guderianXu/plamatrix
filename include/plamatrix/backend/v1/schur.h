#pragma once

#include "plamatrix/internal/optimization/block_schur.h"

namespace plamatrix::backend::v1
{
    using internal::BlockNormalEquations;
    using internal::SchurComplementLinearBackend;
    using internal::SchurComplementSolverOptions;
    using internal::SchurComplementSolverReport;
    using internal::SchurComplementSolverWorkspace;
    using internal::hasSparseDirectSchurSolver;
    using internal::solveDampedSchurComplement;
} // namespace plamatrix::backend::v1
