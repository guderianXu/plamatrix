#pragma once

#include "plamatrix/internal/optimization/robust_loss.h"

namespace plamatrix::backend::v1
{
    using internal::RobustLossEvaluation;
    using internal::evaluateHuberLoss;
} // namespace plamatrix::backend::v1
