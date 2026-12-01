#pragma once

#include "plamatrix/backend/v1/execution.h"
#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"

#ifdef PLAMATRIX_WITH_CUDA
namespace plamatrix::backend::v1::cuda
{
    using internal::cudaCheck;
    using internal::cuda::NativeAccess;
} // namespace plamatrix::backend::v1::cuda
#endif
