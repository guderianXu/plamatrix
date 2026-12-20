#pragma once

#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::tensorops
{
#ifdef PLAMATRIX_WITH_CUDA
    // Called after public validation, for replicate padding of the last two axes only.
    bool replicatePadCuda(const Tensor& input, Tensor& output, const std::vector<Index>& before);
#endif
}
