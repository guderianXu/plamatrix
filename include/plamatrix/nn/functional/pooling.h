#pragma once
#include "plamatrix/tensor/tensor.h"
#include "plamatrix/nn/options/pooling.h"

namespace plamatrix::v1::nn::functional
{
    /// Floating-point CHW/NCHW max pooling. Invalid geometry/dtype throws invalid_argument.
    PLAMATRIX_API Tensor max_pool2d(const Tensor& input, const MaxPool2dFuncOptions& options);
    /// Floating-point CDHW/NCDHW max pooling; padding is negative infinity.
    PLAMATRIX_API Tensor max_pool3d(const Tensor& input, const MaxPool3dFuncOptions& options);
}
