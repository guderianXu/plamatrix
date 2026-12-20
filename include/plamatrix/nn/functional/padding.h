#pragma once
#include "plamatrix/tensor/tensor.h"
#include "plamatrix/nn/options/padding.h"
namespace plamatrix::v1::nn::functional
{
    /// Pad/crop last axes. Nonconstant modes require 1..3 padded axes and rank axes+1 or axes+2.
    PLAMATRIX_API Tensor pad(const Tensor& input, const PadFuncOptions& options);
}
