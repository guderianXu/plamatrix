#pragma once

#include "plamatrix/nn/options/conv.h"

namespace plamatrix::v1::nn::functional
{
    /// NCHW cross-correlation with OIHW weights and optional [Cout] bias.
    /// Operands must have identical concrete device/dtype; unsupported devices never fall back.
    /// Invalid dimensions/options throw invalid_argument; overflow throws overflow_error.
    PLAMATRIX_API Tensor conv2d(const Tensor& input, const Tensor& weight, const Conv2dFuncOptions& options = {});
    /// Reuse a matching contiguous output; input/output storage aliasing is rejected.
    PLAMATRIX_API void conv2dOut(const Tensor& input, const Tensor& weight, Tensor& output,
                                const Conv2dFuncOptions& options = {});
}
