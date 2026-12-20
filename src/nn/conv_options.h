#pragma once

#include "plamatrix/internal/ops/convolution.h"

namespace plamatrix::v1::nn::detail
{
    // The public options-to-operator translation belongs to the nn layer.
    template <typename Options>
    internal::convolution::ConvOptions convolutionOptions(const Options& options, const Tensor& bias)
    {
        return {options.stride(), options.padding(), options.dilation(), options.groups(),
                options.workspaceLimitBytes(), bias};
    }
}
