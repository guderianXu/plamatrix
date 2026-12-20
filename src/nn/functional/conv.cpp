#include "plamatrix/nn/functional/conv.h"
#include "../conv_options.h"

namespace plamatrix::v1::nn::functional
{
    Tensor conv2d(const Tensor& input, const Tensor& weight, const Conv2dFuncOptions& options)
    {
        Tensor output;
        conv2dOut(input, weight, output, options);
        return output;
    }
    void conv2dOut(const Tensor& input, const Tensor& weight, Tensor& output, const Conv2dFuncOptions& options)
    {
        internal::convolution::ConvWorkspace workspace;
        internal::convolution::runConv2d(
            input, weight, output, detail::convolutionOptions(options, options.bias()), workspace);
    }
}
