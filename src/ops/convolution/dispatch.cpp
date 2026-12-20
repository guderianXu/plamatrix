#include "plamatrix/internal/ops/convolution.h"

#include <algorithm>
#include <limits>

namespace plamatrix::internal::convolution
{
    using tensor::Access;
    using tensor::checkedMultiply;
    namespace
    {
        std::uint32_t narrow(Index value)
        {
            if (value < 0 || static_cast<std::uint64_t>(value) > std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error("Conv2d device dimensions/indices exceed uint32 range");
            return static_cast<std::uint32_t>(value);
        }
    }

    void convDevice(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                    const ConvShape& shape, const ConvOptions& options,
                    ConvWorkspace& workspace)
    {
        narrow(input.numel());
        narrow(weight.numel());
        narrow(output.numel());
        if (shape.inner > static_cast<Index>(std::numeric_limits<std::uint32_t>::max()) - 8)
            throw std::overflow_error("Conv2d inner dimension exceeds tiled kernel index range");
        // Unsigned coordinate arithmetic must also remain representable before padding subtraction.
        narrow((shape.oh - 1) * options.stride[0] + (shape.kh - 1) * options.dilation[0]);
        narrow((shape.ow - 1) * options.stride[1] + (shape.kw - 1) * options.dilation[1]);
        ConvParameters p{narrow(shape.ih), narrow(shape.iw), narrow(shape.ic), narrow(shape.oc),
                         narrow(shape.kh), narrow(shape.kw), narrow(shape.oh), narrow(shape.ow),
                         narrow(options.stride[0]), narrow(options.stride[1]),
                         narrow(options.dilation[0]), narrow(options.dilation[1]),
                         narrow(options.padding[0]), narrow(options.padding[1]), narrow(options.groups)};
        p.inner = narrow(shape.inner);
        p.has_bias = bias.defined();
        p.pointwise = shape.pointwise(options);
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda() && shape.smallDepthwise(options))
            return convCudaDirect(input, weight, bias, output, shape, p);
#endif
        // Legacy device kernels address whole Storage buffers. Normalize offset views only here;
        // direct CUDA kernels use data_ptr() and can consume/reuse those views without a copy.
        if (Access::offset(input) || Access::offset(weight) || Access::offset(output) ||
            (bias.defined() && Access::offset(bias)))
        {
            const auto x = Access::offset(input) ? input.clone() : input;
            const auto w = Access::offset(weight) ? weight.clone() : weight;
            const auto b = bias.defined() && Access::offset(bias) ? bias.clone() : bias;
            auto y = Access::offset(output) ? empty(output.sizes(), output.options()) : output;
            convDevice(x, w, b, y, shape, options, workspace);
            if (Access::offset(output)) output.copy_(y);
            return;
        }
        const auto plane = checkedMultiply(shape.oh, shape.ow);
        const auto capacity = workspace.tile_capacity;
        const auto& x = Access::storage(input);
        const auto& w = Access::storage(weight);
        const auto* b = bias.defined() ? &Access::storage(bias) : nullptr;
        auto& y = Access::storage(output);
        for (Index batch = 0; batch < shape.n; ++batch)
        {
            p.batch = narrow(batch);
            for (Index group = 0; group < options.groups; ++group)
            {
                p.group = narrow(group);
                for (Index start = 0; start < plane;)
                {
                    p.start = narrow(start);
                    p.tile = narrow(std::min(capacity, plane - start));
                    switch (input.device().type())
                    {
#ifdef PLAMATRIX_WITH_CUDA
                    case kCUDA: convCuda(x, w, b, y, p, workspace); break;
#endif
#ifdef PLAMATRIX_WITH_OPENCL
                    case kOpenCL: convOpenCl(x, w, b, y, p, workspace); break;
#endif
#ifdef PLAMATRIX_WITH_VULKAN
                    case kVulkan: convVulkan(x, w, b, y, p, workspace); break;
#endif
                    default: throw std::runtime_error("Conv2d device backend unavailable in this build");
                    }
                    start += p.tile;
                }
            }
        }
    }
}
