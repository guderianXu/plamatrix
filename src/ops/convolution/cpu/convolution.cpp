#include "plamatrix/internal/ops/convolution.h"
#include "plamatrix/internal/dense/auto_backend.h"

#include <algorithm>

namespace plamatrix::internal::convolution
{
    namespace
    {
        template <typename Scalar>
        void compute(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                     const ConvShape& shape, const ConvOptions& options,
                     ConvWorkspace& workspace)
        {
            const auto* x = input.data_ptr<Scalar>();
            const auto* w = weight.data_ptr<Scalar>();
            const auto* b = bias.defined() ? bias.data_ptr<Scalar>() : nullptr;
            auto* y = output.data_ptr<Scalar>();
            const auto input_plane = shape.ih * shape.iw;
            const auto output_plane = shape.oh * shape.ow;
            const auto channels_per_group = shape.ic / options.groups;
            const auto pointwise = shape.pointwise(options);
            const auto capacity = workspace.tile_capacity;
            for (Index batch = 0; batch < shape.n; ++batch)
            {
                for (Index group = 0; group < options.groups; ++group)
                {
                    const auto* group_x = x + (batch * shape.ic + group * channels_per_group) * input_plane;
                    const auto* group_w = w + group * shape.outputs_per_group * shape.inner;
                    auto* group_y = y + (batch * shape.oc + group * shape.outputs_per_group) * output_plane;
                    for (Index start = 0; start < output_plane;)
                    {
                        const auto tile = std::min(capacity, output_plane - start);
                        auto* patches = pointwise ? nullptr : static_cast<Scalar*>(workspace.patches->pointer());
                        auto* product = pointwise ? group_y : static_cast<Scalar*>(workspace.product->pointer());
                        if (!pointwise)
                        {
                            const auto count = tile * shape.inner;
#pragma omp parallel for if(count >= 32768)
                            for (Index index = 0; index < count; ++index)
                            {
                                const auto k = index / tile;
                                const auto position = start + index % tile;
                                const auto c = k / (shape.kh * shape.kw);
                                const auto ky = (k / shape.kw) % shape.kh;
                                const auto kx = k % shape.kw;
                                const auto iy = (position / shape.ow) * options.stride[0] +
                                                ky * options.dilation[0] - options.padding[0];
                                const auto ix = (position % shape.ow) * options.stride[1] +
                                                kx * options.dilation[1] - options.padding[1];
                                patches[index] = iy >= 0 && iy < shape.ih && ix >= 0 && ix < shape.iw
                                    ? group_x[c * input_plane + iy * shape.iw + ix] : Scalar(0);
                            }
                        }
                        detail::cpuGemm(pointwise ? group_x : patches, group_w, product,
                                        tile, shape.outputs_per_group, shape.inner);
                        const auto count = tile * shape.outputs_per_group;
#pragma omp parallel for if(count >= 32768)
                        for (Index index = 0; index < count; ++index)
                        {
                            const auto channel = index / tile;
                            const auto value = product[index];
                            group_y[channel * output_plane + start + index % tile] =
                                b ? value + b[group * shape.outputs_per_group + channel] : value;
                        }
                        start += tile;
                    }
                }
            }
        }
    }

    void convCpu(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                 const ConvShape& shape, const ConvOptions& options,
                 ConvWorkspace& workspace)
    {
        if (shape.smallDepthwise(options)) return convCpuDirect(input, weight, bias, output, shape, options);
#ifdef PLAMATRIX_USE_FLOAT
        if (input.dtype() == kFloat32) return compute<float>(input, weight, bias, output, shape, options, workspace);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (input.dtype() == kFloat64) return compute<double>(input, weight, bias, output, shape, options, workspace);
#endif
        throw std::invalid_argument("Conv2d scalar type disabled");
    }
}
