#include <algorithm>

#include "../direct.h"

namespace plamatrix::internal::convolution
{
    namespace
    {
        template <typename Scalar, int KH, int KW>
        void compute(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                     const ConvShape& shape, const ConvOptions& options)
        {
            const auto* x = input.data_ptr<Scalar>();
            const auto* w = weight.data_ptr<Scalar>();
            const auto* b = bias.defined() ? bias.data_ptr<Scalar>() : nullptr;
            auto* y = output.data_ptr<Scalar>();
            constexpr Index WIDTH = 64;
            const auto tiles = (shape.ow - 1) / WIDTH + 1;
            const auto count = tensor::checkedMultiply(tensor::checkedMultiply(shape.n, shape.oc),
                                                       tensor::checkedMultiply(shape.oh, tiles));
#pragma omp parallel for if(output.numel() > 16384)
            for (Index tile = 0; tile < count; ++tile)
            {
                const auto start = (tile % tiles) * WIDTH;
                const auto row = tile / tiles;
                const auto oy = row % shape.oh;
                const auto plane = row / shape.oh;
                const auto channel = plane % shape.oc;
                const auto* source = x + plane * shape.ih * shape.iw;
                const auto* filter = w + channel * KH * KW;
                const auto length = std::min(WIDTH, shape.ow - start);
                const auto ix = start - options.padding[1];
                const bool interior_x = ix >= 0 && ix + length + KW - 1 <= shape.iw;
                alignas(64) Scalar sums[WIDTH]{};
                for (int ky = 0; ky < KH; ++ky)
                {
                    const auto iy = oy - options.padding[0] + ky;
                    for (int kx = 0; kx < KW; ++kx)
                    {
                        const auto coefficient = filter[ky * KW + kx];
                        if (iy >= 0 && iy < shape.ih && interior_x)
                        {
                            const auto* values = source + iy * shape.iw + ix + kx;
                            for (Index lane = 0; lane < length; ++lane)
                                sums[lane] += values[lane] * coefficient;
                        }
                        else
                        {
                            for (Index lane = 0; lane < length; ++lane)
                            {
                                const auto sx = ix + lane + kx;
                                const auto value = iy >= 0 && iy < shape.ih && sx >= 0 && sx < shape.iw
                                    ? source[iy * shape.iw + sx] : Scalar(0);
                                // Keep zero*NaN/Inf at padded positions, as in the GEMM path.
                                sums[lane] += value * coefficient;
                            }
                        }
                    }
                }
                auto* destination = y + row * shape.ow + start;
                for (Index lane = 0; lane < length; ++lane)
                    destination[lane] = b ? sums[lane] + b[channel] : sums[lane];
            }
        }

        template <typename Scalar>
        void dispatch(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                      const ConvShape& shape, const ConvOptions& options)
        {
            dispatchSmallKernel(shape, [&](auto h, auto w)
            {
                compute<Scalar, decltype(h)::value, decltype(w)::value>(input, weight, bias, output, shape, options);
            });
        }
    }

    void convCpuDirect(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                       const ConvShape& shape, const ConvOptions& options)
    {
#ifdef PLAMATRIX_USE_FLOAT
        if (input.dtype() == kFloat32) return dispatch<float>(input, weight, bias, output, shape, options);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (input.dtype() == kFloat64) return dispatch<double>(input, weight, bias, output, shape, options);
#endif
        throw std::invalid_argument("Conv2d scalar type disabled");
    }
}
