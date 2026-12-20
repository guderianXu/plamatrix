#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>

#include "plamatrix/internal/cuda/native.h"
#include "../direct.h"

namespace plamatrix::internal::convolution
{
    namespace
    {
        constexpr int TILE_X = 32;
        constexpr int TILE_Y = 8;

        template <typename Scalar, int KH, int KW>
        __global__ void direct(const Scalar* input, const Scalar* weight, const Scalar* bias, Scalar* output,
                               ConvParameters p, Index planes, Index tile_count)
        {
            constexpr int SHARED_X = TILE_X + KW - 1;
            constexpr int SHARED_Y = TILE_Y + KH - 1;
            __shared__ Scalar pixels[SHARED_X * SHARED_Y];
            const int lane = threadIdx.y * TILE_X + threadIdx.x;
            const Index tiles_x = (static_cast<Index>(p.ow) - 1) / TILE_X + 1;
            for (Index plane = blockIdx.y; plane < planes; plane += gridDim.y)
            {
                const Index channel = plane % p.oc;
                for (Index tile = blockIdx.x; tile < tile_count; tile += gridDim.x)
                {
                    const Index oy = (tile / tiles_x) * TILE_Y;
                    const Index ox = (tile % tiles_x) * TILE_X;
                    for (int i = lane; i < SHARED_X * SHARED_Y; i += TILE_X * TILE_Y)
                    {
                        const Index iy = oy - p.ph + i / SHARED_X;
                        const Index ix = ox - p.pw + i % SHARED_X;
                        pixels[i] = iy >= 0 && iy < p.ih && ix >= 0 && ix < p.iw
                            ? input[(plane * p.ih + iy) * p.iw + ix] : Scalar(0);
                    }
                    __syncthreads();
                    if (oy + threadIdx.y < p.oh && ox + threadIdx.x < p.ow)
                    {
                        Scalar sum = 0;
#pragma unroll
                        for (int ky = 0; ky < KH; ++ky)
                        {
#pragma unroll
                            for (int kx = 0; kx < KW; ++kx)
                                sum += pixels[(threadIdx.y + ky) * SHARED_X + threadIdx.x + kx] *
                                       weight[channel * KH * KW + ky * KW + kx];
                        }
                        output[(plane * p.oh + oy + threadIdx.y) * p.ow + ox + threadIdx.x] =
                            bias ? sum + bias[channel] : sum;
                    }
                    __syncthreads();
                }
            }
        }

        template <typename Scalar>
        void dispatch(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                      const ConvShape& shape, ConvParameters parameters, cudaStream_t stream)
        {
            const auto tiles = tensor::checkedMultiply((shape.ow - 1) / TILE_X + 1, (shape.oh - 1) / TILE_Y + 1);
            const auto planes = tensor::checkedMultiply(shape.n, shape.oc);
            const dim3 grid(static_cast<unsigned>(std::min<Index>(tiles, 65535)),
                            static_cast<unsigned>(std::min<Index>(planes, 65535)));
            dispatchSmallKernel(shape, [&](auto h, auto w)
            {
                direct<Scalar, decltype(h)::value, decltype(w)::value><<<grid, dim3(TILE_X, TILE_Y), 0, stream>>>(
                    input.data_ptr<Scalar>(), weight.data_ptr<Scalar>(),
                    bias.defined() ? bias.data_ptr<Scalar>() : nullptr, output.data_ptr<Scalar>(),
                    parameters, planes, tiles);
            });
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    void convCudaDirect(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                        const ConvShape& shape, ConvParameters parameters)
    {
        ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
        auto& context = *tensor::Access::storage(output).context->execution;
        const auto stream = internal::cuda::NativeAccess::stream(context);
        switch (input.dtype())
        {
#ifdef PLAMATRIX_USE_FLOAT
        case kFloat32: dispatch<float>(input, weight, bias, output, shape, parameters, stream); break;
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        case kFloat64: dispatch<double>(input, weight, bias, output, shape, parameters, stream); break;
#endif
        default: throw std::invalid_argument("Conv2d scalar type disabled");
        }
        context.synchronize();
    }
}
