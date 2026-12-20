#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include <math_constants.h>

#include "cuda_pooling.h"
#include "plamatrix/internal/cuda/native.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        constexpr int TILE_X = 32;
        constexpr int TILE_Y = 8;
        constexpr int SHARED_X = TILE_X + 2;
        constexpr int SHARED_Y = TILE_Y + 2;

        struct Plan
        {
            int input_h, input_w, output_h, output_w, top, left, tiles_x, tiles_y, planes;
        };

        template <typename T>
        __global__ void pool(const T* input, T* output, Plan plan)
        {
            __shared__ T pixels[SHARED_X * SHARED_Y];
            const auto negative_infinity = -static_cast<T>(CUDART_INF_F);
            const int lane = threadIdx.y * TILE_X + threadIdx.x;
            for (Index plane = blockIdx.z; plane < plan.planes; plane += gridDim.z)
            for (Index tile_y = blockIdx.y; tile_y < plan.tiles_y; tile_y += gridDim.y)
            for (Index tile_x = blockIdx.x; tile_x < plan.tiles_x; tile_x += gridDim.x)
            {
                for (int i = lane; i < SHARED_X * SHARED_Y; i += TILE_X * TILE_Y)
                {
                    // Halo coordinates can exceed int32 on the last partial tile; narrow only in range.
                    const Index iy = tile_y * TILE_Y + i / SHARED_X - plan.top;
                    const Index ix = tile_x * TILE_X + i % SHARED_X - plan.left;
                    pixels[i] = iy >= 0 && iy < plan.input_h && ix >= 0 && ix < plan.input_w
                        ? input[(static_cast<int>(plane) * plan.input_h + static_cast<int>(iy)) * plan.input_w +
                            static_cast<int>(ix)] : negative_infinity;
                }
                __syncthreads();
                const Index y = tile_y * TILE_Y + threadIdx.y;
                const Index x = tile_x * TILE_X + threadIdx.x;
                if (y < plan.output_h && x < plan.output_w)
                {
                    T best = negative_infinity;
#pragma unroll
                    for (int ky = 0; ky < 3; ++ky)
                    {
#pragma unroll
                        for (int kx = 0; kx < 3; ++kx)
                        {
                            const T value = pixels[(threadIdx.y + ky) * SHARED_X + threadIdx.x + kx];
                            // Keep the original row-major update order: first tied value, last NaN payload.
                            if (value != value || value > best) best = value;
                        }
                    }
                    output[(static_cast<int>(plane) * plan.output_h + static_cast<int>(y)) * plan.output_w +
                        static_cast<int>(x)] = best;
                }
                __syncthreads();
            }
        }

        template <typename T>
        void execute(const Tensor& input, Tensor& output, Plan plan, cudaStream_t stream)
        {
            const dim3 grid(std::min(plan.tiles_x, 65535), std::min(plan.tiles_y, 65535),
                std::min(plan.planes, 65535));
            pool<<<grid, dim3(TILE_X, TILE_Y), 0, stream>>>(input.data_ptr<T>(), output.data_ptr<T>(), plan);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    bool pool2dCuda(const Tensor& input, Tensor& output, const Neighborhood& p)
    {
        if (!input.is_cuda() || !input.is_contiguous() || p.extrema || p.kernel[1] != 3 || p.kernel[2] != 3 ||
            p.stride[1] != 1 || p.stride[2] != 1 || p.dilation[1] != 1 || p.dilation[2] != 1) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_TILED_POOL");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled) return false;
        if (output.numel() == 0) return true;
        constexpr auto LIMIT = std::numeric_limits<int>::max();
        if (input.numel() > LIMIT || output.numel() > LIMIT) return false;
        Plan plan{static_cast<int>(p.input[1]), static_cast<int>(p.input[2]),
            static_cast<int>(p.output[1]), static_cast<int>(p.output[2]),
            static_cast<int>(p.padding[1]), static_cast<int>(p.padding[2]),
            static_cast<int>((p.output[2] - 1) / TILE_X + 1),
            static_cast<int>((p.output[1] - 1) / TILE_Y + 1),
            static_cast<int>(output.numel() / p.output[1] / p.output[2])};
        auto& context = *tensor::Access::storage(input).context;
        auto lock = context.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
        const auto stream = cuda::NativeAccess::stream(*context.execution);
        switch (input.dtype())
        {
#ifdef PLAMATRIX_USE_FLOAT
        case kFloat32: execute<float>(input, output, plan, stream); break;
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        case kFloat64: execute<double>(input, output, plan, stream); break;
#endif
        default: throw std::invalid_argument("Pool2d scalar type disabled");
        }
        context.execution->synchronize();
        return true;
    }
}
