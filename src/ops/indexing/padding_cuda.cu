#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "padding_cuda.h"
#include "plamatrix/internal/cuda/native.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        struct Plan
        {
            int input_h, input_w, output_h, output_w, top, left, tiles_x, tiles_y, planes;
        };

        __device__ int coordinate(int position, int before, int length)
        {
            if (before >= 0) return position < before ? 0 : min(position - before, length - 1);
            const auto crop = -before;
            // Clamp before adding a negative pad's crop to avoid signed coordinate overflow.
            return position >= length - crop ? length - 1 : position + crop;
        }

        template <typename T>
        __global__ void replicate(const T* input, T* output, Plan plan)
        {
            // One warp spans one row: rectangular tiles need no per-element division/modulo.
            for (Index plane = blockIdx.z; plane < plan.planes; plane += gridDim.z)
            for (Index tile_y = blockIdx.y; tile_y < plan.tiles_y; tile_y += gridDim.y)
            {
                const auto y = static_cast<int>(tile_y) * 8 + threadIdx.y;
                if (y >= plan.output_h) continue;
                const auto source_y = coordinate(static_cast<int>(y), plan.top, plan.input_h);
                const auto source_row = (static_cast<int>(plane) * plan.input_h + source_y) * plan.input_w;
                const auto target_row = (static_cast<int>(plane) * plan.output_h + y) * plan.output_w;
                for (Index tile_x = blockIdx.x; tile_x < plan.tiles_x; tile_x += gridDim.x)
                {
                    const auto x = static_cast<int>(tile_x) * 32 + threadIdx.x;
                    if (x >= plan.output_w) continue;
                    const auto source_x = coordinate(static_cast<int>(x), plan.left, plan.input_w);
                    output[target_row + x] = input[source_row + source_x];
                }
            }
        }

        template <typename T>
        void execute(const Tensor& input, Tensor& output, Plan plan, cudaStream_t stream)
        {
            const dim3 groups(std::min(plan.tiles_x, 65535), std::min(plan.tiles_y, 65535),
                std::min(plan.planes, 65535));
            replicate<<<groups, dim3(32, 8), 0, stream>>>(input.data_ptr<T>(), output.data_ptr<T>(), plan);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    bool replicatePadCuda(const Tensor& input, Tensor& output, const std::vector<Index>& before)
    {
        if (!input.is_cuda() || !input.is_contiguous() || (input.dim() != 3 && input.dim() != 4)) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_FAST_PAD");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled) return false;
        if (output.numel() == 0) return true;
        constexpr auto LIMIT = std::numeric_limits<int>::max();
        const auto rank = input.dim();
        if (input.numel() > LIMIT || output.numel() > LIMIT ||
            before[rank - 2] < -Index(LIMIT) || before[rank - 2] > LIMIT ||
            before[rank - 1] < -Index(LIMIT) || before[rank - 1] > LIMIT) return false;
        const auto output_w = static_cast<int>(output.size(-1));
        Plan plan{static_cast<int>(input.size(-2)), static_cast<int>(input.size(-1)),
            static_cast<int>(output.size(-2)), output_w, static_cast<int>(before[rank - 2]),
            static_cast<int>(before[rank - 1]), (output_w - 1) / 32 + 1,
            static_cast<int>((output.size(-2) - 1) / 8 + 1),
            static_cast<int>(output.numel() / output_w / output.size(-2))};
        auto& owner = *tensor::Access::storage(input).context;
        auto lock = owner.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
        const auto stream = cuda::NativeAccess::stream(*owner.execution);
        switch (input.dtype())
        {
        case kFloat32: execute<float>(input, output, plan, stream); break;
        case kFloat64: execute<double>(input, output, plan, stream); break;
        case kInt64: execute<Index>(input, output, plan, stream); break;
        case kInt32: execute<std::int32_t>(input, output, plan, stream); break;
        case kUInt8: execute<std::uint8_t>(input, output, plan, stream); break;
        case kUInt16: execute<std::uint16_t>(input, output, plan, stream); break;
        case kBool: execute<bool>(input, output, plan, stream); break;
        }
        owner.execution->synchronize();
        return true;
    }
}
