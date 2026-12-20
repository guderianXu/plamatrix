#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/candidates.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        struct Shape
        {
            Index dimensions[8]{};
            int rank = 0;
        };

        __global__ void coordinatesKernel(const Index* ids, Index* output, Index rows,
            Index capacity, Shape shape, Index fill)
        {
            for (Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 row < rows; row += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                auto value = row < capacity ? ids[row] : Index(-1);
                for (int axis = shape.rank; axis-- > 0;)
                {
                    output[row * shape.rank + axis] = value < 0 ? fill : value % shape.dimensions[axis];
                    if (value >= 0) value /= shape.dimensions[axis];
                }
            }
        }
    }

    bool coordinatesCuda(const Tensor& indices, Tensor& output, const std::vector<Index>& shape, Index fill)
    {
        if (!indices.is_cuda() || shape.size() > 8) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_INLINE_COORDINATES");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled) return false;
        Shape plan;
        plan.rank = static_cast<int>(shape.size());
        std::copy(shape.begin(), shape.end(), plan.dimensions);
        auto& context = *tensor::Access::storage(indices).context;
        auto lock = context.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(indices.device().index());
        const auto stream = cuda::NativeAccess::stream(*context.execution);
        const auto rows = output.size(0);
        const auto blocks = static_cast<unsigned>(std::min<Index>((rows - 1) / 256 + 1, 65535));
        coordinatesKernel<<<blocks, 256, 0, stream>>>(indices.data_ptr<Index>(), output.data_ptr<Index>(),
            rows, indices.numel(), plan, fill);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        context.execution->synchronize();
        return true;
    }
}
