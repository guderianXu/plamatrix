#include <algorithm>

#include "block_extrema.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        template <class T>
        __global__ void tileKernel(const T* input, TileGrid grid, Index* coords, bool* flags)
        {
            for (Index tile = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; tile < grid.count;
                 tile += static_cast<Index>(blockDim.x) * gridDim.x)
                evaluateTile(input, grid, tile, coords, flags);
        }
    }

    void blockExtremaCuda(const Tensor& input, TileGrid grid, Tensor& coords, Tensor& flags)
    {
        ::plamatrix::internal::cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = ::plamatrix::internal::cuda::NativeAccess::stream(execution);
        const auto groups = static_cast<unsigned>(std::min<Index>((grid.count - 1) / 256 + 1, 65535));
        auto* rows = coords.data_ptr<Index>();
        auto* keep = flags.data_ptr<bool>();
        if (input.dtype() == kFloat32)
            tileKernel<<<groups, 256, 0, stream>>>(input.data_ptr<float>(), grid, rows, keep);
        else
            tileKernel<<<groups, 256, 0, stream>>>(input.data_ptr<double>(), grid, rows, keep);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
