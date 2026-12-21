#include "block_extrema.h"
#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/tensor/ops/extrema.h"

namespace plamatrix::v1
{
    namespace
    {
        template <class T>
        void evaluateCpu(const Tensor& input, internal::candidates::TileGrid grid, Tensor& coords, Tensor& flags)
        {
            const auto* data = input.data_ptr<T>();
            auto* rows = coords.data_ptr<Index>();
            auto* keep = flags.data_ptr<bool>();
            const Index count = grid.count;
            for (Index i = 0; i < count; ++i)
                internal::candidates::evaluateTile(data, grid, i, rows, keep);
        }
    }

    Tensor block_extrema3d(const Tensor& volume, Index spatial_border)
    {
        if (volume.dim() != 3 || spatial_border < 1 || (!volume.is_cpu() && !volume.is_cuda()) ||
            (volume.dtype() != kFloat32 && volume.dtype() != kFloat64))
            throw std::invalid_argument("block_extrema3d requires a CPU/CUDA floating volume and a positive border");
        const auto d = volume.size(0), h = volume.size(1), w = volume.size(2);
        const auto options = volume.options().dtype(kInt64);
        if (d < 3 || !h || !w || spatial_border > (h - 1) / 2 || spatial_border > (w - 1) / 2)
            return empty({0, 3}, options);
        const auto rows = (h - 2 * spatial_border + 1) / 2, cols = (w - 2 * spatial_border + 1) / 2;
        // Each tile fits in the volume, even when its last lane is an excluded border point.
        const auto count = ((d - 1) / 2) * rows * cols;
        const internal::candidates::TileGrid grid{d, h, w, spatial_border, rows, cols, count};
        const auto input = volume.contiguous();
        auto coords = internal::tensor::emptyForWrite({2 * count, 3}, options);
        auto flags = internal::tensor::emptyForWrite({2 * count}, volume.options().dtype(kBool));
#ifdef PLAMATRIX_WITH_CUDA
        if (volume.is_cuda()) internal::candidates::blockExtremaCuda(input, grid, coords, flags);
        else
#endif
        if (volume.dtype() == kFloat32) evaluateCpu<float>(input, grid, coords, flags);
        else evaluateCpu<double>(input, grid, coords, flags);
        const auto selected = flags.nonzero();
        return coords.index_select(0, selected.view({selected.numel()}));
    }
}
