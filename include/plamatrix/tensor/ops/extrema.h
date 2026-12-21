#pragma once
#include "plamatrix/tensor/tensor.h"

#define PLAMATRIX_TENSOR_BLOCK_EXTREMA_API 1

namespace plamatrix::v1
{
    /// Signed 2x2x2 tile extrema, strict against neighbors outside each tile.
    /// Returns Int64 [N,3] coordinates in tile order, maximum then minimum. CPU/CUDA floating [D,H,W].
    /// One excluded depth plane at each end, spatial_border >= 1 on each side.
    PLAMATRIX_API Tensor block_extrema3d(const Tensor& volume, Index spatial_border = 1);

    /// PlaMatrix extension for strict/non-strict neighborhood extrema; both signs by default.
    /// Reject non-finite centers/neighbors; retain abs(center) >= threshold (finite, nonnegative).
    class LocalExtremaOptions
    {
    public:
        explicit LocalExtremaOptions(Index kernel_size = 3) : _kernel(kernel_size) {}
        LocalExtremaOptions& threshold(double v) { _threshold = v; return *this; }
        LocalExtremaOptions& strict(bool v) { _strict = v; return *this; }
        LocalExtremaOptions& exclude_border(bool v) { _border = v; return *this; }
        LocalExtremaOptions& maxima(bool v) { _maxima = v; return *this; }
        LocalExtremaOptions& minima(bool v) { _minima = v; return *this; }
        Index kernel_size() const { return _kernel; }
        double threshold() const { return _threshold; }
        bool strict() const { return _strict; }
        bool exclude_border() const { return _border; }
        bool maxima() const { return _maxima; }
        bool minima() const { return _minima; }
    private:
        Index _kernel;
        double _threshold = 0;
        bool _strict = true, _border = true, _maxima = true, _minima = true;
    };
    /// Bool mask with unchanged shape. Last two/three axes define neighbors; leading axes are independent.
    /// Requires floating dtype, rank D..D+2, odd kernel >= 3, and at least one enabled extrema mode.
    PLAMATRIX_API Tensor local_extrema2d(const Tensor& input, const LocalExtremaOptions& options = LocalExtremaOptions());
    PLAMATRIX_API Tensor local_extrema3d(const Tensor& input, const LocalExtremaOptions& options = LocalExtremaOptions());
}
