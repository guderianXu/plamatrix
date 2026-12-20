#pragma once
#include <array>
#include "plamatrix/core/types.h"

namespace plamatrix::v1::nn
{
    /// LibTorch-style max-pooling parameters; stride defaults to kernel_size.
    template <std::size_t D> class MaxPoolOptions
    {
    public:
        MaxPoolOptions(Index kernel_size) { _kernel.fill(kernel_size); _stride = _kernel; _dilation.fill(1); }
        MaxPoolOptions(std::array<Index, D> kernel_size) : _kernel(kernel_size), _stride(kernel_size)
        {
            _dilation.fill(1);
        }
        MaxPoolOptions& kernel_size(Index v) { _kernel.fill(v); return *this; }
        MaxPoolOptions& kernel_size(std::array<Index, D> v) { _kernel = v; return *this; }
        const auto& kernel_size() const { return _kernel; }
        MaxPoolOptions& stride(Index v) { _stride.fill(v); return *this; }
        MaxPoolOptions& stride(std::array<Index, D> v) { _stride = v; return *this; }
        const auto& stride() const { return _stride; }
        MaxPoolOptions& padding(Index v) { _padding.fill(v); return *this; }
        MaxPoolOptions& padding(std::array<Index, D> v) { _padding = v; return *this; }
        const auto& padding() const { return _padding; }
        MaxPoolOptions& dilation(Index v) { _dilation.fill(v); return *this; }
        MaxPoolOptions& dilation(std::array<Index, D> v) { _dilation = v; return *this; }
        const auto& dilation() const { return _dilation; }
        MaxPoolOptions& ceil_mode(bool v) { _ceil = v; return *this; }
        bool ceil_mode() const { return _ceil; }
    private:
        std::array<Index, D> _kernel, _stride, _padding{}, _dilation;
        bool _ceil = false;
    };
    using MaxPool2dOptions = MaxPoolOptions<2>;
    using MaxPool3dOptions = MaxPoolOptions<3>;
}

namespace plamatrix::v1::nn::functional
{
    using MaxPool2dFuncOptions = MaxPool2dOptions;
    using MaxPool3dFuncOptions = MaxPool3dOptions;
}
