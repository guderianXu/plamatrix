#pragma once

#include <array>
#include <cstddef>
#include <utility>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1::nn::detail
{
    template <typename Derived> class Conv2dSpatialOptions
    {
    public:
        Derived& stride(Index value) { return stride({value, value}); }
        Derived& stride(std::array<Index, 2> value) { _stride = value; return derived(); }
        const std::array<Index, 2>& stride() const noexcept { return _stride; }
        Derived& padding(Index value) { return padding({value, value}); }
        Derived& padding(std::array<Index, 2> value) { _padding = value; return derived(); }
        const std::array<Index, 2>& padding() const noexcept { return _padding; }
        Derived& dilation(Index value) { return dilation({value, value}); }
        Derived& dilation(std::array<Index, 2> value) { _dilation = value; return derived(); }
        const std::array<Index, 2>& dilation() const noexcept { return _dilation; }
        Derived& groups(Index value) { _groups = value; return derived(); }
        Index groups() const noexcept { return _groups; }
        /// Algorithm scratch budget, excluding inputs, weights and output; pointwise needs none.
        Derived& workspaceLimitBytes(std::size_t value) { _workspace_limit_bytes = value; return derived(); }
        std::size_t workspaceLimitBytes() const noexcept { return _workspace_limit_bytes; }
    private:
        Derived& derived() { return static_cast<Derived&>(*this); }
        std::array<Index, 2> _stride{1, 1};
        std::array<Index, 2> _padding{0, 0};
        std::array<Index, 2> _dilation{1, 1};
        Index _groups = 1;
        std::size_t _workspace_limit_bytes = 64 * 1024 * 1024;
    };
}

namespace plamatrix::v1::nn::functional
{
    class Conv2dFuncOptions : public detail::Conv2dSpatialOptions<Conv2dFuncOptions>
    {
    public:
        Conv2dFuncOptions& bias(Tensor value) { _bias = std::move(value); return *this; }
        const Tensor& bias() const noexcept { return _bias; }
    private:
        Tensor _bias;
    };

}

namespace plamatrix::v1::nn
{
    class Conv2dOptions : public detail::Conv2dSpatialOptions<Conv2dOptions>
    {
    public:
        Conv2dOptions(Index in_channels, Index out_channels, Index kernel_size)
            : Conv2dOptions(in_channels, out_channels, std::array<Index, 2>{kernel_size, kernel_size}) {}
        Conv2dOptions(Index in_channels, Index out_channels, std::array<Index, 2> kernel_size)
            : _in_channels(in_channels), _out_channels(out_channels), _kernel_size(kernel_size) {}
        Index in_channels() const noexcept { return _in_channels; }
        Index out_channels() const noexcept { return _out_channels; }
        const std::array<Index, 2>& kernel_size() const noexcept { return _kernel_size; }
        Conv2dOptions& bias(bool value) noexcept { _bias = value; return *this; }
        bool bias() const noexcept { return _bias; }
        Conv2dOptions& dtype(ScalarType value) noexcept
        {
            _tensor_options = _tensor_options.dtype(value);
            return *this;
        }
        Conv2dOptions& device(Device value) noexcept
        {
            _tensor_options = _tensor_options.device(value);
            return *this;
        }
        TensorOptions tensorOptions() const noexcept { return _tensor_options; }
    private:
        Index _in_channels;
        Index _out_channels;
        std::array<Index, 2> _kernel_size;
        bool _bias = true;
        TensorOptions _tensor_options;
    };

}
