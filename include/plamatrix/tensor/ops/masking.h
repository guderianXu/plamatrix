#pragma once
#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Return C-order Int64 coordinates [K, rank], synchronizing for the exact output size.
    PLAMATRIX_API Tensor nonzero(const Tensor& input);
    /// Fixed-capacity nonzero: truncate or pad rows with fill_value. Does not read count on the host.
    PLAMATRIX_API Tensor nonzero_static(const Tensor& input, Index size, Index fill_value = -1);
    /// Broadcast input/mask, then return selected values in C order; mask must be Bool.
    PLAMATRIX_API Tensor masked_select(const Tensor& input, const Tensor& mask);
    PLAMATRIX_API Tensor logical_and(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor logical_or(const Tensor& input, const Tensor& other);
    PLAMATRIX_API Tensor logical_not(const Tensor& input);
    PLAMATRIX_API Tensor eq(const Tensor& input, const Tensor& other);
    inline Tensor eq(const Tensor& input, double other) { return input.eq(other); }
    inline Tensor eq(const Tensor& input, Index other) { return input.eq(other); }
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
    Tensor eq(const Tensor& input, Integer other) { return input.eq(other); }
    PLAMATRIX_API Tensor ne(const Tensor& input, const Tensor& other);
    inline Tensor ne(const Tensor& input, double other) { return input.ne(other); }
    inline Tensor ne(const Tensor& input, Index other) { return input.ne(other); }
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
    Tensor ne(const Tensor& input, Integer other) { return input.ne(other); }
    PLAMATRIX_API Tensor gt(const Tensor& input, const Tensor& other);
    inline Tensor gt(const Tensor& input, double other) { return input.gt(other); }
    inline Tensor gt(const Tensor& input, Index other) { return input.gt(other); }
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
    Tensor gt(const Tensor& input, Integer other) { return input.gt(other); }
    PLAMATRIX_API Tensor ge(const Tensor& input, const Tensor& other);
    inline Tensor ge(const Tensor& input, double other) { return input.ge(other); }
    inline Tensor ge(const Tensor& input, Index other) { return input.ge(other); }
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
    Tensor ge(const Tensor& input, Integer other) { return input.ge(other); }
    PLAMATRIX_API Tensor lt(const Tensor& input, const Tensor& other);
    inline Tensor lt(const Tensor& input, double other) { return input.lt(other); }
    inline Tensor lt(const Tensor& input, Index other) { return input.lt(other); }
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
    Tensor lt(const Tensor& input, Integer other) { return input.lt(other); }
    PLAMATRIX_API Tensor le(const Tensor& input, const Tensor& other);
    inline Tensor le(const Tensor& input, double other) { return input.le(other); }
    inline Tensor le(const Tensor& input, Index other) { return input.le(other); }
    template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
    Tensor le(const Tensor& input, Integer other) { return input.le(other); }
}
