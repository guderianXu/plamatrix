#pragma once
#include "plamatrix/tensor/tensor.h"
#define PLAMATRIX_TENSOR_RANGE_API 1

namespace plamatrix::v1
{
    /// Synchronous inclusive finite-range check for CPU/CUDA Float32/64. Empty inputs pass.
    /// Invalid dtype/device or nonfinite/reversed bounds throw invalid_argument. NaNs fail.
    PLAMATRIX_API bool all_in_range(const Tensor& input, double lower, double upper);

    /// Sum all or selected axes; default integral accumulation is Int64. Empty reductions produce zero.
    /// Negative axes are accepted; repeated/invalid axes throw. Empty dims means all axes.
    PLAMATRIX_API Tensor sum(const Tensor& input, std::optional<ScalarType> dtype = std::nullopt);
    PLAMATRIX_API Tensor sum(const Tensor& input, const std::vector<Index>& dims, bool keepdim = false,
                            std::optional<ScalarType> dtype = std::nullopt);
    PLAMATRIX_API Tensor sum(const Tensor& input, Index dim, bool keepdim = false,
                            std::optional<ScalarType> dtype = std::nullopt);
    /// Left-fold one axis in increasing logical index, rounding each addition to input Float32/Float64.
    /// Empty axes return initial; NaNs propagate (payload unspecified), signed zero follows scalar addition.
    /// No reassociation or wider accumulator. Subnormal handling follows the device; not a cross-device bitwise promise.
    /// Invalid axes throw out_of_range; invalid dtypes throw invalid_argument. Completes before returning.
    PLAMATRIX_API Tensor ordered_sum(const Tensor& input, Index dim, bool keepdim = false, double initial = 0.0);
    /// Initial must have the input dtype/device and either one element or exactly the output shape.
    PLAMATRIX_API Tensor ordered_sum(const Tensor& input, Index dim, const Tensor& initial, bool keepdim = false);
    /// Return values and Int64 axis indices; ties/NaNs select the first position. Empty axes throw.
    PLAMATRIX_API std::tuple<Tensor, Tensor> max(const Tensor& input, Index dim, bool keepdim = false);
    PLAMATRIX_API std::tuple<Tensor, Tensor> min(const Tensor& input, Index dim, bool keepdim = false);
    /// Reduce all axes to a scalar; an empty input throws invalid_argument.
    PLAMATRIX_API Tensor max(const Tensor& input);
    PLAMATRIX_API Tensor min(const Tensor& input);
}
