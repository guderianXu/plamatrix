#pragma once
#include "plamatrix/tensor/tensor.h"
namespace plamatrix::v1
{
    /// Concatenate along an existing axis, or insert a new axis; all inputs share a device.
    PLAMATRIX_API Tensor cat(const std::vector<Tensor>& tensors, Index dim = 0);
    PLAMATRIX_API Tensor stack(const std::vector<Tensor>& tensors, Index dim = 0);
    /// Half-open numeric range. Integral bounds/step infer Int64 unless options specifies dtype.
    PLAMATRIX_API Tensor arange(Scalar end, TensorOptions options = {});
    PLAMATRIX_API Tensor arange(Scalar start, Scalar end, TensorOptions options = {});
    PLAMATRIX_API Tensor arange(Scalar start, Scalar end, Scalar step, TensorOptions options = {});
    /// Select scalar/vector Int64 indices along dim; negative/out-of-range indices throw.
    PLAMATRIX_API Tensor index_select(const Tensor& input, Index dim, const Tensor& index);
    /// Output has index's shape. No broadcasting; nonempty index must match input rank.
    PLAMATRIX_API Tensor gather(const Tensor& input, Index dim, const Tensor& index, bool sparse_grad = false);
}
