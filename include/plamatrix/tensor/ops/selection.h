#pragma once

#include <tuple>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Return (values, Int64 indices) for k elements along dim, on the input device.
    /// dim defaults to the last axis. largest=false selects minima. sorted=false permits any order.
    /// NaNs compare above finite values; ties select lower indices. Invalid dim/k throw.
    PLAMATRIX_API std::tuple<Tensor, Tensor> topk(const Tensor& input, Index k, Index dim = -1,
                                               bool largest = true, bool sorted = true);
}
