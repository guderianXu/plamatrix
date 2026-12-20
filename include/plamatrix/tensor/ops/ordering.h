#pragma once

#include "plamatrix/tensor/tensor.h"

#define PLAMATRIX_TENSOR_ORDERING_API 1

namespace plamatrix::v1
{
    /// Stable values and original Int64 indices along dim. NaNs sort high, ties keep input order.
    /// Negative axes are accepted. Invalid axes throw out_of_range.
    PLAMATRIX_API std::tuple<Tensor, Tensor> sort(const Tensor& input, Index dim = -1, bool descending = false);
    /// Explicit stable spelling of sort. Both return independent values and indices.
    PLAMATRIX_API std::tuple<Tensor, Tensor> stable_sort(const Tensor& input, Index dim = -1, bool descending = false);
    /// Stable axis permutation, ascending unless descending is true.
    PLAMATRIX_API Tensor argsort(const Tensor& input, Index dim = -1, bool descending = false);
    /// One-based ascending rank and original axis index. Empty axes and invalid k throw invalid_argument.
    PLAMATRIX_API std::tuple<Tensor, Tensor> kthvalue(const Tensor& input, Index k, Index dim = -1,
                                                    bool keepdim = false);
    /// Lower middle value of all elements. Even-sized inputs are not averaged.
    PLAMATRIX_API Tensor median(const Tensor& input);
    /// Lower middle value and index along dim, following kthvalue ordering. Empty axes throw.
    PLAMATRIX_API std::tuple<Tensor, Tensor> median(const Tensor& input, Index dim, bool keepdim = false);
    /// Inclusive prefix sum. Integral and boolean inputs accumulate in Int64.
    PLAMATRIX_API Tensor cumsum(const Tensor& input, Index dim);
    /// Inclusive prefix maximum and first axis index. The first NaN propagates.
    PLAMATRIX_API std::tuple<Tensor, Tensor> cummax(const Tensor& input, Index dim);
    /// Inclusive prefix minimum and first axis index. The first NaN propagates.
    PLAMATRIX_API std::tuple<Tensor, Tensor> cummin(const Tensor& input, Index dim);
}
