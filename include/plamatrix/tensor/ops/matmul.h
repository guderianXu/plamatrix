#pragma once
#include "plamatrix/tensor/tensor.h"
namespace plamatrix::v1
{
    /// Vector/matrix multiplication with broadcasting of leading batch axes. Dtypes must match.
    PLAMATRIX_API Tensor matmul(const Tensor& input, const Tensor& other);
}
