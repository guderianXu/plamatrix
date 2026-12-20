#pragma once
#include "plamatrix/tensor/tensor.h"
namespace plamatrix::v1::linalg
{
    /// Batched pivoted LU solve. Return (result, Int32 info); info=0 succeeds, positive means zero pivot.
    /// Batch dimensions broadcast; check_errors throws on nonzero info. Current execution is synchronous.
    PLAMATRIX_API std::tuple<Tensor, Tensor> solve_ex(const Tensor& A, const Tensor& B,
                                                    bool left = true, bool check_errors = false);
}
