#pragma once

#include <optional>
#include <vector>

#include "plamatrix/core/types.h"

namespace plamatrix::internal::tensor
{
    // Metadata checks shared by containers and operators, with no device/runtime dependency.
    Index checkedProduct(const std::vector<Index>& shape);
    Index checkedMultiply(Index left, Index right);
    std::vector<Index> contiguousStrides(const std::vector<Index>& shape);
    std::optional<std::vector<Index>> viewStrides(const std::vector<Index>& sizes,
                                                const std::vector<Index>& strides,
                                                const std::vector<Index>& shape);
    Index normalizeDimension(Index dimension, Index rank);
    bool nonOverlapping(const std::vector<Index>& sizes, const std::vector<Index>& strides, bool dense = false);
}
