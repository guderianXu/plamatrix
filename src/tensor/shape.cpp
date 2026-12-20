#include "plamatrix/internal/tensor/shape.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace plamatrix::internal::tensor
{
    Index checkedMultiply(Index left, Index right)
    {
        if (left < 0 || right < 0) throw std::invalid_argument("Tensor sizes must be nonnegative");
        if (right != 0 && left > std::numeric_limits<Index>::max() / right)
            throw std::overflow_error("Tensor size product overflows Index");
        return left * right;
    }

    Index checkedProduct(const std::vector<Index>& shape)
    {
        Index result = 1;
        for (auto size : shape)
        {
            result = checkedMultiply(result, size);
        }
        return result;
    }

    std::vector<Index> contiguousStrides(const std::vector<Index>& shape)
    {
        std::vector<Index> result(shape.size());
        Index stride = 1;
        for (std::size_t axis = shape.size(); axis-- > 0;)
        {
            result[axis] = stride;
            stride = checkedMultiply(stride, std::max<Index>(shape[axis], 1));
        }
        return result;
    }

    std::optional<std::vector<Index>> viewStrides(const std::vector<Index>& sizes,
                                                const std::vector<Index>& strides,
                                                const std::vector<Index>& shape)
    {
        if (sizes == shape) return strides;
        if (checkedProduct(sizes) == 0 || sizes.empty()) return contiguousStrides(shape);

        std::vector<Index> result(shape.size());
        std::size_t remaining = shape.size();
        // Each contiguous chunk can be split into new dimensions, but chunks cannot be merged.
        const auto assign_chunk = [&](Index count, Index base_stride)
        {
            Index consumed = 1;
            while (remaining > 0 && (consumed < count || shape[remaining - 1] == 1))
            {
                --remaining;
                result[remaining] = checkedMultiply(consumed, base_stride);
                consumed = checkedMultiply(consumed, shape[remaining]);
            }
            return consumed == count;
        };

        Index chunk_count = 1;
        Index chunk_stride = strides.back();
        for (std::size_t axis = sizes.size(); axis-- > 0;)
        {
            chunk_count = checkedMultiply(chunk_count, sizes[axis]);
            const bool boundary = axis == 0 || (sizes[axis - 1] != 1 &&
                strides[axis - 1] != checkedMultiply(chunk_count, chunk_stride));
            if (boundary)
            {
                if (!assign_chunk(chunk_count, chunk_stride)) return std::nullopt;
                chunk_count = 1;
                if (axis > 0) chunk_stride = strides[axis - 1];
            }
        }
        if (remaining != 0) return std::nullopt;
        return result;
    }

    Index normalizeDimension(Index dimension, Index rank)
    {
        if (dimension < 0) dimension += rank;
        if (dimension < 0 || dimension >= rank) throw std::out_of_range("Tensor dimension out of range");
        return dimension;
    }

    bool nonOverlapping(const std::vector<Index>& sizes, const std::vector<Index>& strides, bool dense)
    {
        if (checkedProduct(sizes) == 0) return true;
        std::vector<std::pair<Index, Index>> axes;
        for (std::size_t i = 0; i < sizes.size(); ++i)
            if (sizes[i] > 1) axes.emplace_back(strides[i], sizes[i]);
        std::sort(axes.begin(), axes.end());
        Index span = 1;
        for (const auto& axis : axes)
        {
            if (axis.first < span || (dense && axis.first != span)) return false;
            const auto tail = checkedMultiply(axis.first, axis.second - 1);
            if (tail > std::numeric_limits<Index>::max() - span) throw std::overflow_error("Tensor span overflow");
            span += tail;
        }
        return true;
    }
}
