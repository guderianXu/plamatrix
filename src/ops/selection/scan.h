#pragma once

#include <type_traits>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::internal::selection
{
    enum class Scan { Sum, Max, Min };

    template <typename T> struct Prefix
    {
        T value;
        Index index;
    };

    template <typename T>
#ifdef __CUDACC__
    __host__ __device__
#endif
    inline Prefix<T> combine(Prefix<T> left, Prefix<T> right, Scan op)
    {
        if (left.index < 0) return right;
        if (right.index < 0) return left;
        if (op == Scan::Sum)
        {
            if constexpr (std::is_integral_v<T>)
            {
                using U = std::make_unsigned_t<T>;
                left.value = static_cast<T>(static_cast<U>(left.value) + static_cast<U>(right.value));
            }
            else left.value += right.value;
            return left;
        }
        // The left prefix always precedes the right prefix. Equal values and
        // equal NaNs retain the earliest logical index, including signed zeros.
        if (left.value != left.value) return left;
        if (right.value != right.value) return right;
        const bool replace = op == Scan::Max ? right.value > left.value : right.value < left.value;
        return replace ? right : left;
    }

#ifdef PLAMATRIX_WITH_CUDA
    void scanCuda(const Tensor& input, Tensor& output, Tensor& indices, Index length, Index inner, Scan op);
#endif
}
