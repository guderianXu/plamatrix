#pragma once
#include <cmath>
#include <limits>
#include <type_traits>
#include "plamatrix/internal/ops/tensor_ops.h"

#ifdef __CUDACC__
#define PM_HD __host__ __device__
#else
#define PM_HD
#endif
namespace plamatrix::internal::tensorops
{
    template <typename T> PM_HD T addValue(T a, T b)
    {
        if constexpr (std::is_same_v<T, bool>) return a || b;
        else if constexpr (std::is_integral_v<T>)
            return static_cast<T>(static_cast<std::make_unsigned_t<T>>(a) + static_cast<std::make_unsigned_t<T>>(b));
        else return a + b;
    }
    template <typename T> PM_HD T roundEven(T value)
    {
#ifdef __CUDA_ARCH__
        // Device nearbyint always rounds ties to even.
        return ::nearbyint(value);
#else
        // Fractional inputs are small enough to test parity exactly. Truncation
        // preserves signed zero and does not consult the caller's rounding mode.
        if (!std::isfinite(value)) return value;
        const T whole = std::trunc(value);
        const T fraction = std::abs(value - whole);
        if (fraction > T(0.5) || (fraction == T(0.5) && static_cast<Index>(whole) % 2 != 0))
            return whole + std::copysign(T(1), value);
        return whole;
#endif
    }

    template <typename T> PM_HD T apply(T a, T b, T upper, Op op)
    {
        if (op == Op::Add) return addValue(a, b);
        if (op == Op::Sub || op == Op::Neg || op == Op::Abs)
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (op == Op::Neg) return -a;
                if (op == Op::Abs) return ::fabs(a);
            }
            const auto x = op == Op::Sub ? a : T(0);
            const auto y = op == Op::Sub ? b : a;
            if (op == Op::Abs && a >= 0) return a;
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
                return static_cast<T>(static_cast<std::make_unsigned_t<T>>(x) - static_cast<std::make_unsigned_t<T>>(y));
            else return x - y;
        }
        if (op == Op::Mul)
        {
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
                return static_cast<T>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b));
            else return a * b;
        }
        if (op == Op::Clamp)
            return a != a ? a : b != b ? b : upper != upper ? upper : b > upper ? upper : a < b ? b : a > upper ? upper : a;
        if constexpr (std::is_integral_v<T>)
        {
            if (op == Op::Remainder)
            {
                if (b == 0 || (std::is_signed_v<T> && a == std::numeric_limits<T>::min() && b == T(-1))) return 0;
                auto r = a % b;
                return static_cast<T>(r != 0 && ((r < 0) != (b < 0)) ? r + b : r);
            }
            if (op == Op::BitXor) return a ^ b;
            if (op == Op::BitAnd) return a & b;
            if (op == Op::LeftShift || op == Op::RightShift)
            {
                constexpr auto bits = sizeof(T) * 8;
                if (b < 0 || static_cast<std::uint64_t>(b) >= bits)
                    return op == Op::RightShift && a < 0 ? T(-1) : T(0);
                if constexpr (!std::is_same_v<T, bool>)
                    return op == Op::LeftShift ? static_cast<T>(static_cast<std::make_unsigned_t<T>>(a) << b) : a >> b;
            }
            return a;
        }
        else
        {
            switch (op)
            {
            case Op::Div: return a / b;
            case Op::Sqrt: return ::sqrt(a);
            case Op::Exp: return ::exp(a);
            case Op::Sin: return ::sin(a);
            case Op::Cos: return ::cos(a);
            case Op::Atan2: return ::atan2(a, b);
            case Op::Floor: return ::floor(a);
            case Op::Round: return roundEven(a);
            case Op::Remainder:
            {
                auto r = ::fmod(a, b);
                return r != 0 && ((r < 0) != (b < 0)) ? r + b : r;
            }
            default: return a;
            }
        }
    }
}
#undef PM_HD
