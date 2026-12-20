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
    PM_HD inline Index offset(const Index* m, int slot, Index index)
    {
        const auto rank = m[0];
        Index result = m[1 + 5 * rank + slot];
        for (Index d = rank; d-- > 0;)
        {
            result += (index % m[1 + d]) * m[1 + (slot + 1) * rank + d];
            index /= m[1 + d];
        }
        return result;
    }
    PM_HD inline Index coordinate(const Index* m, Index index, Index axis)
    {
        for (Index d = m[0]; --d > axis;) index /= m[1 + d];
        return index % m[1 + axis];
    }
    template <typename T> PM_HD T addValue(T a, T b)
    {
        if constexpr (std::is_same_v<T, bool>) return a || b;
        else if constexpr (std::is_integral_v<T>)
            return static_cast<T>(static_cast<std::make_unsigned_t<T>>(a) + static_cast<std::make_unsigned_t<T>>(b));
        else return a + b;
    }
    template <typename T> PM_HD T apply(T a, T b, T upper, Op op)
    {
        if (op == Op::Add) return addValue(a, b);
        if (op == Op::Sub || op == Op::Neg || op == Op::Abs)
        {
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
            case Op::Round: return ::nearbyint(a);
            case Op::Remainder:
            {
                auto r = ::fmod(a, b);
                return r != 0 && ((r < 0) != (b < 0)) ? r + b : r;
            }
            default: return a;
            }
        }
    }
    template <typename T> PM_HD void solveOne(T* a, T* out, std::int32_t* info, Index batch, Index n, Index rhs)
    {
        info[batch] = 0;
        if (n == 0) return;
        a += batch * n * n;
        if (rhs != 0) out += batch * n * rhs;
        for (Index k = 0; k < n; ++k)
        {
            Index pivot = k;
            for (Index row = k + 1; row < n; ++row)
                if (::fabs(a[row * n + k]) > ::fabs(a[pivot * n + k])) pivot = row;
            if (a[pivot * n + k] == 0)
            {
                if (info[batch] == 0) info[batch] = static_cast<std::int32_t>(k + 1);
                continue;
            }
            for (Index col = 0; col < n; ++col)
            {
                const auto value = a[k * n + col];
                a[k * n + col] = a[pivot * n + col]; a[pivot * n + col] = value;
            }
            for (Index col = 0; col < rhs; ++col)
            {
                const auto value = out[k * rhs + col];
                out[k * rhs + col] = out[pivot * rhs + col]; out[pivot * rhs + col] = value;
            }
            for (Index row = k + 1; row < n; ++row)
            {
                const auto scale = a[row * n + k] / a[k * n + k];
                for (Index col = k + 1; col < n; ++col) a[row * n + col] -= scale * a[k * n + col];
                for (Index col = 0; col < rhs; ++col) out[row * rhs + col] -= scale * out[k * rhs + col];
            }
        }
        for (Index row = n; row-- > 0;)
            for (Index col = 0; col < rhs; ++col)
            {
                auto value = out[row * rhs + col];
                for (Index k = row + 1; k < n; ++k) value -= a[row * n + k] * out[k * rhs + col];
                out[row * rhs + col] = value / a[row * n + row];
            }
    }
    template <typename T>
    PM_HD void point(T* a, const T* b, const unsigned char* c, T* out, unsigned char* aux,
                     const Index* indices, const Index* m, Parameters p, Index i)
    {
        if (p.kind == Kind::Solve)
        {
            if constexpr (std::is_floating_point_v<T>)
                solveOne(a, out, reinterpret_cast<std::int32_t*>(aux), i, p.args[0], p.args[1]);
            return;
        }
        const auto target = offset(m, 3, i), ao = offset(m, 0, i), bo = offset(m, 1, i);
        const auto op = static_cast<Op>(p.op);
        if (p.kind == Kind::Elementwise)
        {
            if (op == Op::IsFinite)
                reinterpret_cast<bool*>(out)[target] = a[ao] == a[ao] &&
                    a[ao] <= std::numeric_limits<T>::max() && a[ao] >= std::numeric_limits<T>::lowest();
            else if (op == Op::Where) out[target] = c[offset(m, 2, i)] ? a[ao] : b[bo];
            else if (op == Op::Copy) out[target] = a[ao];
            else if (op == Op::Arange) out[target] = addValue(a[ao], apply(static_cast<T>(i), b[bo], T(0), Op::Mul));
            else out[target] = apply(a[ao], op == Op::Clamp ? b[0] : b[bo], op == Op::Clamp ? b[1] : T(0), op);
        }
        else if (p.kind == Kind::Pad)
        {
            Index source = m[1 + 5 * m[0]], rem = i;
            const auto extra = 5 * m[0] + 5;
            bool valid = true;
            for (Index d = m[0]; d-- > 0;)
            {
                auto x = rem % m[1 + d] - m[extra + m[0] + d]; rem /= m[1 + d];
                const auto length = m[extra + d];
                if (x < 0 || x >= length)
                {
                    if (p.op == 0) { valid = false; x = 0; }
                    else if (p.op == 1) x = x < 0 ? 0 : length - 1;
                    else if (p.op == 2) x = x < 0 ? -x : 2 * length - 2 - x;
                    else x = (x % length + length) % length;
                }
                source += x * m[1 + m[0] + d];
            }
            out[target] = valid ? a[source] : b[0];
        }
        else if (p.kind == Kind::Gather)
        {
            const auto axis = p.args[0], pos = coordinate(m, i, axis);
            const auto index_offset = p.args[1] ? p.args[3] + pos * p.args[4] : bo;
            const auto index = indices[index_offset];
            out[target] = a[ao + (index - pos) * m[1 + m[0] + axis]];
        }
        else if (p.kind == Kind::Reduce)
        {
            const auto base = m[1 + 5 * m[0]] + i * p.args[0];
            T value = 0;
            Index selected = 0;
            if (p.op != 0) value = a[base];
            for (Index j = p.op == 0 ? 0 : 1; j < p.args[0]; ++j)
            {
                const auto v = a[base + j];
                if (p.op == 0) value = addValue(value, v);
                else if ((value == value && v != v) || (p.op == 1 ? v > value : v < value))
                {
                    value = v; selected = j;
                }
            }
            out[target] = value;
            if (p.op != 0) reinterpret_cast<Index*>(aux)[i] = selected;
        }
        else if (p.kind == Kind::Scatter)
        {
            auto value = reinterpret_cast<const T*>(c)[offset(m, 2, i)];
            const auto axis = p.args[0], pos = coordinate(m, i, axis);
            const auto extra = 5 * m[0] + 5;
            bool active = true;
            for (Index d = 0; d < m[0]; ++d)
                if (d != axis && coordinate(m, i, d) >= m[extra + d]) active = false;
            if (active)
                for (Index j = 0; j < p.args[1]; ++j)
                    if (indices[bo + (j - pos) * m[1 + 2 * m[0] + axis]] == pos)
                        value = addValue(value, a[ao + (j - pos) * m[1 + m[0] + axis]]);
            out[target] = value;
        }
        else if (p.kind == Kind::Matmul)
        {
            T value = 0;
            for (Index k = 0; k < p.args[0]; ++k)
                value = addValue(value, apply(a[ao + k * p.args[1]], b[bo + k * p.args[2]], T(0), Op::Mul));
            out[target] = value;
        }
        else if constexpr (std::is_floating_point_v<T>)
        {
            solveOne(a, out, reinterpret_cast<std::int32_t*>(aux), i, p.args[0], p.args[1]);
        }
    }
}
#undef PM_HD
