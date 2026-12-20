#pragma once
#include <cmath>
#include <limits>
#include <type_traits>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "../linear_solve/solve_one.h"
#include "scalar_ops.h"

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
    }
}
#undef PM_HD
