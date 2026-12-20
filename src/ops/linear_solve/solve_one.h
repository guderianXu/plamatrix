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
}
#undef PM_HD
