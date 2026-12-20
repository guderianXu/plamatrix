#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <vector>

#include "plamatrix/internal/ops/selection.h"

namespace plamatrix::internal::selection
{
    namespace
    {
        template <typename Scalar>
        bool better(Scalar a, Index ia, Scalar b, Index ib, bool largest)
        {
            if (ia < 0) return false;
            if (ib < 0) return true;
            if constexpr (std::is_floating_point_v<Scalar>)
            {
                const auto an = std::isnan(a), bn = std::isnan(b);
                if (an != bn) return largest ? an : bn;
                if (an) return ia < ib;
            }
            if (a == b) return ia < ib;
            return largest ? a > b : a < b;
        }

        template <typename Scalar>
        void compute(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                     TopkShape p, bool largest)
        {
            const auto* x = static_cast<const Scalar*>(input.pointer()) + p.offset;
            auto* y = static_cast<Scalar*>(values.pointer());
            auto* out_indices = static_cast<Index*>(indices.pointer());
            // No allocation inside an OpenMP region: generic-k scratch allocation can throw.
            if (p.k <= 2 && p.first == 0)
            {
#pragma omp parallel for if(p.lanes > 32)
                for (Index lane = 0; lane < p.lanes; ++lane)
                {
                    const auto start = (lane / p.inner) * p.axis * p.inner + lane % p.inner;
                    Scalar first{}, second{};
                    Index i1 = -1, i2 = -1;
                    for (Index j = 0; j < p.axis; ++j)
                    {
                        const auto value = x[start + j * p.inner];
                        if (better(value, j, first, i1, largest))
                        {
                            second = first; i2 = i1; first = value; i1 = j;
                        }
                        else if (better(value, j, second, i2, largest))
                        {
                            second = value; i2 = j;
                        }
                    }
                    const auto out = (lane / p.inner) * p.k * p.inner + lane % p.inner;
                    y[out] = first; out_indices[out] = i1;
                    if (p.k == 2)
                    {
                        y[out + p.inner] = second; out_indices[out + p.inner] = i2;
                    }
                }
                return;
            }
            std::vector<Index> order(static_cast<std::size_t>(p.axis));
            for (Index lane = 0; lane < p.lanes; ++lane)
            {
                const auto start = (lane / p.inner) * p.axis * p.inner + lane % p.inner;
                std::iota(order.begin(), order.end(), Index(0));
                const auto compare = [&](Index a, Index b)
                {
                    return better(x[start + a * p.inner], a, x[start + b * p.inner], b, largest);
                };
                if (p.first != 0 || !p.sorted)
                {
                    const Index pivot = p.first ? p.first : p.k - 1;
                    std::nth_element(order.begin(), order.begin() + pivot, order.end(), compare);
                }
                else if (p.k == p.axis)
                    std::sort(order.begin(), order.end(), compare);
                else
                    std::partial_sort(order.begin(), order.begin() + p.k, order.end(), compare);
                for (Index j = 0; j < p.k; ++j)
                {
                    const auto out = (lane / p.inner) * p.k * p.inner + j * p.inner + lane % p.inner;
                    out_indices[out] = order[static_cast<std::size_t>(j + p.first)];
                    y[out] = x[start + out_indices[out] * p.inner];
                }
            }
        }
    }

    void topkCpu(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                 TopkShape shape, bool largest)
    {
        if (input.dtype == kInt64) return compute<Index>(input, values, indices, shape, largest);
#ifdef PLAMATRIX_USE_FLOAT
        if (input.dtype == kFloat32) return compute<float>(input, values, indices, shape, largest);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (input.dtype == kFloat64) return compute<double>(input, values, indices, shape, largest);
#endif
        throw std::invalid_argument("topk dtype disabled in this build");
    }
}
