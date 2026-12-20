#include <algorithm>
#include "algorithm.h"
#include "plamatrix/internal/ops/indexing.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        template <typename Scalar>
        void typed(const Task& t)
        {
            const auto* a = t.a->data_ptr<Scalar>();
            if (t.operation == Operation::Predicate)
            {
                const auto* b = t.b->data_ptr<Scalar>();
                auto* out = t.out->data_ptr<bool>();
#pragma omp parallel for if(t.out->numel() > 4096)
                for (Index i = 0; i < t.out->numel(); ++i)
                    out[i] = evaluate(a[t.a->numel() == 1 ? 0 : i], b[t.b->numel() == 1 ? 0 : i], t.predicate);
            }
            else if (t.operation == Operation::Gather)
            {
                const auto* indices = t.b->data_ptr<Index>();
                auto* out = t.out->data_ptr<Scalar>();
#pragma omp parallel for if(t.out->numel() > 4096)
                for (Index i = 0; i < t.out->numel(); ++i)
                    out[i] = indices[i] >= 0 ? a[indices[i]] : static_cast<Scalar>(t.fill);
            }
            else if (t.operation == Operation::Neighborhood)
            {
                if constexpr (std::is_floating_point_v<Scalar>)
                {
#pragma omp parallel for if(t.out->numel() > 4096)
                    for (Index i = 0; i < t.out->numel(); ++i)
                    {
                        const auto value = neighborhoodValue(a, i, t.plan);
                        if (t.plan.extrema) t.out->data_ptr<bool>()[i] = value != 0;
                        else t.out->data_ptr<Scalar>()[i] = value;
                    }
                }
            }
        }
    }
    void cpu(const Task& t)
    {
        if (t.operation == Operation::Compact)
        {
            const auto n = t.a->numel();
            const auto* flags = t.a->data_ptr<bool>();
            DenseStorage<Index, Device::CPU> counts(n, 1);
            for (Index i = 0; i < n; ++i) counts(i, 0) = flags[i] ? 1 : 0;
            const auto offsets = exclusiveScan(counts);
            auto* indices = t.out->data_ptr<Index>();
            std::fill(indices, indices + n, Index(-1));
            for (Index i = 0; i < n; ++i) if (flags[i]) indices[offsets(i, 0)] = i;
            t.count->data_ptr<Index>()[0] = n == 0 ? 0 : offsets(n - 1, 0) + counts(n - 1, 0);
            return;
        }
        if (t.operation == Operation::Coordinates)
        {
            const auto* ids = t.a->data_ptr<Index>();
            auto* out = t.out->data_ptr<Index>();
            const auto rank = static_cast<Index>(t.shape.size());
            for (Index row = 0; row < t.out->size(0); ++row)
            {
                auto value = row < t.a->numel() ? ids[row] : -1;
                for (Index axis = rank; axis-- > 0;)
                {
                    out[row * rank + axis] = value < 0 ? t.fill : value % t.shape[static_cast<std::size_t>(axis)];
                    if (value >= 0) value /= t.shape[static_cast<std::size_t>(axis)];
                }
            }
            return;
        }
        if (t.a->dtype() == kBool) return typed<bool>(t);
        if (t.a->dtype() == kInt64) return typed<Index>(t);
#ifdef PLAMATRIX_USE_FLOAT
        if (t.a->dtype() == kFloat32) return typed<float>(t);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (t.a->dtype() == kFloat64) return typed<double>(t);
#endif
        throw std::invalid_argument("Candidate dtype disabled");
    }
}
