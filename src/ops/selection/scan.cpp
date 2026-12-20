#include <algorithm>

#include "scan.h"
#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/tensor.h"

namespace plamatrix::v1
{
    namespace
    {
        using internal::selection::Scan;
        using internal::selection::Prefix;

        template <typename T>
        void scanCpu(const Tensor& source, Tensor& result, Tensor& indices, Index n, Index inner, Scan op)
        {
            const T* x = source.data_ptr<T>();
            T* y = result.data_ptr<T>();
            Index* ids = indices.defined() ? indices.data_ptr<Index>() : nullptr;
            const Index rows = source.numel() / n;
#pragma omp parallel for if(rows > 32 && source.numel() >= 32768)
            for (Index row = 0; row < rows; ++row)
            {
                const Index base = row / inner * inner * n + row % inner;
                Prefix<T> acc{T{}, -1};
                for (Index i = 0; i < n; ++i)
                {
                    const Index pos = base + i * inner;
                    acc = combine(acc, Prefix<T>{x[pos], i}, op);
                    y[pos] = acc.value;
                    if (ids) ids[pos] = acc.index;
                }
            }
        }

        // Portable backends use logarithmic doubling on the device, without host reads.
        std::tuple<Tensor, Tensor> portableScan(const Tensor& input, Index dim, Scan op)
        {
            const auto n = input.size(dim);
            auto v = input.clone();
            Tensor ids;
            if (op != Scan::Sum)
            {
                auto shape = input.sizes();
                std::fill(shape.begin(), shape.end(), 1);
                shape[dim] = n;
                const auto opts = input.options().dtype(kInt64);
                ids = zeros(input.sizes(), opts) + arange(n, opts).view(shape);
            }
            for (Index step = 1; step < n;)
            {
                const auto left = v.narrow(dim, 0, n - step);
                const auto right = v.narrow(dim, step, n - step);
                Tensor tail;
                if (op == Scan::Sum)
                    tail = left + right;
                else
                {
                    auto earlier = op == Scan::Max ? left.ge(right) : left.le(right);
                    earlier = earlier.logical_or(left.ne(left));
                    tail = where(earlier, left, right);
                    const auto chosen = where(earlier, ids.narrow(dim, 0, n - step), ids.narrow(dim, step, n - step));
                    ids = cat({ids.narrow(dim, 0, step), chosen}, dim);
                }
                v = cat({v.narrow(dim, 0, step), tail}, dim);
                if (step >= n - step) break;
                step *= 2;
            }
            return {std::move(v), std::move(ids)};
        }

        std::tuple<Tensor, Tensor> scan(const Tensor& input, Index dim, Scan op)
        {
            const auto dtype = input.dtype();
            dim = internal::tensor::normalizeDimension(dim, std::max<Index>(input.dim(), 1));
            const auto type = dtype == kFloat32 || dtype == kFloat64 ? dtype : kInt64;
            const auto source = input.to(type).contiguous();
            const auto n = input.dim() ? input.size(dim) : 1;
            Tensor v, ids;
            if (source.numel() && input.dim() && !source.is_cpu() && !source.is_cuda())
            {
                std::tie(v, ids) = portableScan(source, dim, op);
            }
            else
            {
                v = empty(input.sizes(), source.options());
                if (op != Scan::Sum) ids = empty(input.sizes(), input.options().dtype(kInt64));
                if (source.numel())
                {
                    const Index inner = input.dim() ? source.stride(dim) : 1;
                    auto& storage = internal::tensor::Access::storage(source);
                    std::lock_guard<std::recursive_mutex> lock(storage.context->mutex);
                    if (n == 1)
                    {
                        v.copy_(source);
                        if (ids.defined()) ids.fill_(0);
                    }
#ifdef PLAMATRIX_WITH_CUDA
                    else if (source.is_cuda()) internal::selection::scanCuda(source, v, ids, n, inner, op);
#endif
                    else if (type == kFloat32) scanCpu<float>(source, v, ids, n, inner, op);
                    else if (type == kFloat64) scanCpu<double>(source, v, ids, n, inner, op);
                    else scanCpu<Index>(source, v, ids, n, inner, op);
                }
            }
            if (op != Scan::Sum && type != dtype) v = v.to(dtype);
            return {std::move(v), std::move(ids)};
        }
    }

    Tensor cumsum(const Tensor& input, Index dim) { return std::get<0>(scan(input, dim, Scan::Sum)); }
    std::tuple<Tensor, Tensor> cummax(const Tensor& x, Index dim) { return scan(x, dim, Scan::Max); }
    std::tuple<Tensor, Tensor> cummin(const Tensor& x, Index dim) { return scan(x, dim, Scan::Min); }
}
