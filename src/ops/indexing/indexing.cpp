#include <cmath>
#include <limits>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/tensor/ops/indexing.h"
#include "plamatrix/tensor/ops/reduction.h"

namespace plamatrix::v1
{
    namespace impl = internal::tensorops;
    namespace
    {
        void validateIndex(const Tensor& input, const Tensor& index, Index axis)
        {
            impl::sameDevice(input, index);
            if (index.dtype() != kInt64) throw std::invalid_argument("Index Tensor must have Int64 dtype");
            if (index.numel() == 0) return;
#ifdef PLAMATRIX_WITH_CUDA
            if (index.is_cuda()) return impl::checkIndicesCuda(index, input.size(axis));
#endif
            if (index.is_cpu())
            {
                const auto dense = index.contiguous();
                const auto* values = dense.data_ptr<Index>();
                const auto limit = static_cast<std::uint64_t>(input.size(axis));
                int invalid = 0;
#pragma omp parallel for reduction(|:invalid) if(dense.numel() > 16384)
                for (Index i = 0; i < dense.numel(); ++i)
                    invalid |= static_cast<std::uint64_t>(values[i]) >= limit;
                if (invalid) throw std::out_of_range("Tensor index exceeds source axis");
                return;
            }
            if (index.numel() && (index.min().item<Index>() < 0 || index.max().item<Index>() >= input.size(axis)))
                throw std::out_of_range("Tensor index exceeds source axis");
        }
    }
    Tensor cat(const std::vector<Tensor>& tensors, Index dim)
    {
        if (tensors.empty()) throw std::invalid_argument("cat requires a nonempty Tensor list");
        const Tensor* first = nullptr;
        ScalarType type = kBool;
        for (const auto& t : tensors)
        {
            impl::sameDevice(tensors.front(), t);
            type = impl::promoted(type, t.dtype());
            if (!(t.dim() == 1 && t.numel() == 0) && !first) first = &t;
        }
        if (!first) first = &tensors.front();
        dim = internal::tensor::normalizeDimension(dim, first->dim());
        auto shape = first->sizes(); shape[dim] = 0;
        for (const auto& t : tensors)
        {
            if (t.dim() == 1 && t.numel() == 0) continue;
            if (t.dim() != first->dim()) throw std::invalid_argument("cat rank mismatch");
            for (Index d = 0; d < t.dim(); ++d)
                if (d != dim && t.size(d) != first->size(d)) throw std::invalid_argument("cat shape mismatch");
            if (t.size(dim) > std::numeric_limits<Index>::max() - shape[dim]) throw std::overflow_error("cat size overflow");
            shape[dim] += t.size(dim);
        }
        auto result = empty(shape, first->options().dtype(type));
        Index start = 0;
        for (const auto& t : tensors)
        {
            if (t.numel() == 0) continue;
            auto destination = result.narrow(dim, start, t.size(dim));
            impl::copy(t.to(type), destination);
            start += t.size(dim);
        }
        return result;
    }
    Tensor stack(const std::vector<Tensor>& tensors, Index dim)
    {
        if (tensors.empty()) throw std::invalid_argument("stack requires a nonempty Tensor list");
        dim = internal::tensor::normalizeDimension(dim, tensors.front().dim() + 1);
        std::vector<Tensor> views;
        for (const auto& t : tensors)
        {
            if (t.sizes() != tensors.front().sizes()) throw std::invalid_argument("stack shape mismatch");
            auto shape = t.sizes(), strides = t.strides();
            shape.insert(shape.begin() + dim, 1); strides.insert(strides.begin() + dim, 0);
            views.push_back(internal::tensor::Access::view(t, std::move(shape), std::move(strides),
                internal::tensor::Access::offset(t)));
        }
        return cat(views, dim);
    }
    Tensor arange(Scalar end, TensorOptions options) { return arange(0, end, 1, options); }
    Tensor arange(Scalar start, Scalar end, TensorOptions options) { return arange(start, end, 1, options); }
    Tensor arange(Scalar start, Scalar end, Scalar step, TensorOptions options)
    {
        if (!options.has_dtype()) options = options.dtype(start.isIntegral() && end.isIntegral() && step.isIntegral()
            ? kInt64 : impl::defaultFloat());
        if (options.dtype() == kBool) throw std::invalid_argument("arange does not support Bool");
        if (!impl::floating(options.dtype()))
        {
            start = Scalar(start.toLong()); end = Scalar(end.toLong()); step = Scalar(step.toLong());
        }
        const long double first = start.isIntegral() ? static_cast<long double>(start.toLong()) : start.toDouble();
        const long double last = end.isIntegral() ? static_cast<long double>(end.toLong()) : end.toDouble();
        const long double increment = step.isIntegral() ? static_cast<long double>(step.toLong()) : step.toDouble();
        if (!std::isfinite(first) || !std::isfinite(last) || !std::isfinite(increment) || increment == 0)
            throw std::invalid_argument("arange requires finite bounds and nonzero step");
        if ((increment > 0 && last < first) || (increment < 0 && last > first))
            throw std::invalid_argument("arange step and bounds are inconsistent");
        long double count = std::ceil((last - first) / increment);
        if (start.isIntegral() && end.isIntegral() && step.isIntegral())
        {
            const auto a = start.toLong(), b = end.toLong(), s = step.toLong();
            if (s == 0 || (s > 0 && b < a) || (s < 0 && b > a))
                throw std::invalid_argument("arange step and bounds are inconsistent");
            const auto distance = s > 0 ? static_cast<std::uint64_t>(b) - static_cast<std::uint64_t>(a)
                : static_cast<std::uint64_t>(a) - static_cast<std::uint64_t>(b);
            const auto stride = s > 0 ? static_cast<std::uint64_t>(s) : 0u - static_cast<std::uint64_t>(s);
            const auto exact = distance / stride + (distance % stride != 0);
            if (exact > static_cast<std::uint64_t>(std::numeric_limits<Index>::max()))
                throw std::overflow_error("arange element count exceeds Index");
            auto result = empty({static_cast<Index>(exact)}, options);
            auto x = impl::scalar(start, result.options()), y = impl::scalar(step, result.options());
            auto t = impl::task(x, y, x, result);
            t.parameters.op = static_cast<int>(impl::Op::Arange);
            impl::run(t);
            return result;
        }
        if (count >= static_cast<long double>(std::numeric_limits<Index>::max()))
            throw std::overflow_error("arange element count exceeds Index");
        auto result = empty({static_cast<Index>(count)}, options);
        auto a = impl::scalar(start, result.options()), b = impl::scalar(step, result.options());
        auto t = impl::task(a, b, a, result);
        t.parameters.op = static_cast<int>(impl::Op::Arange);
        impl::run(t);
        return result;
    }
    Tensor index_select(const Tensor& input, Index dim, const Tensor& index)
    {
        if (input.dim() == 0)
        {
            internal::tensor::normalizeDimension(dim, 1);
            if (index.dim() > 1 || index.numel() != 1)
                throw std::invalid_argument("index_select on a scalar requires one scalar/vector index");
            validateIndex(input.view({1}), index, 0);
            return input.clone();
        }
        dim = internal::tensor::normalizeDimension(dim, input.dim());
        if (index.dim() > 1) throw std::invalid_argument("index_select requires scalar/vector index");
#ifdef PLAMATRIX_WITH_CUDA
        Tensor checked_output;
        if (impl::gatherCheckedCuda(input, index, dim, true, checked_output)) return checked_output;
#endif
        validateIndex(input, index, dim);
        auto shape = input.sizes(); shape[dim] = index.numel();
        auto result = internal::tensor::emptyForWrite(shape, input.options());
        auto t = impl::task(input, index, input, result);
        t.parameters.kind = impl::Kind::Gather;
        t.parameters.args[0] = dim; t.parameters.args[1] = 1;
        t.parameters.args[3] = internal::tensor::Access::offset(index);
        t.parameters.args[4] = index.dim() == 0 ? 0 : index.stride(0);
        impl::run(t);
        return result;
    }
    Tensor gather(const Tensor& input, Index dim, const Tensor& index, bool sparse_grad)
    {
        if (input.dim() == 0)
        {
            internal::tensor::normalizeDimension(dim, 1);
            if (index.dim() == 0) return gather(input.view({1}), 0, index.view({1}), sparse_grad).view({});
            return gather(input.view({1}), 0, index, sparse_grad);
        }
        static_cast<void>(sparse_grad); // Forward values do not depend on the gradient representation.
        dim = internal::tensor::normalizeDimension(dim, input.dim());
#ifdef PLAMATRIX_WITH_CUDA
        Tensor checked_output;
        if (impl::gatherCheckedCuda(input, index, dim, false, checked_output)) return checked_output;
#endif
        validateIndex(input, index, dim);
        if (index.numel() == 0) return empty(index.sizes(), input.options());
        if (index.dim() != input.dim()) throw std::invalid_argument("gather requires matching ranks");
        for (Index d = 0; d < input.dim(); ++d)
            if (d != dim && index.size(d) > input.size(d)) throw std::invalid_argument("gather index shape exceeds input");
        auto result = internal::tensor::emptyForWrite(index.sizes(), input.options());
        auto t = impl::task(input, index, input, result);
        t.parameters.kind = impl::Kind::Gather; t.parameters.args[0] = dim;
        impl::run(t);
        return result;
    }
    Tensor Tensor::index_select(Index dim, const Tensor& index) const { return plamatrix::index_select(*this, dim, index); }
    Tensor Tensor::gather(Index dim, const Tensor& index, bool sparse_grad) const
    {
        return plamatrix::gather(*this, dim, index, sparse_grad);
    }
    Tensor& Tensor::scatter_add_(Index dim, const Tensor& index, const Tensor& src)
    {
        if (index.numel() == 0) return *this;
        dim = internal::tensor::normalizeDimension(dim, this->dim());
        impl::sameDevice(*this, src);
#ifdef PLAMATRIX_WITH_CUDA
        if (impl::scatterCheckedCuda(*this, index, src, dim)) return *this;
#endif
        validateIndex(*this, index, dim);
        if (src.dtype() != dtype() || index.dim() != this->dim() || src.dim() != this->dim())
            throw std::invalid_argument("scatter_add_ requires matching ranks and source dtype");
        for (Index d = 0; d < this->dim(); ++d)
            if (index.size(d) > src.size(d) || (d != dim && index.size(d) > size(d)))
                throw std::invalid_argument("scatter_add_ index exceeds source/destination shape");
        if (!internal::tensor::nonOverlapping(sizes(), strides()))
            throw std::invalid_argument("scatter_add_ destination has internal overlap");
        auto result = empty(sizes(), options());
        auto t = impl::task(src, index, *this, result);
        t.parameters.kind = impl::Kind::Scatter;
        t.parameters.args[0] = dim; t.parameters.args[1] = index.size(dim);
        t.metadata.insert(t.metadata.end(), index.sizes().begin(), index.sizes().end());
        impl::run(t); impl::copy(result, *this);
        return *this;
    }
}
