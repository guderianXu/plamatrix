#include <algorithm>
#include "plamatrix/internal/ops/candidates.h"
#include "plamatrix/tensor/ops/masking.h"
#include "plamatrix/tensor/ops/indexing.h"
#include "cuda_predicate.h"

namespace plamatrix::v1
{
    namespace impl = internal::candidates;
    namespace
    {
        bool inlineCompare(const Tensor& input, Scalar value, impl::Predicate operation, Tensor& output)
        {
#ifdef PLAMATRIX_WITH_CUDA
            return impl::scalarPredicateCuda(input, value, operation, output);
#else
            return false;
#endif
        }
        std::vector<Index> broadcastShape(const Tensor& a, const Tensor& b)
        {
            if (a.device() != b.device()) throw std::invalid_argument("Tensor operands must have the same device");
            std::vector<Index> shape(static_cast<std::size_t>(std::max(a.dim(), b.dim())), 1);
            for (std::size_t i = 0; i < shape.size(); ++i)
            {
                const Index ai = a.dim() - 1 - static_cast<Index>(i), bi = b.dim() - 1 - static_cast<Index>(i);
                const auto av = ai >= 0 ? a.size(ai) : 1, bv = bi >= 0 ? b.size(bi) : 1;
                if (av != bv && av != 1 && bv != 1) throw std::invalid_argument("Tensor broadcast shape mismatch");
                shape[shape.size() - 1 - i] = av == 1 ? bv : av;
            }
            return shape;
        }
        Tensor expanded(const Tensor& x, const std::vector<Index>& shape, bool allow_scalar)
        {
            if (x.sizes() == shape || (allow_scalar && x.numel() == 1)) return x.contiguous();
            auto result = empty(shape, x.options());
            result.copy_(x);
            return result;
        }
        Tensor compare(const Tensor& left, const Tensor& right, impl::Predicate operation)
        {
            const auto shape = broadcastShape(left, right);
            ScalarType type = kBool;
            for (const auto candidate : {kUInt8, kUInt16, kInt32, kInt64, kFloat32, kFloat64})
                if (left.dtype() == candidate || right.dtype() == candidate) type = candidate;
            if (type == kUInt8 || type == kUInt16 || type == kInt32) type = kInt64;
            const auto a = expanded(left.to(type), shape, true);
            const auto b = expanded(right.to(type), shape, true);
            auto result = internal::tensor::emptyForWrite(shape, left.options().dtype(kBool));
            impl::predicate(a, b, result, operation);
            return result;
        }
        Tensor scalarCompare(const Tensor& input, double value, impl::Predicate operation)
        {
            Tensor result;
            if (inlineCompare(input, value, operation, result)) return result;
            // Wrapped floating scalars keep floating tensors' dtype; integral tensors use default float.
            auto options = input.options();
            if (input.dtype() != kFloat32 && input.dtype() != kFloat64)
            {
#ifdef PLAMATRIX_USE_FLOAT
                options = options.dtype(kFloat32);
#else
                options = options.dtype(kFloat64);
#endif
            }
            return compare(input, full({}, value, options), operation);
        }
        Tensor flags(const Tensor& input)
        {
            if (input.dtype() == kBool) return input.contiguous();
            return input.ne(Index(0));
        }
        std::pair<Tensor, Tensor> selected(const Tensor& mask, Index* host_count = nullptr)
        {
            auto indices = empty({mask.numel()}, mask.options().dtype(kInt64));
#ifdef PLAMATRIX_WITH_CUDA
            if (host_count && impl::compactCountCuda(mask, indices, *host_count))
                return {std::move(indices), {}};
#endif
            auto count = empty({}, mask.options().dtype(kInt64));
            impl::compact(mask, indices, count);
            if (host_count) *host_count = count.item<Index>();
            return {std::move(indices), std::move(count)};
        }
    }

#define PLAMATRIX_COMPARE_API(Name, Code) \
    Tensor Name(const Tensor& a, const Tensor& b) { return compare(a, b, impl::Predicate::Code); } \
    Tensor Tensor::Name(const Tensor& b) const { return plamatrix::Name(*this, b); } \
    Tensor Tensor::Name(double b) const { return scalarCompare(*this, b, impl::Predicate::Code); } \
    Tensor Tensor::Name(Index b) const \
    { \
        Tensor result; \
        if (inlineCompare(*this, b, impl::Predicate::Code, result)) return result; \
        const auto opts = dtype() == kBool ? options().dtype(kInt64) : options(); \
        return compare(*this, full({}, b, opts), impl::Predicate::Code); \
    }
    PLAMATRIX_COMPARE_API(eq, Eq)
    PLAMATRIX_COMPARE_API(ne, Ne)
    PLAMATRIX_COMPARE_API(gt, Gt)
    PLAMATRIX_COMPARE_API(ge, Ge)
    PLAMATRIX_COMPARE_API(lt, Lt)
    PLAMATRIX_COMPARE_API(le, Le)
#undef PLAMATRIX_COMPARE_API

    Tensor logical_and(const Tensor& input, const Tensor& other)
    {
        return compare(flags(input), flags(other), impl::Predicate::And);
    }
    Tensor logical_or(const Tensor& input, const Tensor& other)
    {
        return compare(flags(input), flags(other), impl::Predicate::Or);
    }
    Tensor logical_not(const Tensor& input)
    {
        auto mask = flags(input);
        auto result = internal::tensor::emptyForWrite(mask.sizes(), mask.options());
        impl::predicate(mask, mask, result, impl::Predicate::Not);
        return result;
    }
    Tensor Tensor::logical_and(const Tensor& b) const { return plamatrix::logical_and(*this, b); }
    Tensor Tensor::logical_or(const Tensor& b) const { return plamatrix::logical_or(*this, b); }
    Tensor Tensor::logical_not() const { return plamatrix::logical_not(*this); }

    Tensor nonzero(const Tensor& input)
    {
        auto mask = flags(input);
        Index count = 0;
        auto selection = selected(mask, &count);
        auto& indices = selection.first;
        auto result = empty({count, input.dim()}, input.options().dtype(kInt64));
        impl::coordinates(indices, result, input.sizes(), -1);
        return result;
    }
    Tensor nonzero_static(const Tensor& input, Index size, Index fill_value)
    {
        if (size < 0) throw std::invalid_argument("nonzero_static size must be nonnegative");
        auto result = empty({size, input.dim()}, input.options().dtype(kInt64));
        if (result.numel() == 0) return result;
        auto mask = flags(input);
        auto [indices, count] = selected(mask);
        impl::coordinates(indices, result, input.sizes(), fill_value);
        return result;
    }
    Tensor masked_select(const Tensor& input, const Tensor& mask)
    {
        if (mask.dtype() != kBool) throw std::invalid_argument("masked_select mask must have Bool dtype");
        const auto shape = broadcastShape(input, mask);
        const auto x = expanded(input, shape, false);
        const auto m = expanded(mask, shape, false);
        Index count = 0;
        auto selection = selected(m, &count);
        auto& indices = selection.first;
        auto result = empty({count}, input.options());
        if (input.dtype() == kUInt8 || input.dtype() == kUInt16 || input.dtype() == kInt32)
            return plamatrix::index_select(x.reshape({x.numel()}), 0, indices.narrow(0, 0, result.numel()));
        impl::gather(x, indices, result);
        return result;
    }
    Tensor Tensor::nonzero() const { return plamatrix::nonzero(*this); }
    Tensor Tensor::masked_select(const Tensor& mask) const { return plamatrix::masked_select(*this, mask); }
}
