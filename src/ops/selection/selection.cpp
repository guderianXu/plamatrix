#include <algorithm>
#include "plamatrix/tensor/ops/ordering.h"
#include <limits>

#include "plamatrix/internal/ops/selection.h"

namespace plamatrix::v1
{
    namespace impl = internal::selection;
    namespace
    {
        impl::TopkParameters portableParameters(const Tensor& input, const Tensor& values,
                                                impl::TopkShape shape, bool largest)
        {
            // GLSL uses uint word offsets; leave headroom for group/grid-stride increments.
            constexpr Index limit = (static_cast<Index>(UINT32_MAX) - 65535) / 2;
            for (const auto count : {input.numel(), values.numel(), shape.lanes, shape.axis, shape.inner, shape.k})
            {
                if (count > limit) throw std::overflow_error("topk portable indices exceed uint32 kernel range");
            }
            return {static_cast<std::uint32_t>(shape.lanes), static_cast<std::uint32_t>(shape.axis),
                    static_cast<std::uint32_t>(shape.inner), static_cast<std::uint32_t>(shape.k),
                    largest ? 1u : 0u, input.dtype() == kInt64 ? 1u : 0u};
        }
    }

    static std::tuple<Tensor, Tensor> selectRanks(const Tensor& input, Index k, Index dim,
                                                   bool largest, bool sorted, Index first)
    {
        internal::tensor::Access::storage(input);
        if (input.dtype() == kUInt8 || input.dtype() == kUInt16 || input.dtype() == kInt32)
        {
            auto [values, indices] = selectRanks(input.to(kInt64), k, dim, largest, sorted, first);
            return {values.to(input.dtype()), std::move(indices)};
        }
        if (input.dtype() == kBool) throw std::invalid_argument("topk does not support Bool input");
        const auto rank = std::max<Index>(input.dim(), 1);
        const auto axis = internal::tensor::normalizeDimension(dim, rank);
        const auto length = input.dim() == 0 ? 1 : input.size(axis);
        if (k < 0 || k > length) throw std::invalid_argument("topk k must be between zero and the axis length");
        auto output_shape = input.sizes();
        if (!output_shape.empty()) output_shape[static_cast<std::size_t>(axis)] = k;
        impl::TopkShape shape{1, length, 1, input.dim() == 0 ? 1 : k};
        for (Index i = axis + 1; i < input.dim(); ++i)
            shape.inner = internal::tensor::checkedMultiply(shape.inner, input.size(i));
        Index outer = 1;
        for (Index i = 0; i < axis; ++i)
            outer = internal::tensor::checkedMultiply(outer, input.size(i));
        shape.lanes = internal::tensor::checkedMultiply(outer, shape.inner);
        auto values = empty(output_shape, input.options());
        auto indices = empty(output_shape, input.options().dtype(kInt64));
        shape.first = first;
        shape.sorted = sorted;
        if (values.numel() == 0) return {std::move(values), std::move(indices)};
        auto contiguous = input.contiguous();
        shape.offset = internal::tensor::Access::offset(contiguous);
        // Portable kernels bind entire buffers without a logical offset in their ABI.
        if (shape.offset && !input.is_cpu() && !input.is_cuda())
        {
            contiguous = contiguous.clone();
            shape.offset = 0;
        }
        const auto& source = internal::tensor::Access::storage(contiguous);
        auto& v = internal::tensor::Access::storage(values);
        auto& i = internal::tensor::Access::storage(indices);
        std::lock_guard<std::recursive_mutex> lock(source.context->mutex);
        switch (input.device().type())
        {
        case kCPU: impl::topkCpu(source, v, i, shape, largest); break;
#ifdef PLAMATRIX_WITH_CUDA
        case kCUDA: impl::topkCuda(source, v, i, shape, largest); break;
#endif
#ifdef PLAMATRIX_WITH_OPENCL
        case kOpenCL: impl::topkOpenCl(source, v, i, portableParameters(contiguous, values, shape, largest)); break;
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        case kVulkan: impl::topkVulkan(source, v, i, portableParameters(contiguous, values, shape, largest)); break;
#endif
        default: throw std::runtime_error("topk backend unavailable in this build");
        }
        return {std::move(values), std::move(indices)};
    }

    std::tuple<Tensor, Tensor> topk(const Tensor& input, Index k, Index dim, bool largest, bool sorted)
    {
        return selectRanks(input, k, dim, largest, sorted, 0);
    }

    static Index axisLength(const Tensor& input, Index dim)
    {
        internal::tensor::Access::storage(input);
        internal::tensor::normalizeDimension(dim, std::max<Index>(input.dim(), 1));
        return input.dim() ? input.size(dim) : 1;
    }

    std::tuple<Tensor, Tensor> sort(const Tensor& input, Index dim, bool descending)
    {
        const auto length = axisLength(input, dim);
        if (input.dtype() == kBool)
        {
            auto [values, ids] = topk(input.to(kInt64), length, dim, descending);
            return {values.to(kBool), std::move(ids)};
        }
        return topk(input, length, dim, descending);
    }

    std::tuple<Tensor, Tensor> stable_sort(const Tensor& input, Index dim, bool descending)
    {
        return plamatrix::sort(input, dim, descending);
    }

    Tensor argsort(const Tensor& input, Index dim, bool descending)
    {
        return std::get<1>(plamatrix::sort(input, dim, descending));
    }

    std::tuple<Tensor, Tensor> kthvalue(const Tensor& input, Index k, Index dim, bool keepdim)
    {
        const auto length = axisLength(input, dim);
        if (k < 1 || k > length) throw std::invalid_argument("kthvalue rank outside [1, axis length]");
        const auto source = input.dtype() == kBool ? input.to(kInt64) : input;
        const bool direct = input.is_cpu() || input.is_cuda();
        auto [values, ids] = selectRanks(source, direct ? 1 : k, dim, false, true, direct ? k - 1 : 0);
        if (!direct && k > 1)
        {
            values = values.narrow(dim, k - 1, 1).clone();
            ids = ids.narrow(dim, k - 1, 1).clone();
        }
        if (!keepdim && input.dim())
        {
            values = values.select(dim, 0);
            ids = ids.select(dim, 0);
        }
        return {values.to(input.dtype()), std::move(ids)};
    }

    std::tuple<Tensor, Tensor> median(const Tensor& input, Index dim, bool keepdim)
    {
        const Index n = axisLength(input, dim);
        return kthvalue(input, n / 2 + n % 2, dim, keepdim);
    }

    Tensor median(const Tensor& input)
    {
        return std::get<0>(median(input.reshape({input.numel()}), 0));
    }

    std::tuple<Tensor, Tensor> Tensor::topk(Index k, Index dim, bool largest, bool sorted) const
    {
        return plamatrix::topk(*this, k, dim, largest, sorted);
    }
}
