#include <algorithm>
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

    std::tuple<Tensor, Tensor> topk(const Tensor& input, Index k, Index dim, bool largest, bool sorted)
    {
        internal::tensor::Access::storage(input);
        if (input.dtype() == kUInt8 || input.dtype() == kUInt16 || input.dtype() == kInt32)
        {
            auto [values, indices] = topk(input.to(kInt64), k, dim, largest, sorted);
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
        // Returning ordered results also satisfies sorted=false's unspecified ordering.
        static_cast<void>(sorted);
        if (values.numel() == 0) return {std::move(values), std::move(indices)};
        const auto contiguous = input.contiguous();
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

    std::tuple<Tensor, Tensor> Tensor::topk(Index k, Index dim, bool largest, bool sorted) const
    {
        return plamatrix::topk(*this, k, dim, largest, sorted);
    }
}
