#include <algorithm>

#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/tensor/ops/reduction.h"

namespace plamatrix::v1
{
    Tensor ordered_sum(const Tensor& input, Index dim, const Tensor& initial, bool keepdim)
    {
        namespace impl = internal::tensorops;
        if (input.dtype() != kFloat32 && input.dtype() != kFloat64)
        {
            throw std::invalid_argument("ordered_sum requires Float32 or Float64 input");
        }
        impl::sameDevice(input, initial);
        if (initial.dtype() != input.dtype())
        {
            throw std::invalid_argument("ordered_sum initial must have the input dtype");
        }
        const auto rank = std::max<Index>(input.dim(), 1);
        const auto axis = internal::tensor::normalizeDimension(dim, rank);
        const auto source = input.dim() == 0 ? input.view({1}) : input;
        std::vector<Index> order, shape;
        for (Index d = 0; d < rank; ++d)
        {
            if (d != axis)
            {
                order.push_back(d);
                shape.push_back(source.size(d));
            }
            else if (keepdim) shape.push_back(1);
        }
        order.push_back(axis);
        if (input.dim() == 0) shape.clear();
        if (initial.numel() != 1 && initial.sizes() != shape)
        {
            throw std::invalid_argument("ordered_sum initial must be scalar or have the output shape");
        }
        // Packing preserves each row's increasing logical axis order, including strided/offset views.
        const auto packed = source.permute(order).contiguous();
        const auto start = initial.contiguous();
        auto result = empty(shape, input.options());
        auto task = impl::task(packed, start, start, result);
        task.parameters.kind = impl::Kind::Reduce;
        task.parameters.op = 3;
        task.parameters.args[0] = source.size(axis);
        task.parameters.args[1] = start.numel() == 1 ? 0 : 1;
        impl::run(task);
        return result;
    }

    Tensor ordered_sum(const Tensor& input, Index dim, bool keepdim, double initial)
    {
        if (input.dtype() != kFloat32 && input.dtype() != kFloat64)
        {
            throw std::invalid_argument("ordered_sum requires Float32 or Float64 input");
        }
        internal::tensor::normalizeDimension(dim, std::max<Index>(input.dim(), 1));
        return ordered_sum(input, dim, full({}, initial, input.options()), keepdim);
    }
}
