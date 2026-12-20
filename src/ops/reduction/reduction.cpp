#include <algorithm>
#include <numeric>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/tensor/ops/reduction.h"

namespace plamatrix::v1
{
    namespace impl = internal::tensorops;
    namespace
    {
        std::tuple<Tensor, Tensor> reduce(const Tensor& input, std::vector<Index> dims,
                                          bool keepdim, int op, std::optional<ScalarType> dtype)
        {
            const auto rank = std::max<Index>(input.dim(), 1);
            auto source = input.dim() == 0 ? input.view({1}) : input;
            std::vector<bool> selected(rank, false);
            if (dims.empty())
            {
                dims.resize(rank); std::iota(dims.begin(), dims.end(), Index(0));
            }
            Index length = 1;
            for (auto& d : dims)
            {
                d = internal::tensor::normalizeDimension(d, rank);
                if (selected[d]) throw std::invalid_argument("Reduction repeats a dimension");
                selected[d] = true;
                length = internal::tensor::checkedMultiply(length, source.size(d));
            }
            std::vector<Index> order, shape;
            for (Index d = 0; d < rank; ++d)
            {
                if (!selected[d]) { order.push_back(d); shape.push_back(source.size(d)); }
                else if (keepdim) shape.push_back(1);
            }
            for (Index d = 0; d < rank; ++d) if (selected[d]) order.push_back(d);
            if (input.dim() == 0) shape.clear();
            auto type = dtype.value_or(op == 0 && !impl::floating(input.dtype()) ? kInt64 : input.dtype());
            const auto a = source.to(type).permute(order).contiguous();
            if (op != 0 && length == 0) throw std::invalid_argument("Empty extrema reduction has no identity");
            auto result = empty(shape, input.options().dtype(type));
            auto indices = op == 0 ? Tensor{} : empty(shape, input.options().dtype(kInt64));
            auto t = impl::task(a, a, a, result);
            t.parameters.kind = impl::Kind::Reduce; t.parameters.op = op; t.parameters.args[0] = length;
            t.aux = indices;
            impl::run(t);
            return {std::move(result), std::move(indices)};
        }
    }
    Tensor sum(const Tensor& input, std::optional<ScalarType> dtype) { return std::get<0>(reduce(input, {}, false, 0, dtype)); }
    Tensor sum(const Tensor& input, const std::vector<Index>& dims, bool keepdim, std::optional<ScalarType> dtype)
    {
        return std::get<0>(reduce(input, dims, keepdim, 0, dtype));
    }
    Tensor sum(const Tensor& input, Index dim, bool keepdim, std::optional<ScalarType> dtype)
    {
        return sum(input, std::vector<Index>{dim}, keepdim, dtype);
    }
    std::tuple<Tensor, Tensor> max(const Tensor& input, Index dim, bool keepdim)
    {
        return reduce(input, {dim}, keepdim, 1, std::nullopt);
    }
    std::tuple<Tensor, Tensor> min(const Tensor& input, Index dim, bool keepdim)
    {
        return reduce(input, {dim}, keepdim, 2, std::nullopt);
    }
    Tensor max(const Tensor& input) { return std::get<0>(reduce(input, {}, false, 1, std::nullopt)); }
    Tensor min(const Tensor& input) { return std::get<0>(reduce(input, {}, false, 2, std::nullopt)); }
    Tensor Tensor::sum(std::optional<ScalarType> dtype) const { return plamatrix::sum(*this, dtype); }
    Tensor Tensor::sum(const std::vector<Index>& dims, bool keepdim, std::optional<ScalarType> dtype) const
    {
        return plamatrix::sum(*this, dims, keepdim, dtype);
    }
    Tensor Tensor::sum(Index dim, bool keepdim, std::optional<ScalarType> dtype) const
    {
        return plamatrix::sum(*this, dim, keepdim, dtype);
    }
    std::tuple<Tensor, Tensor> Tensor::max(Index dim, bool keepdim) const { return plamatrix::max(*this, dim, keepdim); }
    std::tuple<Tensor, Tensor> Tensor::min(Index dim, bool keepdim) const { return plamatrix::min(*this, dim, keepdim); }
    Tensor Tensor::max() const { return plamatrix::max(*this); }
    Tensor Tensor::min() const { return plamatrix::min(*this); }
}
