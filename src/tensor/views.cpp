#include <algorithm>
#include <limits>
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::tensor
{
    namespace
    {
        Index checkedOffset(Index base, Index index, Index stride)
        {
            const auto delta = checkedMultiply(index, stride);
            if (delta > std::numeric_limits<Index>::max() - base)
                throw std::overflow_error("Tensor view offset overflows Index");
            return base + delta;
        }
    }

    Tensor Access::view(const Tensor& source, std::vector<Index> shape, std::vector<Index> strides, Index offset)
    {
        const auto& backing = storage(source);
        if (shape.size() != strides.size() || offset < 0)
            throw std::invalid_argument("Invalid Tensor view rank or offset");
        const auto count = checkedProduct(shape);
        Index last = offset;
        for (std::size_t axis = 0; axis < shape.size(); ++axis)
        {
            if (strides[axis] < 0) throw std::invalid_argument("Negative Tensor view stride");
            if (count && shape[axis] > 1)
                last = checkedOffset(last, shape[axis] - 1, strides[axis]);
        }
        if (count && last >= backing.count) throw std::out_of_range("Tensor view exceeds storage");
        Tensor result;
        result._storage = source._storage;
        result._numel = count;
        result._sizes = std::move(shape);
        result._strides = std::move(strides);
        result._offset = count ? offset : 0;
        return result;
    }
}

namespace plamatrix::v1
{
    namespace impl = internal::tensor;

    Tensor Tensor::slice(Index dim, std::optional<Index> start, std::optional<Index> end, Index step) const
    {
        dim = impl::normalizeDimension(dim, this->dim());
        if (step <= 0) throw std::invalid_argument("slice step must be positive");
        const auto length = size(dim);
        const auto normalize = [length](Index index)
        {
            if (index < 0) index += length;
            return std::clamp(index, Index(0), length);
        };
        const auto first = start ? normalize(*start) : 0;
        const auto last = end ? normalize(*end) : length;
        auto shape = sizes(), strides = this->strides();
        shape[dim] = last <= first ? 0 : (last - first - 1) / step + 1;
        strides[dim] = impl::checkedMultiply(strides[dim], step);
        // An empty end slice can lie beyond one-past the backing storage.
        const auto offset = numel() && shape[dim] ? impl::checkedOffset(_offset, first, stride(dim)) : 0;
        return impl::Access::view(*this, std::move(shape), std::move(strides), offset);
    }

    Tensor Tensor::narrow(Index dim, Index start, Index length) const
    {
        dim = impl::normalizeDimension(dim, this->dim());
        if (start < 0) start += size(dim);
        if (length < 0 || start < 0 || start > size(dim) || length > size(dim) - start)
            throw std::out_of_range("narrow range exceeds dimension");
        return slice(dim, start, start + length);
    }

    Tensor Tensor::select(Index dim, Index index) const
    {
        dim = impl::normalizeDimension(dim, this->dim());
        if (index < 0) index += size(dim);
        if (index < 0 || index >= size(dim)) throw std::out_of_range("select index exceeds dimension");
        auto shape = sizes(), strides = this->strides();
        const auto offset = numel() ? impl::checkedOffset(_offset, index, stride(dim)) : 0;
        shape.erase(shape.begin() + dim);
        strides.erase(strides.begin() + dim);
        return impl::Access::view(*this, std::move(shape), std::move(strides), offset);
    }

    Tensor Tensor::unfold(Index dim, Index length, Index step) const
    {
        if (this->dim() == 0)
        {
            impl::normalizeDimension(dim, 1);
            if (length < 0 || length > 1 || step <= 0) throw std::invalid_argument("Invalid scalar unfold");
            return impl::Access::view(*this, {length}, {1}, impl::Access::offset(*this));
        }
        dim = impl::normalizeDimension(dim, this->dim());
        if (length < 0 || length > size(dim) || step <= 0)
            throw std::invalid_argument("unfold requires 0 <= size <= dimension and positive step");
        auto shape = sizes(), strides = this->strides();
        shape[dim] = impl::checkedOffset(1, (size(dim) - length) / step, 1);
        shape.push_back(length);
        strides.push_back(stride(dim));
        strides[dim] = impl::checkedMultiply(stride(dim), step);
        return impl::Access::view(*this, std::move(shape), std::move(strides), impl::Access::offset(*this));
    }
}
