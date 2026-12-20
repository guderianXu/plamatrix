#include <algorithm>
#include <limits>
#include "plamatrix/internal/tensor/storage.h"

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
        return impl::Access::view(*this, std::move(shape), std::move(strides),
            impl::Access::offset(*this) + first * stride(dim));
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
        const auto offset = impl::Access::offset(*this) + index * stride(dim);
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
        shape[dim] = (size(dim) - length) / step + 1;
        shape.push_back(length);
        strides.push_back(stride(dim));
        strides[dim] = impl::checkedMultiply(stride(dim), step);
        return impl::Access::view(*this, std::move(shape), std::move(strides), impl::Access::offset(*this));
    }
}
