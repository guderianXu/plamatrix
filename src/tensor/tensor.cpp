#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/internal/tensor/scalar.h"
#include "plamatrix/internal/ops/tensor_ops.h"
#include "../ops/elementwise/fill.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>

namespace plamatrix::v1
{
    namespace impl = internal::tensor;

    Index Tensor::size(Index dimension) const { return _sizes[impl::normalizeDimension(dimension, dim())]; }
    Index Tensor::stride(Index dimension) const { return _strides[impl::normalizeDimension(dimension, dim())]; }
    ScalarType Tensor::dtype() const { return impl::Access::storage(*this).dtype; }
    Device Tensor::device() const
    {
        return impl::publicDevice(*impl::Access::storage(*this).context->execution);
    }
    TensorOptions Tensor::options() const { return TensorOptions().dtype(dtype()).device(device()); }

    bool Tensor::is_contiguous() const noexcept
    {
        if (!defined()) return false;
        if (_numel == 0) return true;
        Index expected = 1;
        for (std::size_t axis = _sizes.size(); axis-- > 0;)
        {
            if (_sizes[axis] > 1 && _strides[axis] != expected) return false;
            expected *= _sizes[axis];
        }
        return true;
    }

    namespace
    {
        std::vector<Index> inferShape(std::vector<Index> shape, Index count)
        {
            Index inferred_axis = -1;
            Index known_count = 1;
            for (std::size_t axis = 0; axis < shape.size(); ++axis)
            {
                if (shape[axis] == -1)
                {
                    if (inferred_axis != -1) throw std::invalid_argument("Only one inferred Tensor dimension is allowed");
                    inferred_axis = static_cast<Index>(axis);
                }
                else known_count = impl::checkedMultiply(known_count, shape[axis]);
            }
            if (inferred_axis != -1)
            {
                if (known_count == 0 || count % known_count != 0)
                    throw std::invalid_argument("Cannot infer Tensor shape");
                shape[static_cast<std::size_t>(inferred_axis)] = count / known_count;
            }
            if (impl::checkedProduct(shape) != count) throw std::invalid_argument("Tensor reshape changes element count");
            return shape;
        }
    }

    Tensor Tensor::view(std::vector<Index> shape) const
    {
        impl::Access::storage(*this);
        shape = inferShape(std::move(shape), _numel);
        if (shape == _sizes) return *this;
        auto strides = impl::viewStrides(_sizes, _strides, shape);
        if (!strides) throw std::invalid_argument("Tensor view requires compatible sizes and strides; use reshape");
        Tensor result = *this;
        result._strides = std::move(*strides);
        result._sizes = std::move(shape);
        return result;
    }

    Tensor Tensor::reshape(std::vector<Index> shape) const
    {
        impl::Access::storage(*this);
        shape = inferShape(std::move(shape), _numel);
        if (impl::viewStrides(_sizes, _strides, shape)) return view(std::move(shape));
        return contiguous().view(std::move(shape));
    }

    Tensor Tensor::permute(const std::vector<Index>& dimensions) const
    {
        impl::Access::storage(*this);
        if (dimensions.size() != _sizes.size()) throw std::invalid_argument("Tensor permute rank mismatch");
        std::vector<bool> used(dimensions.size(), false);
        Tensor result = *this;
        for (std::size_t axis = 0; axis < dimensions.size(); ++axis)
        {
            const auto source = impl::normalizeDimension(dimensions[axis], dim());
            if (used[source]) throw std::invalid_argument("Tensor permute repeats a dimension");
            used[source] = true;
            result._sizes[axis] = _sizes[source];
            result._strides[axis] = _strides[source];
        }
        return result;
    }

    Tensor Tensor::transpose(Index first, Index second) const
    {
        std::vector<Index> dimensions(static_cast<std::size_t>(dim()));
        std::iota(dimensions.begin(), dimensions.end(), Index(0));
        std::swap(dimensions[impl::normalizeDimension(first, dim())], dimensions[impl::normalizeDimension(second, dim())]);
        return permute(dimensions);
    }

    Tensor Tensor::contiguous() const
    {
        if (is_contiguous()) return *this;
        return internal::tensorops::materialize(*this);
    }

    Tensor Tensor::clone() const
    {
        auto result = empty(_sizes, options());
        if (impl::nonOverlapping(_sizes, _strides, true)) result._strides = _strides;
        auto& source = impl::Access::storage(*this);
        auto& target = impl::Access::storage(result);
        auto lock = source.context->acquire();
        if (is_contiguous() && _offset == 0 && _numel == source.count && !source.borrowed)
            target.copyFrom(source);
        else
            internal::tensorops::copy(*this, result);
        return result;
    }

    Tensor& Tensor::fill_(double value)
    {
        if (internal::tensorops::fillNative(*this, Scalar(value))) return *this;
        if (dtype() == kUInt16)
        {
            std::vector<std::uint16_t> host(static_cast<std::size_t>(_numel), impl::scalarCast<std::uint16_t>(value));
            impl::writeHostData(*this, host.data());
            return *this;
        }
        if (dtype() == kUInt8)
        {
            std::vector<std::uint8_t> host(static_cast<std::size_t>(_numel),
                static_cast<std::uint8_t>(impl::scalarCast<Index>(value)));
            impl::writeHostData(*this, host.data());
        }
        else if (dtype() == kInt32)
        {
            std::vector<std::int32_t> host(static_cast<std::size_t>(_numel), impl::scalarCast<std::int32_t>(value));
            impl::writeHostData(*this, host.data());
        }
        else if (dtype() == kBool)
        {
            std::vector<std::uint8_t> host(static_cast<std::size_t>(_numel), value != 0);
            impl::writeHostData(*this, host.data());
        }
        else if (dtype() == kFloat32)
        {
            std::vector<float> host(static_cast<std::size_t>(_numel), static_cast<float>(value));
            impl::writeHostData(*this, host.data());
        }
        else if (dtype() == kFloat64)
        {
            std::vector<double> host(static_cast<std::size_t>(_numel), value);
            impl::writeHostData(*this, host.data());
        }
        else
        {
            std::vector<Index> host(static_cast<std::size_t>(_numel), impl::scalarCast<Index>(value));
            impl::writeHostData(*this, host.data());
        }
        return *this;
    }

    Tensor& Tensor::fill_(Index value)
    {
        if (internal::tensorops::fillNative(*this, Scalar(value))) return *this;
        if (dtype() == kUInt16)
        {
            std::vector<std::uint16_t> host(static_cast<std::size_t>(_numel), static_cast<std::uint16_t>(value));
            impl::writeHostData(*this, host.data());
            return *this;
        }
        if (dtype() == kUInt8)
        {
            std::vector<std::uint8_t> host(static_cast<std::size_t>(_numel), static_cast<std::uint8_t>(value));
            impl::writeHostData(*this, host.data());
            return *this;
        }
        if (dtype() == kInt32)
        {
            std::vector<std::int32_t> host(static_cast<std::size_t>(_numel), static_cast<std::int32_t>(value));
            impl::writeHostData(*this, host.data());
            return *this;
        }
        if (dtype() == kBool) return fill_(value != 0 ? 1.0 : 0.0);
        if (dtype() == kInt64)
        {
            std::vector<Index> host(static_cast<std::size_t>(_numel), value);
            impl::writeHostData(*this, host.data());
        }
        else if (dtype() == kFloat32)
        {
            std::vector<float> host(static_cast<std::size_t>(_numel), static_cast<float>(value));
            impl::writeHostData(*this, host.data());
        }
        else
        {
            std::vector<double> host(static_cast<std::size_t>(_numel), static_cast<double>(value));
            impl::writeHostData(*this, host.data());
        }
        return *this;
    }

    void Tensor::synchronize() const
    {
        auto& storage = impl::Access::storage(*this);
        auto lock = storage.context->acquire();
#ifdef PLAMATRIX_WITH_CUDA
        ::plamatrix::internal::cuda::DeviceGuard device_guard(device().is_cuda() ? device().index() : -1);
#endif
        storage.context->execution->synchronize();
    }

    void* Tensor::dataPointer() const
    {
        auto& storage = impl::Access::storage(*this);
        if (_numel == 0) return nullptr;
        auto* pointer = static_cast<std::uint8_t*>(storage.pointer());
        return pointer ? pointer + _offset * impl::scalarBytes(dtype()) : nullptr;
    }
}
