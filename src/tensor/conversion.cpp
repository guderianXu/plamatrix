#include <cstring>
#include <vector>

#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/internal/tensor/scalar.h"
#include "plamatrix/internal/ops/tensor_ops.h"
#include "../ops/casting/casting.h"

namespace plamatrix::v1
{
    namespace impl = internal::tensor;

    namespace
    {
        std::vector<Index> broadcastStrides(const Tensor& source, const Tensor& target)
        {
            if (source.dim() > target.dim())
                throw std::invalid_argument("Tensor copy_ source cannot broadcast to destination shape");
            const auto leading = static_cast<std::size_t>(target.dim() - source.dim());
            std::vector<Index> strides(target.sizes().size(), 0);
            const auto logical_strides = impl::contiguousStrides(source.sizes());
            for (std::size_t axis = 0; axis < source.sizes().size(); ++axis)
            {
                const auto size = source.sizes()[axis];
                if (size != 1 && size != target.sizes()[leading + axis])
                    throw std::invalid_argument("Tensor copy_ source cannot broadcast to destination shape");
                if (size != 1) strides[leading + axis] = logical_strides[axis];
            }
            return strides;
        }

        template <typename Source, typename Target>
        void broadcastConvert(const std::vector<std::uint8_t>& source, const Tensor& target,
                              const std::vector<Index>& strides, std::vector<Target>& output)
        {
            for (Index index = 0; index < target.numel(); ++index)
            {
                Index remainder = index;
                Index source_index = 0;
                for (std::size_t axis = target.sizes().size(); axis-- > 0;)
                {
                    source_index += (remainder % target.sizes()[axis]) * strides[axis];
                    remainder /= target.sizes()[axis];
                }
                Source value;
                std::memcpy(&value, source.data() + source_index * sizeof(Source), sizeof(Source));
                output[static_cast<std::size_t>(index)] = target.dtype() == kBool
                    ? static_cast<Target>(value != 0) : impl::scalarCast<Target>(value);
            }
        }

        template <typename Target>
        void copyConverted(Tensor& target, const Tensor& source, const std::vector<std::uint8_t>& host,
                           const std::vector<Index>& strides)
        {
            std::vector<Target> output(static_cast<std::size_t>(target.numel()));
            if (source.dtype() == kFloat32)
                broadcastConvert<float>(host, target, strides, output);
            else if (source.dtype() == kFloat64)
                broadcastConvert<double>(host, target, strides, output);
            else if (source.dtype() == kInt64)
                broadcastConvert<Index>(host, target, strides, output);
            else if (source.dtype() == kInt32)
                broadcastConvert<std::int32_t>(host, target, strides, output);
            else if (source.dtype() == kUInt16)
                broadcastConvert<std::uint16_t>(host, target, strides, output);
            else
                broadcastConvert<std::uint8_t>(host, target, strides, output);
            impl::writeHostData(target, output.data());
        }
    }

    Tensor Tensor::to(Device target, bool non_blocking, bool copy) const
    {
        return to(TensorOptions().device(target), non_blocking, copy);
    }

    Tensor Tensor::to(ScalarType target, bool non_blocking, bool copy) const
    {
        return to(TensorOptions().dtype(target), non_blocking, copy);
    }

    Tensor Tensor::to(Device target, ScalarType dtype, bool non_blocking, bool copy) const
    {
        return to(TensorOptions().device(target).dtype(dtype), non_blocking, copy);
    }

    Tensor Tensor::to(const Tensor& other, bool non_blocking, bool copy) const
    {
        return to(other.options(), non_blocking, copy);
    }

    Tensor Tensor::to(TensorOptions target, bool non_blocking, bool copy) const
    {
        target = options().merge_in(target);
        const auto context = impl::contextFor(target.device(), target.dtype());
        if (!copy && impl::publicDevice(*context->execution) == device() && target.dtype() == dtype()) return *this;
        auto result = empty(_sizes, target);
        if (impl::nonOverlapping(_sizes, _strides, true)) result._strides = _strides;
        if (result.is_cuda() && result.device() == device() && result.dtype() != dtype())
        {
            // No alias of result has escaped. On failure its partial values are discarded;
            // copy_ into existing storage must keep its separate validate-before-write path.
            internal::casting::copy(*this, result, internal::casting::TargetState::Fresh);
            return result;
        }
        result.copy_(*this, non_blocking);
        return result;
    }

    Tensor& Tensor::copy_(const Tensor& source, bool non_blocking)
    {
        if (!defined() || !source.defined())
            throw std::invalid_argument("Tensor copy_ requires defined tensors");
        const auto strides = broadcastStrides(source, *this);
        if (!impl::nonOverlapping(_sizes, _strides)) throw std::invalid_argument("Overlapping Tensor copy_ destination");
        // A non_blocking request may complete synchronously; all current transfers do so.
        static_cast<void>(non_blocking);
        if (_numel == 0) return *this;
        if (dtype() == source.dtype() && device() == source.device())
        {
            if (_storage != source._storage && !_storage->borrowed && !source._storage->borrowed)
            {
                internal::tensorops::copy(source, *this);
                return *this;
            }
            const auto snapshot = internal::tensorops::materialize(source);
            internal::tensorops::copy(snapshot, *this);
            return *this;
        }
        if (device() == source.device() && device().type() != kCPU)
        {
            // Different dtypes have distinct owned GPU storage, so they cannot alias.
            internal::casting::copy(source, *this);
            return *this;
        }
        // Snapshot before writing, including aliases and overlapping borrowed CPU buffers.
        const auto host = impl::logicalHostData(source);
        if (_sizes == source.sizes() && dtype() == source.dtype())
            impl::writeHostData(*this, host.data());
        else if (dtype() == kFloat32)
            copyConverted<float>(*this, source, host, strides);
        else if (dtype() == kFloat64)
            copyConverted<double>(*this, source, host, strides);
        else if (dtype() == kInt64)
            copyConverted<Index>(*this, source, host, strides);
        else if (dtype() == kInt32)
            copyConverted<std::int32_t>(*this, source, host, strides);
        else if (dtype() == kUInt16)
            copyConverted<std::uint16_t>(*this, source, host, strides);
        else
            copyConverted<std::uint8_t>(*this, source, host, strides);
        return *this;
    }
}
