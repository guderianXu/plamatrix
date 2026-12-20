#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "fill.h"
#include "plamatrix/internal/tensor/scalar.h"

namespace plamatrix::internal::tensorops
{
    static_assert(static_cast<int>(Op::Fill) == 23, "Portable fill operation ABI mismatch");
    namespace
    {
        Tensor uniqueFillView(const Tensor& target)
        {
            std::vector<std::pair<Index, Index>> axes;
            for (Index d = 0; d < target.dim(); ++d)
                if (target.size(d) > 1 && target.stride(d) != 0)
                    axes.emplace_back(target.stride(d), target.size(d));
            std::sort(axes.begin(), axes.end());
            std::vector<std::pair<Index, Index>> merged;
            for (const auto& axis : axes)
            {
                if (!merged.empty() && merged.back().first == axis.first)
                    merged.back().second += axis.second - 1;
                else merged.push_back(axis);
            }
            Index span = 1;
            bool dense = true;
            std::vector<Index> sizes, strides;
            for (const auto& axis : merged)
            {
                dense = dense && axis.first <= span;
                const auto growth = tensor::checkedMultiply(axis.second - 1, axis.first);
                if (span > std::numeric_limits<Index>::max() - growth)
                    throw std::overflow_error("Tensor fill span overflows Index");
                span += growth;
                strides.push_back(axis.first);
                sizes.push_back(axis.second);
            }
            // Equal-stride axes and zero-stride broadcasts repeat addresses. Overlapping dense
            // intervals form one physical span when every new shift is within the covered span.
            return dense ? tensor::Access::view(target, {span}, {1}, tensor::Access::offset(target)) :
                tensor::Access::view(target, std::move(sizes), std::move(strides), tensor::Access::offset(target));
        }

        template <typename T>
        std::uint64_t payload(Scalar value)
        {
            const auto converted = value.isIntegral() ? tensor::scalarCast<T>(value.toLong()) :
                tensor::scalarCast<T>(value.toDouble());
            std::uint64_t bits = 0;
            std::memcpy(&bits, &converted, sizeof(T));
            return bits;
        }

        template <typename T>
        void fillCpu(Tensor& target, std::uint64_t bits, bool dense, bool serial)
        {
            T value;
            std::memcpy(&value, &bits, sizeof(T));
            auto* pointer = target.data_ptr<T>();
            const auto count = target.numel();
            if (dense)
            {
                constexpr Index CHUNK = 16384;
                const auto chunks = (count - 1) / CHUNK + 1;
#pragma omp parallel for if(count > 65536)
                for (Index chunk = 0; chunk < chunks; ++chunk)
                {
                    const auto begin = chunk * CHUNK;
                    std::fill_n(pointer + begin, std::min(CHUNK, count - begin), value);
                }
                return;
            }
#pragma omp parallel for if(!serial && count > 16384)
            for (Index i = 0; i < count; ++i)
            {
                Index physical = 0, logical = i;
                for (Index d = target.dim(); d-- > 0;)
                {
                    physical += logical % target.size(d) * target.stride(d);
                    logical /= target.size(d);
                }
                pointer[physical] = value;
            }
        }
    }

    bool fillNative(Tensor& target, Scalar value)
    {
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_DEVICE_FILL");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled && !target.is_cpu()) return false;
        // Validate before any store, even for an empty target, matching the existing scalar contract.
        std::uint64_t bits = 0;
        switch (target.dtype())
        {
        case kFloat32: bits = payload<float>(value); break;
        case kFloat64: bits = payload<double>(value); break;
        case kInt64: bits = payload<Index>(value); break;
        case kInt32: bits = payload<std::int32_t>(value); break;
        case kUInt8: bits = payload<std::uint8_t>(value); break;
        case kUInt16: bits = payload<std::uint16_t>(value); break;
        case kBool: bits = payload<bool>(value); break;
        }
        if (target.numel() == 0) return true;
        bool dense = target.is_contiguous() || tensor::nonOverlapping(target.sizes(), target.strides(), true);
        bool serial = !dense && !tensor::nonOverlapping(target.sizes(), target.strides());
        Tensor canonical;
        Tensor* destination = &target;
        if (serial)
        {
            canonical = uniqueFillView(target);
            destination = &canonical;
            dense = tensor::nonOverlapping(canonical.sizes(), canonical.strides(), true);
            serial = !dense && !tensor::nonOverlapping(canonical.sizes(), canonical.strides());
        }
        auto& context = *tensor::Access::storage(target).context;
        std::lock_guard<std::recursive_mutex> lock(context.mutex);
        if (target.is_cpu())
        {
            switch (target.dtype())
            {
            case kFloat32: fillCpu<float>(*destination, bits, dense, serial); break;
            case kFloat64: fillCpu<double>(*destination, bits, dense, serial); break;
            case kInt64: fillCpu<Index>(*destination, bits, dense, serial); break;
            case kInt32: fillCpu<std::int32_t>(*destination, bits, dense, serial); break;
            case kUInt8: fillCpu<std::uint8_t>(*destination, bits, dense, serial); break;
            case kUInt16: fillCpu<std::uint16_t>(*destination, bits, dense, serial); break;
            case kBool: fillCpu<bool>(*destination, bits, dense, serial); break;
            }
            return true;
        }
#ifdef PLAMATRIX_WITH_CUDA
        if (target.is_cuda())
        {
            fillCuda(*destination, bits, dense, serial);
            return true;
        }
#endif
        auto view = dense ? tensor::Access::view(*destination, {destination->numel()}, {1},
            tensor::Access::offset(*destination)) : *destination;
        auto operation = task(view, view, view, view);
        operation.parameters.op = static_cast<int>(Op::Fill);
        // Four 16-bit words fit the Vulkan no-shaderInt64 parameter checks without loss of bits.
        for (int i = 0; i < 4; ++i) operation.parameters.args[i] = (bits >> (i * 16)) & 65535;
        operation.parameters.args[4] = serial;
        run(operation);
        return true;
    }
}
