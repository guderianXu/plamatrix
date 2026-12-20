#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "algorithm.h"
#include "cuda_predicate.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/internal/tensor/scalar.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        template <typename T>
        T converted(Scalar value)
        {
            return value.isIntegral() ? tensor::scalarCast<T>(value.toLong()) :
                tensor::scalarCast<T>(value.toDouble());
        }

        Scalar wrappedValue(Scalar value, ScalarType type)
        {
            // Wrap before promotion: e.g. UInt8.eq(Index(-1)) compares against UInt8(255).
            switch (type)
            {
            case kFloat32: return converted<float>(value);
            case kFloat64: return converted<double>(value);
            case kInt32: return converted<std::int32_t>(value);
            case kUInt8: return converted<std::uint8_t>(value);
            case kUInt16: return converted<std::uint16_t>(value);
            case kBool: return converted<bool>(value);
            default: return converted<Index>(value);
            }
        }

        template <typename T, Predicate Pred>
        __global__ void compare(const T* input, bool* output, Index count, T scalar)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
                output[i] = evaluate(input[i], scalar, Pred);
        }

        template <typename T>
        void execute(const Tensor& input, Scalar value, Predicate pred, Tensor& output, cudaStream_t stream)
        {
            const auto scalar = converted<T>(value);
            const auto groups = static_cast<unsigned>(std::min<Index>((input.numel() - 1) / 256 + 1, 65535));
            switch (pred)
            {
#define PM_PREDICATE_CASE(Name) case Predicate::Name: \
                compare<T, Predicate::Name><<<groups, 256, 0, stream>>>( \
                    input.data_ptr<T>(), output.data_ptr<bool>(), input.numel(), scalar); break;
                PM_PREDICATE_CASE(Eq)
                PM_PREDICATE_CASE(Ne)
                PM_PREDICATE_CASE(Gt)
                PM_PREDICATE_CASE(Ge)
                PM_PREDICATE_CASE(Lt)
                PM_PREDICATE_CASE(Le)
#undef PM_PREDICATE_CASE
            default: throw std::logic_error("Unsupported scalar predicate");
            }
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    bool scalarPredicateCuda(const Tensor& input, Scalar value, Predicate pred, Tensor& output)
    {
        if (!input.is_cuda() || !input.is_contiguous()) return false;
        static const bool disabled = []
        {
            const auto* flag = std::getenv("PLAMATRIX_TENSOR_DISABLE_SCALAR_PREDICATES");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        if (disabled) return false;
        const auto wrapped_type = value.isIntegral() ? (input.dtype() == kBool ? kInt64 : input.dtype()) :
            tensorops::floating(input.dtype()) ? input.dtype() : tensorops::defaultFloat();
        auto type = tensorops::promoted(input.dtype(), wrapped_type);
        if (type == kUInt8 || type == kUInt16 || type == kInt32) type = kInt64;
        const auto scalar = wrappedValue(value, wrapped_type);
        auto& owner = *tensor::Access::storage(input).context;
        auto lock = owner.acquire();
        const auto source = input.to(type);
        output = empty(input.sizes(), input.options().dtype(kBool));
        if (output.numel() == 0) return true;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
        const auto stream = cuda::NativeAccess::stream(*owner.execution);
        switch (type)
        {
        case kFloat32: execute<float>(source, scalar, pred, output, stream); break;
        case kFloat64: execute<double>(source, scalar, pred, output, stream); break;
        case kInt64: execute<Index>(source, scalar, pred, output, stream); break;
        default: throw std::logic_error("Invalid promoted scalar predicate dtype");
        }
        owner.execution->synchronize();
        return true;
    }
}
