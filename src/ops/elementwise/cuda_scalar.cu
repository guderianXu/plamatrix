#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "algorithm.h"
#include "cuda_scalar.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/scalar.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        bool enabled(const Tensor& input)
        {
            static const bool disabled = []
            {
                const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_INLINE_SCALARS");
                return value && std::strcmp(value, "1") == 0;
            }();
            return !disabled && input.is_cuda() && input.is_contiguous();
        }

        ScalarType wrappedType(Scalar value, ScalarType type)
        {
            if (!value.isIntegral() && !floating(type)) return defaultFloat();
            if (value.isIntegral() && !value.isBoolean() && type == kBool) return kInt64;
            return type;
        }

        template <typename T>
        T converted(Scalar value)
        {
            // Integral Scalar values must never pass through double (e.g. Int64 above 2^53).
            return value.isIntegral() ? tensor::scalarCast<T>(value.toLong()) :
                tensor::scalarCast<T>(value.toDouble());
        }

        template <typename T, Op Operation>
        __global__ void kernel(const T* input, T* output, Index count, T value, T upper)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
                output[i] = apply(input[i], value, upper, Operation);
        }

        template <typename T>
        void execute(const Tensor& input, Scalar value, Scalar upper, Op op, Tensor& output)
        {
            const T b = converted<T>(value), hi = converted<T>(upper);
            auto& owner = *tensor::Access::storage(input).context;
            auto lock = owner.acquire();
            output = empty(input.sizes(), input.options());
            if (input.numel() == 0) return;
            ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
            const auto stream = internal::cuda::NativeAccess::stream(*owner.execution);
            const auto groups = static_cast<unsigned>(std::min<Index>((input.numel() - 1) / 256 + 1, 65535));
            switch (op)
            {
#define PM_SCALAR_CASE(Name) case Op::Name: \
                kernel<T, Op::Name><<<groups, 256, 0, stream>>>( \
                    input.data_ptr<T>(), output.data_ptr<T>(), input.numel(), b, hi); break;
                PM_SCALAR_CASE(Add)
                PM_SCALAR_CASE(Sub)
                PM_SCALAR_CASE(Mul)
                PM_SCALAR_CASE(Div)
                PM_SCALAR_CASE(Atan2)
                PM_SCALAR_CASE(Remainder)
                PM_SCALAR_CASE(BitXor)
                PM_SCALAR_CASE(BitAnd)
                PM_SCALAR_CASE(LeftShift)
                PM_SCALAR_CASE(RightShift)
                PM_SCALAR_CASE(Clamp)
#undef PM_SCALAR_CASE
            default: throw std::logic_error("Unsupported inline scalar operation");
            }
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            owner.execution->synchronize();
        }

        void dispatch(const Tensor& input, Scalar value, Scalar upper, Op op, Tensor& output)
        {
            switch (input.dtype())
            {
            case kFloat32: execute<float>(input, value, upper, op, output); break;
            case kFloat64: execute<double>(input, value, upper, op, output); break;
            case kInt64: execute<Index>(input, value, upper, op, output); break;
            case kInt32: execute<std::int32_t>(input, value, upper, op, output); break;
            case kUInt8: execute<std::uint8_t>(input, value, upper, op, output); break;
            case kUInt16: execute<std::uint16_t>(input, value, upper, op, output); break;
            case kBool: execute<bool>(input, value, upper, op, output); break;
            }
        }
    }

    bool scalarBinaryCuda(const Tensor& input, Scalar value, Op op, Tensor& output)
    {
        if (!enabled(input) || wrappedType(value, input.dtype()) != input.dtype()) return false;
        const auto type = input.dtype();
        if (op >= Op::BitXor && op <= Op::RightShift && floating(type)) return false;
        if (type == kBool && (op == Op::Sub || op == Op::LeftShift || op == Op::RightShift)) return false;
        if ((op == Op::Div || op == Op::Atan2) && !floating(type)) return false;
        // Keep the existing integer zero-divisor check and its exception precedence.
        if (op == Op::Remainder && !floating(type)) return false;
        dispatch(input, value, 0, op, output);
        return true;
    }

    bool scalarClampCuda(const Tensor& input, std::optional<Scalar> lower,
                         std::optional<Scalar> upper, Tensor& output)
    {
        if (!enabled(input) || input.dtype() == kBool || (!lower && !upper)) return false;
        for (const auto& bound : {lower, upper})
            if (bound && wrappedType(*bound, input.dtype()) != input.dtype()) return false;
        const auto type = input.dtype();
        const Scalar lo = lower ? *lower : floating(type) ? Scalar(-std::numeric_limits<double>::infinity()) :
            Scalar((type == kUInt8 || type == kUInt16) ? Index(0) :
                type == kInt32 ? Index(INT32_MIN) : INT64_MIN);
        const Scalar hi = upper ? *upper : floating(type) ? Scalar(std::numeric_limits<double>::infinity()) :
            Scalar(type == kUInt8 ? Index(255) : type == kUInt16 ? Index(65535) :
                type == kInt32 ? Index(INT32_MAX) : INT64_MAX);
        dispatch(input, lo, hi, Op::Clamp, output);
        return true;
    }
}
