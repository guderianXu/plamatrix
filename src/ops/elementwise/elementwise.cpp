#include <limits>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/tensor/ops/elementwise.h"
#include "cuda_scalar.h"

namespace plamatrix::v1
{
    namespace impl = internal::tensorops;
    namespace
    {
        bool bitOperation(impl::Op op)
        {
            return op >= impl::Op::BitXor && op <= impl::Op::RightShift;
        }
        bool inlineScalar(const Tensor& input, Scalar value, impl::Op op, Tensor& result)
        {
#ifdef PLAMATRIX_WITH_CUDA
            return impl::scalarBinaryCuda(input, value, op, result);
#else
            return false;
#endif
        }
        Tensor binary(const Tensor& input, const Tensor& other, impl::Op op)
        {
            impl::sameDevice(input, other);
            auto type = impl::promoted(input.dtype(), other.dtype());
            if (bitOperation(op) && impl::floating(type))
                throw std::invalid_argument("Bitwise operations require integral or Bool dtype");
            if (type == kBool && (op == impl::Op::Sub || op == impl::Op::LeftShift || op == impl::Op::RightShift))
                throw std::invalid_argument("Bool subtraction/shifts are unsupported");
            if ((op == impl::Op::Div || op == impl::Op::Atan2) && !impl::floating(type)) type = impl::defaultFloat();
            const auto shape = impl::broadcastShape(input.sizes(), other.sizes());
            const auto a = impl::expanded(input.to(type), shape), b = impl::expanded(other.to(type), shape);
            if (op == impl::Op::Remainder && !impl::floating(type) && other.eq(0).nonzero().size(0) != 0)
                throw std::invalid_argument("Integer remainder divisor must be nonzero");
            auto result = internal::tensor::emptyForWrite(shape, input.options().dtype(type));
            auto t = impl::task(a, b, a, result);
            t.parameters.op = static_cast<int>(op);
            impl::run(t);
            return result;
        }
        Tensor unary(const Tensor& input, impl::Op op)
        {
            auto type = input.dtype();
            if (type == kBool && (op == impl::Op::Neg || op == impl::Op::Abs))
                throw std::invalid_argument("Bool neg/abs are unsupported");
            if (op >= impl::Op::Sqrt && op <= impl::Op::Cos && !impl::floating(type)) type = impl::defaultFloat();
            auto a = input.to(type);
            auto result = internal::tensor::emptyForWrite(input.sizes(), input.options().dtype(op == impl::Op::IsFinite ? kBool : type));
            auto t = impl::task(a, a, a, result);
            t.parameters.op = static_cast<int>(op);
            impl::run(t);
            return result;
        }
    }

#define PM_BINARY(Name, Code) \
    Tensor Name(const Tensor& a, const Tensor& b) { return binary(a, b, impl::Op::Code); } \
    Tensor Name(const Tensor& a, Scalar b) \
    { \
        Tensor result; \
        if (inlineScalar(a, b, impl::Op::Code, result)) return result; \
        return Name(a, impl::wrappedScalar(b, a)); \
    } \
    Tensor Tensor::Name(const Tensor& b) const { return plamatrix::Name(*this, b); } \
    Tensor Tensor::Name(Scalar b) const { return plamatrix::Name(*this, b); }
    PM_BINARY(mul, Mul)
    PM_BINARY(div, Div)
    PM_BINARY(atan2, Atan2)
    PM_BINARY(remainder, Remainder)
    PM_BINARY(bitwise_xor, BitXor)
    PM_BINARY(bitwise_and, BitAnd)
    PM_BINARY(bitwise_left_shift, LeftShift)
    PM_BINARY(bitwise_right_shift, RightShift)
#undef PM_BINARY

#define PM_ALPHA(Name, Code) \
    Tensor Name(const Tensor& a, const Tensor& b, Scalar alpha) \
    { \
        const auto type = impl::promoted(a.dtype(), b.dtype()); \
        if (!impl::floating(type) && !alpha.isIntegral()) \
            throw std::invalid_argument("Integral add/sub requires integral alpha"); \
        return binary(a, alpha.toDouble() == 1 ? b : mul(b.to(type), alpha), impl::Op::Code); \
    } \
    Tensor Name(const Tensor& a, Scalar b, Scalar alpha) \
    { \
        Tensor result; \
        if ((alpha.isIntegral() || impl::floating(a.dtype())) && alpha.toDouble() == 1 && \
            inlineScalar(a, b, impl::Op::Code, result)) return result; \
        return Name(a, impl::wrappedScalar(b, a), alpha); \
    } \
    Tensor Tensor::Name(const Tensor& b, Scalar alpha) const { return plamatrix::Name(*this, b, alpha); } \
    Tensor Tensor::Name(Scalar b, Scalar alpha) const { return plamatrix::Name(*this, b, alpha); }
    PM_ALPHA(add, Add)
    PM_ALPHA(sub, Sub)
#undef PM_ALPHA

#define PM_UNARY(Name, Code) \
    Tensor Name(const Tensor& a) { return unary(a, impl::Op::Code); } \
    Tensor Tensor::Name() const { return plamatrix::Name(*this); }
    PM_UNARY(neg, Neg)
    PM_UNARY(abs, Abs)
    PM_UNARY(sqrt, Sqrt)
    PM_UNARY(exp, Exp)
    PM_UNARY(sin, Sin)
    PM_UNARY(cos, Cos)
    PM_UNARY(floor, Floor)
    PM_UNARY(round, Round)
    PM_UNARY(isfinite, IsFinite)
#undef PM_UNARY

    Tensor clamp(const Tensor& input, std::optional<Scalar> min, std::optional<Scalar> max)
    {
        if (!min && !max) throw std::invalid_argument("clamp requires min or max");
#ifdef PLAMATRIX_WITH_CUDA
        Tensor inline_result;
        if (impl::scalarClampCuda(input, min, max, inline_result)) return inline_result;
#endif
        auto type = input.dtype();
        for (const auto& bound : {min, max})
            if (bound) type = impl::promoted(type, impl::wrappedScalar(*bound, input).dtype());
        const auto options = input.options().dtype(type);
        const auto lower = min ? impl::scalar(*min, options) : impl::floating(type)
            ? full({}, -std::numeric_limits<double>::infinity(), options)
            : full({}, (type == kUInt8 || type == kUInt16) ? Index(0) :
                type == kInt32 ? Index(INT32_MIN) : INT64_MIN, options);
        const auto upper = max ? impl::scalar(*max, options) : impl::floating(type)
            ? full({}, std::numeric_limits<double>::infinity(), options)
            : full({}, type == kUInt8 ? Index(255) : type == kUInt16 ? Index(65535) :
                type == kInt32 ? Index(INT32_MAX) : INT64_MAX, options);
        // min > max follows torch: all finite values become max.
        auto bounds = empty({2}, options);
        auto first = bounds.select(0, 0), second = bounds.select(0, 1);
        impl::copy(lower, first); impl::copy(upper, second);
        auto a = input.to(type);
        auto result = internal::tensor::emptyForWrite(input.sizes(), options);
        auto t = impl::task(a, bounds, a, result);
        t.parameters.op = static_cast<int>(impl::Op::Clamp);
        impl::run(t);
        return result;
    }
    Tensor Tensor::clamp(std::optional<Scalar> min, std::optional<Scalar> max) const
    {
        return plamatrix::clamp(*this, min, max);
    }
    Tensor where(const Tensor& condition, const Tensor& input, const Tensor& other)
    {
        impl::sameDevice(input, other); impl::sameDevice(input, condition);
        if (condition.dtype() != kBool) throw std::invalid_argument("where requires Bool condition");
        const auto shape = impl::broadcastShape(impl::broadcastShape(input.sizes(), other.sizes()), condition.sizes());
        const auto type = impl::promoted(input.dtype(), other.dtype());
        const auto a = impl::expanded(input.to(type), shape), b = impl::expanded(other.to(type), shape);
        const auto c = impl::expanded(condition, shape);
        auto result = internal::tensor::emptyForWrite(shape, input.options().dtype(type));
        auto t = impl::task(a, b, c, result);
        t.parameters.op = static_cast<int>(impl::Op::Where);
        impl::run(t);
        return result;
    }
    Tensor where(const Tensor& c, const Tensor& a, Scalar b) { return where(c, a, impl::wrappedScalar(b, a)); }
    Tensor where(const Tensor& c, Scalar a, const Tensor& b) { return where(c, impl::wrappedScalar(a, b), b); }
    Tensor where(const Tensor& c, Scalar a, Scalar b)
    {
        const auto type = !a.isIntegral() || !b.isIntegral() ? impl::defaultFloat() :
            a.isBoolean() && b.isBoolean() ? kBool : kInt64;
        return where(c, impl::scalar(a, c.options().dtype(type)), impl::scalar(b, c.options().dtype(type)));
    }
    Tensor masked_fill(const Tensor& input, const Tensor& mask, Scalar value)
    {
        if (impl::broadcastShape(input.sizes(), mask.sizes()) != input.sizes())
            throw std::invalid_argument("masked_fill mask must broadcast to input");
        return where(mask, impl::scalar(value, input.options()), input);
    }
    Tensor Tensor::masked_fill(const Tensor& mask, Scalar value) const { return plamatrix::masked_fill(*this, mask, value); }
    Tensor& Tensor::masked_fill_(const Tensor& mask, Scalar value)
    {
        auto result = masked_fill(mask, value);
        impl::copy(result, *this);
        return *this;
    }
    Tensor operator-(Scalar a, const Tensor& b) { return sub(impl::wrappedScalar(a, b), b); }
    Tensor operator/(Scalar a, const Tensor& b) { return div(impl::wrappedScalar(a, b), b); }
}
