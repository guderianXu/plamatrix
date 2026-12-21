#include <algorithm>
#include <cmath>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/internal/tensor/scalar.h"

namespace plamatrix::v1
{
    Index Scalar::toLong() const
    {
        return _integral ? _integer : internal::tensor::scalarCast<Index>(_floating);
    }
}

namespace plamatrix::internal::tensorops
{
    bool floating(ScalarType type) { return type == kFloat32 || type == kFloat64; }
    ScalarType defaultFloat()
    {
        return kDefaultFloat;
    }
    ScalarType promoted(ScalarType a, ScalarType b)
    {
        for (const auto type : {kFloat64, kFloat32, kInt64, kInt32, kUInt16, kUInt8})
            if (a == type || b == type) return type;
        return kBool;
    }
    void sameDevice(const Tensor& a, const Tensor& b)
    {
        if (a.device() != b.device()) throw std::invalid_argument("Tensor operands must share a device");
    }
    std::vector<Index> broadcastShape(const std::vector<Index>& a, const std::vector<Index>& b)
    {
        std::vector<Index> shape(std::max(a.size(), b.size()), 1);
        for (std::size_t i = 0; i < shape.size(); ++i)
        {
            const auto av = i < a.size() ? a[a.size() - 1 - i] : 1;
            const auto bv = i < b.size() ? b[b.size() - 1 - i] : 1;
            if (av != bv && av != 1 && bv != 1) throw std::invalid_argument("Incompatible broadcast dimensions");
            shape[shape.size() - 1 - i] = av == 1 ? bv : av;
        }
        return shape;
    }
    Tensor expanded(const Tensor& input, const std::vector<Index>& shape)
    {
        if (broadcastShape(input.sizes(), shape) != shape) throw std::invalid_argument("Cannot expand Tensor");
        std::vector<Index> strides(shape.size(), 0);
        const auto lead = shape.size() - input.sizes().size();
        for (std::size_t i = 0; i < input.sizes().size(); ++i)
            if (input.size(i) != 1) strides[lead + i] = input.stride(i);
        return tensor::Access::view(input, shape, std::move(strides), tensor::Access::offset(input));
    }
    Tensor scalar(Scalar value, TensorOptions options)
    {
        return value.isIntegral() ? full({}, value.toLong(), options) : full({}, value.toDouble(), options);
    }
    Tensor wrappedScalar(Scalar value, const Tensor& input)
    {
        auto type = input.dtype();
        if (!value.isIntegral() && !floating(type)) type = defaultFloat();
        else if (value.isIntegral() && !value.isBoolean() && type == kBool) type = kInt64;
        return scalar(value, input.options().dtype(type));
    }
    Task task(const Tensor& a, const Tensor& b, const Tensor& c, const Tensor& out)
    {
        Task t{a, b, c, out};
        const auto rank = out.dim();
        t.metadata.push_back(rank);
        t.metadata.insert(t.metadata.end(), out.sizes().begin(), out.sizes().end());
        for (const auto* value : {&a, &b, &c, &out})
        {
            std::vector<Index> strides(rank, 0);
            const auto lead = rank - value->dim();
            if (lead >= 0)
                for (Index i = 0; i < value->dim(); ++i)
                    if (value->size(i) != 1 || value == &out) strides[lead + i] = value->stride(i);
            t.metadata.insert(t.metadata.end(), strides.begin(), strides.end());
        }
        for (const auto* value : {&a, &b, &c, &out}) t.metadata.push_back(tensor::Access::offset(*value));
        t.parameters.count = out.numel();
        return t;
    }
    void run(Task& t)
    {
        if (t.parameters.count == 0) return;
        auto& storage = tensor::Access::storage(t.out);
#ifdef PLAMATRIX_WITH_CUDA
        // Linear and inline-metadata CUDA launches own all arguments. Shared scratch
        // still takes the context lock in the uploaded metadata path.
        if (t.parameters.kind == Kind::Elementwise && t.out.is_cuda()) return cuda(t);
#endif
        auto lock = storage.context->acquire();
        if (t.parameters.kind == Kind::Matmul && blas(t)) return;
        switch (t.out.device().type())
        {
        case kCPU: return cpu(t);
#ifdef PLAMATRIX_WITH_CUDA
        case kCUDA: return cuda(t);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
        case kOpenCL: return openCl(t);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        case kVulkan: return vulkan(t);
#endif
        default: throw std::runtime_error("Tensor operation backend unavailable");
        }
    }
    void copy(const Tensor& source, Tensor& destination)
    {
        if (source.dtype() != destination.dtype()) throw std::invalid_argument("Native copy requires matching dtype");
        sameDevice(source, destination);
        if (!tensor::nonOverlapping(destination.sizes(), destination.strides()))
            throw std::invalid_argument("Overlapping Tensor copy destination");
        auto t = task(expanded(source, destination.sizes()), source, source, destination);
        t.parameters.op = static_cast<int>(Op::Copy);
        run(t);
    }
    Tensor materialize(const Tensor& input)
    {
        auto result = tensor::emptyForWrite(input.sizes(), input.options());
        copy(input, result);
        return result;
    }
}
