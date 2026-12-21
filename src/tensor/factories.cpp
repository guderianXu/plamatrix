#include "plamatrix/internal/tensor/storage.h"

#include <random>

namespace plamatrix::internal::tensor
{
    Tensor emptyForWrite(std::vector<Index> shape, TensorOptions options)
    {
        const auto count = checkedProduct(shape);
        const auto context = contextFor(options.device(), options.dtype());
        auto storage = std::make_shared<Storage>(context, options.dtype(), count, nullptr, true);
        return Access::make(std::move(storage), std::move(shape));
    }
}

namespace plamatrix::v1
{
    namespace impl = internal::tensor;

    Tensor empty(std::vector<Index> shape, TensorOptions options)
    {
        const auto count = impl::checkedProduct(shape);
        const auto context = impl::contextFor(options.device(), options.dtype());
        // Storage serializes allocation and accounting. Shape construction needs no context lock.
        auto storage = std::make_shared<impl::Storage>(context, options.dtype(), count);
        return impl::Access::make(std::move(storage), std::move(shape));
    }

    Tensor full(std::vector<Index> shape, double value, TensorOptions options)
    {
        auto result = impl::emptyForWrite(std::move(shape), options);
        result.fill_(value);
        return result;
    }
    Tensor zeros(std::vector<Index> shape, TensorOptions options) { return full(std::move(shape), 0, options); }
    Tensor ones(std::vector<Index> shape, TensorOptions options) { return full(std::move(shape), 1, options); }

    Tensor randn(std::vector<Index> shape, TensorOptions options)
    {
        if (options.dtype() != kFloat32 && options.dtype() != kFloat64)
            throw std::invalid_argument("Tensor randn requires floating dtype");
        auto result = empty(std::move(shape), options);
        thread_local std::mt19937_64 generator(std::random_device{}());
        std::normal_distribution<double> distribution;
        if (result.dtype() == kFloat32)
        {
            std::vector<float> host(static_cast<std::size_t>(result.numel()));
            for (auto& value : host) value = static_cast<float>(distribution(generator));
            impl::Access::storage(result).upload(host.data());
        }
        else
        {
            std::vector<double> host(static_cast<std::size_t>(result.numel()));
            for (auto& value : host) value = distribution(generator);
            impl::Access::storage(result).upload(host.data());
        }
        return result;
    }

    Tensor from_blob(void* data, std::vector<Index> shape, TensorOptions options)
    {
        options = TensorOptions(kCPU).merge_in(options);
        if (options.device().type() != kCPU)
            throw std::invalid_argument("Tensor from_blob currently accepts explicit CPU memory only");
        const auto count = impl::checkedProduct(shape);
        if (!data && count != 0) throw std::invalid_argument("Tensor from_blob received null data");
        if (reinterpret_cast<std::uintptr_t>(data) % impl::scalarBytes(options.dtype()) != 0)
            throw std::invalid_argument("Tensor from_blob pointer is not aligned for dtype");
        const auto context = impl::contextFor(options.device(), options.dtype());
        auto storage = std::make_shared<impl::Storage>(context, options.dtype(), count, data);
        return impl::Access::make(std::move(storage), std::move(shape));
    }
}
