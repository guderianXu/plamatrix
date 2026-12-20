#include <cstdint>
#include <limits>
#include "plamatrix/internal/ops/batch.h"
#include "plamatrix/internal/ops/tensor_ops.h"

namespace plamatrix::v1
{
    struct TensorBatch::Impl
    {
        struct Node
        {
            Tensor source;
            std::vector<Index> shape;
            Index count;
            std::size_t a = 0, b = 0;
            bool multiply = false;
        };
        std::shared_ptr<const void> identity = std::make_shared<int>(0);
        std::vector<Node> nodes;
        std::size_t budget, commands = 0;
        Index owned_elements = 0;
        explicit Impl(std::size_t bytes) : budget(bytes)
        {
        }
        void reserve(Index count, ScalarType dtype)
        {
            if (count > std::numeric_limits<Index>::max() - owned_elements)
                throw std::overflow_error("Tensor batch element count overflow");
            const auto size = internal::tensor::scalarBytes(dtype);
            const auto total = static_cast<std::uint64_t>(owned_elements + count);
            if (total > budget / size)
                throw std::length_error("Tensor batch owned-memory budget exceeded");
        }
    };

    TensorBatch::TensorBatch(std::size_t bytes) : _impl(std::make_unique<Impl>(bytes))
    {
    }
    TensorBatch::~TensorBatch() = default;
    TensorBatch::TensorBatch(TensorBatch&&) noexcept = default;
    TensorBatch& TensorBatch::operator=(TensorBatch&&) noexcept = default;

    std::size_t TensorBatch::check(const TensorBatchValue& value) const
    {
        if (!_impl || value._owner.lock() != _impl->identity || value._index >= _impl->nodes.size())
            throw std::invalid_argument("Tensor batch value is invalid or belongs to another graph");
        return value._index;
    }

    TensorBatchValue TensorBatch::input(const Tensor& tensor)
    {
        if (!_impl)
            throw std::logic_error("Moved-from TensorBatch");
        internal::tensor::Access::storage(tensor);
        if ((tensor.dtype() != kFloat32 && tensor.dtype() != kFloat64) ||
            (tensor.device().type() != kCPU && tensor.device().type() != kCUDA))
            throw std::invalid_argument("Tensor batch supports Float32/Float64 on CPU/CUDA only");
        if (!_impl->nodes.empty())
        {
            const auto& first = _impl->nodes.front().source;
            if (first.device() != tensor.device() || first.dtype() != tensor.dtype())
                throw std::invalid_argument("Tensor batch inputs must have the same device and dtype");
        }
        if (_impl->nodes.size() >= 128)
            throw std::length_error("Tensor batch node limit exceeded");
        _impl->reserve(tensor.numel(), tensor.dtype());
        _impl->nodes.push_back({tensor, tensor.sizes(), tensor.numel()});
        _impl->owned_elements += tensor.numel();
        return TensorBatchValue(_impl->identity, _impl->nodes.size() - 1);
    }

    TensorBatchValue TensorBatch::binary(TensorBatchValue a, TensorBatchValue b, bool multiply)
    {
        const auto ai = check(a), bi = check(b);
        if (_impl->commands >= 64 || _impl->nodes.size() >= 128)
            throw std::length_error("Tensor batch command/node limit exceeded");
        const auto& an = _impl->nodes[ai];
        const auto& bn = _impl->nodes[bi];
        if (an.count != 1 && bn.count != 1 && an.shape != bn.shape)
            throw std::invalid_argument("Tensor batch requires equal shapes or a whole-tensor scalar");
        const auto shape = an.count == 1 && bn.count != 1   ? bn.shape
                           : bn.count == 1 && an.count != 1 ? an.shape
                                                            : internal::tensorops::broadcastShape(an.shape, bn.shape);
        const auto count = internal::tensor::checkedProduct(shape);
        _impl->reserve(count, _impl->nodes.front().source.dtype());
        _impl->nodes.push_back({{}, shape, count, ai, bi, multiply});
        _impl->owned_elements += count;
        ++_impl->commands;
        return TensorBatchValue(_impl->identity, _impl->nodes.size() - 1);
    }

    TensorBatchValue TensorBatch::add(TensorBatchValue a, TensorBatchValue b)
    {
        return binary(a, b, false);
    }
    TensorBatchValue TensorBatch::mul(TensorBatchValue a, TensorBatchValue b)
    {
        return binary(a, b, true);
    }

    TensorBatchJob TensorBatch::submit(const std::vector<TensorBatchValue>& outputs) const
    {
        if (outputs.empty())
            throw std::invalid_argument("Tensor batch requires at least one output");
        std::vector<std::size_t> requested;
        for (const auto& value : outputs)
            requested.push_back(check(value));
        const auto options = _impl->nodes.front().source.options();
        Index arena_size = 0;
        for (const auto& node : _impl->nodes)
            if (!node.source.defined())
                arena_size += node.count;
        auto arena = empty({arena_size}, options);
        internal::batch::Work work;
        work.values.reserve(_impl->nodes.size());
        Index offset = 0;
        for (const auto& node : _impl->nodes)
        {
            if (node.source.defined())
            {
                // Snapshot completion is synchronous. The caller must not race mutation during submit().
                auto packed = node.source.contiguous();
                work.values.push_back(node.source.is_contiguous() ? packed.clone() : std::move(packed));
            }
            else
            {
                work.values.push_back(internal::tensor::Access::view(
                    arena, node.shape, internal::tensor::contiguousStrides(node.shape), offset));
                work.commands.push_back({node.a, node.b, work.values.size() - 1, node.multiply});
                offset += node.count;
            }
        }
        for (const auto id : requested)
            work.outputs.push_back(work.values[id]);
        return internal::batch::submit(std::move(work));
    }
} // namespace plamatrix::v1
