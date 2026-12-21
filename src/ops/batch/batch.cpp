#include <algorithm>
#include <array>
#ifdef PLAMATRIX_WITH_CUDA
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#endif
#include <cstdint>
#include "stream.h"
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
            Operation op = Operation::Add;
            std::size_t condition = 0;
            bool mask() const { return op == Operation::Lt || op == Operation::Ne; }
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

    TensorBatchValue TensorBatch::append(TensorBatchValue a, TensorBatchValue b, Operation op,
                                         TensorBatchValue condition)
    {
        const auto ai = check(a), bi = check(b);
        if (_impl->commands >= 64 || _impl->nodes.size() >= 128)
            throw std::length_error("Tensor batch command/node limit exceeded");
        const auto& an = _impl->nodes[ai];
        const auto& bn = _impl->nodes[bi];
        if (an.mask() || bn.mask()) throw std::invalid_argument("Expected numeric batch operands");
        auto shape = an.shape;
        Index count = an.count;
        const auto combine = [&](const Impl::Node& node)
        {
            if (count == 1 && node.count == 1) shape = internal::tensorops::broadcastShape(shape, node.shape);
            else if (count == 1) { shape = node.shape; count = node.count; }
            else if (node.count != 1 && node.shape != shape)
                throw std::invalid_argument("Tensor batch requires equal shapes or a whole-tensor scalar");
        };
        combine(bn);
        const auto ci = op == Operation::Where ? check(condition) : 0;
        if (op == Operation::Where)
        {
            const auto& mask = _impl->nodes[ci];
            if (!mask.mask()) throw std::invalid_argument("Batch where requires a comparison mask");
            combine(mask);
        }
        // Keep the existing conservative, graph-level budget even when slots can be reused.
        _impl->reserve(count, _impl->nodes.front().source.dtype());
        _impl->nodes.push_back({{}, std::move(shape), count, ai, bi, op, ci});
        _impl->owned_elements += count;
        ++_impl->commands;
        return TensorBatchValue(_impl->identity, _impl->nodes.size() - 1);
    }

    TensorBatchValue TensorBatch::add(TensorBatchValue a, TensorBatchValue b)
    {
        return append(a, b, Operation::Add);
    }
    TensorBatchValue TensorBatch::sub(TensorBatchValue a, TensorBatchValue b)
    {
        return append(a, b, Operation::Sub);
    }
    TensorBatchValue TensorBatch::mul(TensorBatchValue a, TensorBatchValue b)
    {
        return append(a, b, Operation::Mul);
    }
    TensorBatchValue TensorBatch::lt(TensorBatchValue a, TensorBatchValue b)
    {
        return append(a, b, Operation::Lt);
    }
    TensorBatchValue TensorBatch::ne(TensorBatchValue a, TensorBatchValue b)
    {
        return append(a, b, Operation::Ne);
    }
    TensorBatchValue TensorBatch::where(TensorBatchValue condition, TensorBatchValue a, TensorBatchValue b)
    {
        return append(a, b, Operation::Where, condition);
    }

    TensorBatchJob TensorBatch::submit(const std::vector<TensorBatchValue>& outputs) const
    {
        return submitImpl(outputs, nullptr);
    }

    TensorBatchJob TensorBatch::submit(const std::vector<TensorBatchValue>& outputs, const TensorStream& stream) const
    {
        return submitImpl(outputs, &stream);
    }

    TensorBatchJob TensorBatch::submitImpl(const std::vector<TensorBatchValue>& outputs, const TensorStream* stream) const
    {
        if (outputs.empty())
            throw std::invalid_argument("Tensor batch requires at least one output");
        std::vector<std::size_t> requested;
        for (const auto& value : outputs)
            requested.push_back(check(value));
        const auto options = _impl->nodes.front().source.options();
        if (stream && stream->device() != options.device())
            throw std::invalid_argument("Batch and stream devices must match");
        const auto& nodes = _impl->nodes;
        std::array<std::size_t, 128> last{};
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const auto& node = nodes[i];
            if (node.source.defined()) continue;
            last[node.a] = last[node.b] = i;
            if (node.op == Operation::Where) last[node.condition] = i;
        }
        for (auto id : requested) last[id] = nodes.size();

        // Only reuse exact-size storage after the final read. A requested value
        // is live through completion, including repeated outputs and branches.
        struct Slot { Index count, offset; std::size_t end; bool mask; };
        std::vector<Slot> slots;
        std::array<Index, 128> offsets{};
        Index numeric = 0, masks = 0;
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const auto& node = nodes[i];
            if (node.source.defined()) continue;
            const auto free = std::find_if(slots.begin(), slots.end(), [&](const Slot& slot)
                { return slot.end < i && slot.mask == node.mask() && slot.count == node.count; });
            if (free != slots.end())
            {
                offsets[i] = free->offset;
                free->end = last[i];
            }
            else
            {
                auto& size = node.mask() ? masks : numeric;
                offsets[i] = size;
                slots.push_back({node.count, size, last[i], node.mask()});
                size += node.count;
            }
        }
        internal::batch::Work work;
        work.values.reserve(nodes.size());
        work.commands.reserve(_impl->commands);
        auto arena = internal::tensor::emptyForWrite({numeric}, options);
        Tensor flags;
        if (masks) flags = internal::tensor::emptyForWrite({masks}, options.dtype(kBool));
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const auto& node = nodes[i];
            if (node.source.defined())
            {
                if (node.source.is_cuda() && node.source.is_contiguous())
                    work.values.push_back(internal::tensor::emptyForWrite(node.shape, options));
                else
                    work.values.push_back(node.source.is_contiguous() ? node.source.clone() : node.source.contiguous());
            }
            else
            {
                if (node.mask() && !flags.defined()) flags = empty({0}, options.dtype(kBool));
                work.values.push_back(internal::tensor::Access::view(node.mask() ? flags : arena, node.shape,
                    internal::tensor::contiguousStrides(node.shape), offsets[i]));
                work.commands.push_back({node.a, node.b, i, node.op, node.condition, true});
            }
        }
        for (const auto id : requested) work.outputs.push_back(work.values[id]);
        for (std::size_t i = 0; i + 1 < work.commands.size(); ++i)
        {
            auto& command = work.commands[i];
            command.keep = last[command.out] > work.commands[i + 1].out;
        }
#ifdef PLAMATRIX_WITH_CUDA
        if (options.device().is_cuda())
        {
            // Finish every allocation and contiguous snapshot on the producer
            // stream before publishing any pointers to the independent job stream.
            auto& context = *internal::tensor::Access::storage(nodes.front().source).context;
            internal::cuda::DeviceGuard guard(options.device().index());
            const auto producer = internal::cuda::NativeAccess::stream(*context.execution);
            const auto width = internal::tensor::scalarBytes(options.dtype());
            try
            {
                for (std::size_t i = 0; i < nodes.size(); ++i)
                {
                    const auto& src = nodes[i].source;
                    if (!src.defined() || !src.is_contiguous() || !src.numel()) continue;
                    using internal::tensor::Access;
                    const auto* from = static_cast<const unsigned char*>(Access::storage(src).pointer());
                    PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(Access::storage(work.values[i]).pointer(),
                        from + Access::offset(src) * width, src.numel() * width, cudaMemcpyDeviceToDevice, producer));
                }
            }
            catch (...)
            {
                context.execution->synchronize();
                throw;
            }
            context.execution->synchronize();
        }
#endif
        return internal::batch::submit(std::move(work), stream);
    }
} // namespace plamatrix::v1
