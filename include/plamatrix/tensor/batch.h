#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::internal::batch
{
    struct Access;
    enum class Operation;
}

namespace plamatrix::v1
{
    class TensorBatch;
    class TensorStream;

    /// Opaque graph value; cannot expose an unfinished Tensor or be used in another batch.
    class TensorBatchValue
    {
        friend class TensorBatch;
        std::weak_ptr<const void> _owner;
        std::size_t _index = 0;
        TensorBatchValue(std::shared_ptr<const void> owner, std::size_t index) : _owner(std::move(owner)), _index(index)
        {
        }

    public:
        TensorBatchValue() = default;
    };

    /// Logical cancellation: submitted device work is drained, then results are discarded.
    class PLAMATRIX_API TensorBatchCancelled : public std::runtime_error
    {
    public:
        TensorBatchCancelled() : std::runtime_error("Tensor batch cancelled")
        {
        }
    };

    /// Move-only completion owner. Destruction waits without throwing; call wait() to observe errors.
    class PLAMATRIX_API TensorBatchJob
    {
        friend struct internal::batch::Access;
        struct State;
        std::shared_ptr<State> _state;
        explicit TensorBatchJob(std::shared_ptr<State> state);

    public:
        TensorBatchJob() noexcept;
        ~TensorBatchJob() noexcept;
        TensorBatchJob(TensorBatchJob&&) noexcept;
        TensorBatchJob& operator=(TensorBatchJob&&) noexcept;
        TensorBatchJob(const TensorBatchJob&) = delete;
        TensorBatchJob& operator=(const TensorBatchJob&) = delete;
        /// Poll completion; CUDA query errors may throw. No result access is granted by this method.
        bool ready() const;
        /// Request cancellation before result delivery; thread-safe against wait(), never preempts a kernel.
        bool cancel() noexcept;
        /// Wait and return outputs in requested order; repeats return the same completed values.
        /// Rethrows execution failures (before cancellation), or TensorBatchCancelled. Invalid jobs throw logic_error.
        std::vector<Tensor> wait();
    };

    /// Bounded, reusable Float32/Float64 arithmetic and selection graph for CPU/CUDA. Builder methods are not thread-safe.
    /// Only equal-shape or whole-tensor scalar operands are supported; no in-place writes or dtype promotion.
    class PLAMATRIX_API TensorBatch
    {
        struct Impl;
        std::unique_ptr<Impl> _impl;
        std::size_t check(const TensorBatchValue& value) const;
        using Operation = internal::batch::Operation;
        TensorBatchValue append(TensorBatchValue a, TensorBatchValue b, Operation op,
                                TensorBatchValue condition = {});
        TensorBatchJob submitImpl(const std::vector<TensorBatchValue>& outputs, const TensorStream* stream) const;

    public:
        /// Budget includes input snapshots and all intermediate/output elements; at most 64 commands.
        explicit TensorBatch(std::size_t max_owned_bytes = 64 * 1024 * 1024);
        ~TensorBatch();
        TensorBatch(TensorBatch&&) noexcept;
        TensorBatch& operator=(TensorBatch&&) noexcept;
        TensorBatch(const TensorBatch&) = delete;
        TensorBatch& operator=(const TensorBatch&) = delete;
        /// Retain an input handle; submit snapshots its current values. Unsupported dtype/device throws
        /// invalid_argument.
        TensorBatchValue input(const Tensor& tensor);
        /// Append addition; foreign tokens or incompatible non-scalar shapes throw invalid_argument.
        TensorBatchValue add(TensorBatchValue a, TensorBatchValue b);
        /// Append a minus b with the same restrictions as add().
        TensorBatchValue sub(TensorBatchValue a, TensorBatchValue b);
        /// Append multiplication with the same restrictions as add().
        TensorBatchValue mul(TensorBatchValue a, TensorBatchValue b);
        /// Compare numeric values. The resulting Bool mask may be requested or passed to where().
        TensorBatchValue lt(TensorBatchValue a, TensorBatchValue b);
        TensorBatchValue ne(TensorBatchValue a, TensorBatchValue b);
        /// Select numeric values using a comparison mask. All three operands support scalar broadcast.
        TensorBatchValue where(TensorBatchValue condition, TensorBatchValue a, TensorBatchValue b);
        /// Validate and synchronously snapshot inputs, then submit. Inputs may be changed after this returns.
        /// CUDA uses a private stream and one arena per output dtype; CPU completes during submit. Outputs appear only on wait().
        /// Shapes/devices/types/tokens/budget errors throw before submission. Launch errors are delivered by wait().
        TensorBatchJob submit(const std::vector<TensorBatchValue>& outputs) const;
        /// Submit to a reusable queue on the same device. Each job has its own completion boundary.
        TensorBatchJob submit(const std::vector<TensorBatchValue>& outputs, const TensorStream& stream) const;
    };
} // namespace plamatrix::v1
