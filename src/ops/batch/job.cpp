#include <atomic>
#include <mutex>
#include "stream.h"

namespace plamatrix::v1
{
    struct TensorBatchJob::State
    {
        enum class Phase
        {
            Pending,
            CancelRequested,
            Delivered,
            Cancelled,
            Failed
        };
        internal::batch::Work work;
        std::shared_ptr<internal::batch::Completion> completion;
        std::exception_ptr error;
        bool submission_failed = false;
        std::atomic<bool> finished{false};
        std::atomic<Phase> phase{Phase::Pending};
        std::once_flag once;
        void finish() noexcept
        {
            std::call_once(once,
                           [&]
                           {
                               try
                               {
                                   if (completion)
                                       completion->wait();
                               }
                               catch (...)
                               {
                                   if (!error)
                                       error = std::current_exception();
                               }
                               work.values.clear(); // Completion has drained before any submitted resource is recycled.
                               finished.store(true, std::memory_order_release);
                           });
        }
        ~State() noexcept
        {
            finish();
        }
    };
    TensorBatchJob::TensorBatchJob() noexcept = default;
    TensorBatchJob::TensorBatchJob(std::shared_ptr<State> state) : _state(std::move(state))
    {
    }
    TensorBatchJob::~TensorBatchJob() noexcept = default;
    TensorBatchJob::TensorBatchJob(TensorBatchJob&&) noexcept = default;
    TensorBatchJob& TensorBatchJob::operator=(TensorBatchJob&&) noexcept = default;

    bool TensorBatchJob::ready() const
    {
        if (!_state)
            return false;
        return _state->submission_failed || _state->finished.load(std::memory_order_acquire) || !_state->completion ||
               _state->completion->ready();
    }
    bool TensorBatchJob::cancel() noexcept
    {
        if (!_state)
            return false;
        auto expected = State::Phase::Pending;
        return _state->phase.compare_exchange_strong(expected, State::Phase::CancelRequested) ||
               expected == State::Phase::CancelRequested;
    }
    std::vector<Tensor> TensorBatchJob::wait()
    {
        if (!_state)
            throw std::logic_error("Invalid TensorBatchJob");
        _state->finish();
        if (_state->error)
        {
            _state->phase.store(State::Phase::Failed);
            std::rethrow_exception(_state->error);
        }
        auto result = _state->work.outputs;
        auto expected = State::Phase::Pending;
        if (_state->phase.compare_exchange_strong(expected, State::Phase::Delivered) ||
            expected == State::Phase::Delivered)
            return result;
        _state->phase.store(State::Phase::Cancelled);
        throw TensorBatchCancelled();
    }
} // namespace plamatrix::v1

namespace plamatrix::internal::batch
{
    TensorBatchJob Access::make(Work work, std::shared_ptr<Completion> completion, std::exception_ptr error)
    {
        std::shared_ptr<TensorBatchJob::State> state;
        try
        {
            state = std::make_shared<TensorBatchJob::State>();
        }
        catch (...)
        {
            // Allocation can fail after submission. Drain before work's owning tensors unwind.
            try
            {
                if (completion)
                    completion->wait();
            }
            catch (...)
            {
            }
            throw;
        }
        state->work = std::move(work);
        state->completion = std::move(completion);
        state->submission_failed = static_cast<bool>(error);
        state->error = std::move(error);
        return TensorBatchJob(std::move(state));
    }
    TensorBatchJob submit(Work work, const TensorStream* stream)
    {
        std::exception_ptr error;
        try
        {
            const auto device = work.values.front().device();
            if (device.is_cpu()) cpu(work);
#ifdef PLAMATRIX_WITH_CUDA
            else
            {
                const auto queue = stream ? *stream : TensorStream(device);
                return StreamAccess::enqueue(queue, std::move(work), executeCuda);
            }
#else
            else throw std::runtime_error("CUDA execution disabled");
#endif
        }
        catch (...)
        {
            error = std::current_exception();
        }
        return Access::make(std::move(work), {}, error);
    }
} // namespace plamatrix::internal::batch
