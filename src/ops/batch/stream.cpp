#include "plamatrix/internal/cuda/device_guard.h"
#include <cstring>
#include <mutex>
#include "stream.h"
#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::v1
{
    struct TensorStream::State
    {
        Device device;
        std::mutex mutex;
#ifdef PLAMATRIX_WITH_CUDA
        cudaStream_t stream = nullptr;

        struct Fence final : internal::batch::Completion
        {
            std::shared_ptr<State> owner;
            cudaEvent_t event = nullptr;
            std::function<void()> finish;
            bool recorded = false;

            Fence(std::shared_ptr<State> state, std::function<void()> fn)
                : owner(std::move(state)), finish(std::move(fn))
            {
                PLAMATRIX_CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }

            bool ready() const override
            {
                ::plamatrix::internal::cuda::DeviceGuard device_guard(owner->device.index());
                const auto status = cudaEventQuery(event);
                if (status == cudaErrorNotReady) return false;
                PLAMATRIX_CHECK_CUDA(status);
                return true;
            }

            void wait() override
            {
                ::plamatrix::internal::cuda::DeviceGuard device_guard(owner->device.index());
                if (recorded) PLAMATRIX_CHECK_CUDA(cudaEventSynchronize(event));
                else PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(owner->stream));
                if (recorded && finish) finish();
                finish = {};
            }

            ~Fence() noexcept override
            {
                ::plamatrix::internal::cuda::DeviceGuard device_guard(owner->device.index(), std::nothrow);
                static_cast<void>(cudaEventDestroy(event));
            }
        };

        ~State() noexcept
        {
            if (stream)
            {
                ::plamatrix::internal::cuda::DeviceGuard device_guard(device.index(), std::nothrow);
                static_cast<void>(cudaStreamDestroy(stream));
            }
        }
#endif
    };

    TensorStream::TensorStream(Device device) : _state(std::make_shared<State>())
    {
        if ((!device.is_cuda() && !device.is_cpu()) || !isAvailable(device, kInt64))
            throw std::invalid_argument("TensorStream requires an available CPU or CUDA device");
        _state->device = device;
#ifdef PLAMATRIX_WITH_CUDA
        if (device.is_cuda())
        {
            ::plamatrix::internal::cuda::DeviceGuard device_guard(device.index());
            PLAMATRIX_CHECK_CUDA(cudaStreamCreateWithFlags(&_state->stream, cudaStreamNonBlocking));
        }
#endif
    }

    Device TensorStream::device() const
    {
        if (!_state) throw std::logic_error("Moved-from TensorStream");
        return _state->device;
    }

    TensorBatchJob TensorStream::transfer(const Tensor& input, Device target) const
    {
        const bool upload = input.is_cpu() && target == device();
        const bool download = input.device() == device() && target == Device(kCPU);
        if (!device().is_cuda() || (!upload && !download))
            throw std::invalid_argument("transfer requires CPU and the stream's CUDA device");
#ifdef PLAMATRIX_WITH_CUDA
        using internal::tensor::Access;
        internal::batch::Work work;
        work.outputs.push_back(empty(input.sizes(), input.options().device(target)));
        if (!input.numel()) return internal::batch::Access::make(std::move(work), {});
        auto packed = input.contiguous();
        const auto width = internal::tensor::scalarBytes(input.dtype());
        const auto size = static_cast<std::size_t>(input.numel()) * width;
        const auto* source = static_cast<const unsigned char*>(Access::storage(packed).pointer()) +
                             static_cast<std::size_t>(Access::offset(packed)) * width;
        auto* destination = Access::storage(work.outputs.front()).pointer();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(device().index());
        void* buffer = nullptr;
        PLAMATRIX_CHECK_CUDA(cudaMallocHost(&buffer, size));
        auto staging = std::shared_ptr<void>(buffer, [](void* p) { static_cast<void>(cudaFreeHost(p)); });
        if (upload) std::memcpy(buffer, source, size);
        else work.values.push_back(std::move(packed));
        return internal::batch::StreamAccess::enqueue(*this, std::move(work),
            [=](internal::batch::Work&, cudaStream_t stream)
            {
                if (upload)
                    PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(destination, buffer, size, cudaMemcpyHostToDevice, stream));
                else
                    PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(buffer, source, size, cudaMemcpyDeviceToHost, stream));
            },
            [=] { if (download) std::memcpy(destination, staging.get(), size); });
#else
        throw std::logic_error("CUDA disabled");
#endif
    }
}

#ifdef PLAMATRIX_WITH_CUDA
namespace plamatrix::internal::batch
{
    TensorBatchJob StreamAccess::enqueue(const TensorStream& queue, Work work, const Launch& launch,
                                         std::function<void()> finish)
    {
        if (!queue.device().is_cuda()) throw std::invalid_argument("A CUDA stream is required");
        ::plamatrix::internal::cuda::DeviceGuard device_guard(queue.device().index());
        const auto& state = queue._state;
        auto fence = std::make_shared<TensorStream::State::Fence>(state, std::move(finish));
        std::exception_ptr error;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            try
            {
                launch(work, state->stream);
                PLAMATRIX_CHECK_CUDA(cudaEventRecord(fence->event, state->stream));
                fence->recorded = true;
            }
            catch (...)
            {
                // A failed launch may already have enqueued work. Keep all owners
                // alive until wait() drains the stream, but never publish a partial copy.
                error = std::current_exception();
            }
        }
        return Access::make(std::move(work), std::move(fence), error);
    }
}
#endif
