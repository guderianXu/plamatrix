#include <algorithm>
#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/batch.h"

namespace plamatrix::internal::batch
{
    namespace
    {
        class CudaCompletion final : public Completion
        {
            std::shared_ptr<ExecutionContext> _execution;
            cudaEvent_t _event = nullptr;
            bool _waited = false;

        public:
            explicit CudaCompletion(int device)
                : _execution(ExecutionContext::createShared({Backend::Cuda, static_cast<std::size_t>(device)}))
            {
                PLAMATRIX_CHECK_CUDA(cudaEventCreateWithFlags(&_event, cudaEventDisableTiming));
            }
            cudaStream_t stream()
            {
                return internal::cuda::NativeAccess::stream(*_execution);
            }
            void record()
            {
                PLAMATRIX_CHECK_CUDA(cudaEventRecord(_event, stream()));
            }
            bool ready() const override
            {
                PLAMATRIX_CHECK_CUDA(cudaSetDevice(static_cast<int>(_execution->device().index)));
                const auto status = cudaEventQuery(_event);
                if (status == cudaErrorNotReady)
                    return false;
                PLAMATRIX_CHECK_CUDA(status);
                return true;
            }
            void wait() override
            {
                PLAMATRIX_CHECK_CUDA(cudaSetDevice(static_cast<int>(_execution->device().index)));
                _execution->synchronize();
                _waited = true;
            }
            ~CudaCompletion() noexcept override
            {
                try
                {
                    if (!_waited)
                        wait();
                }
                catch (...)
                {
                } // Teardown cannot throw after a device/runtime failure.
                try
                {
                    PLAMATRIX_CHECK_CUDA(cudaSetDevice(static_cast<int>(_execution->device().index)));
                    PLAMATRIX_CHECK_CUDA(cudaEventDestroy(_event));
                }
                catch (...)
                {
                }
            }
        };
        template <typename T>
        __global__ void binary(const T* a, const T* b, T* out, Index n, Index sa, Index sb, bool multiply)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
                 i += static_cast<Index>(gridDim.x) * blockDim.x)
                out[i] = multiply ? a[i * sa] * b[i * sb] : a[i * sa] + b[i * sb];
        }
        template <typename T> void execute(Work& work, cudaStream_t stream)
        {
            for (const auto& command : work.commands)
            {
                const auto& a = work.values[command.a];
                const auto& b = work.values[command.b];
                auto& out = work.values[command.out];
                if (out.numel() == 0)
                    continue;
                const auto groups = static_cast<unsigned>(std::min<Index>((out.numel() - 1) / 256 + 1, 65535));
                binary<<<groups, 256, 0, stream>>>(a.data_ptr<T>(),
                                                   b.data_ptr<T>(),
                                                   out.data_ptr<T>(),
                                                   out.numel(),
                                                   a.numel() == 1 ? 0 : 1,
                                                   b.numel() == 1 ? 0 : 1,
                                                   command.multiply);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
        }
    } // namespace
    std::shared_ptr<Completion> cuda(Work& work)
    {
        auto completion = std::make_shared<CudaCompletion>(work.values.front().device().index());
        // On a partial launch/record failure, the local completion drains before work's buffers unwind.
        if (work.values.front().dtype() == kFloat32)
            execute<float>(work, completion->stream());
        else
            execute<double>(work, completion->stream());
        completion->record();
        return completion;
    }
} // namespace plamatrix::internal::batch
