#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        template <typename T>
        __global__ void checkRange(const T* input, Index count, Index width, Index pitch, Index step,
                                   double lower, double upper, int* invalid)
        {
            bool bad = false;
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                 i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const Index offset = pitch == width && step == 1 ? i : (i / width) * pitch + (i % width) * step;
                const double x = input[offset];
                if (!(x >= lower && x <= upper))
                {
                    bad = true;
                    break;
                }
            }
            if (__syncthreads_or(bad) && threadIdx.x == 0) atomicExch(invalid, 1);
        }

        template <typename T>
        void launch(const Tensor& x, double lower, double upper, int* invalid, cudaStream_t stream)
        {
            constexpr int THREADS = 256;
            const auto blocks = static_cast<unsigned>(std::min<Index>((x.numel() - 1) / THREADS + 1, 4096));
            checkRange<<<blocks, THREADS, 0, stream>>>(x.data_ptr<T>(), x.numel(), x.size(1), x.stride(0),
                                                       x.stride(1), lower, upper, invalid);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    bool rangeCuda(const Tensor& input, double lower, double upper)
    {
        ::plamatrix::internal::cuda::DeviceGuard device_guard(input.device().index());
        auto& context = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(context);
        auto flag = empty({}, input.options().dtype(kInt32));
        auto* invalid = flag.data_ptr<std::int32_t>();
        int result = 0;
        PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
        if (input.dtype() == kFloat32) launch<float>(input, lower, upper, invalid, stream);
        else launch<double>(input, lower, upper, invalid, stream);
        PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(&result, invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
        context.synchronize();
        return result == 0;
    }
}
