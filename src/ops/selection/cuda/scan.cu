#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include "../scan.h"
#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::selection
{
    namespace
    {
        constexpr int THREADS = 256;

        template <typename T>
        __device__ Prefix<T> warpScan(Prefix<T> item, Scan op)
        {
            for (int delta = 1; delta < 32; delta *= 2)
            {
                const Prefix<T> previous{__shfl_up_sync(0xffffffff, item.value, delta),
                                         __shfl_up_sync(0xffffffff, item.index, delta)};
                if (threadIdx.x % 32 >= delta) item = combine(previous, item, op);
            }
            return item;
        }

        // Adjacent threads cover adjacent columns for wide strided scans.
        template <typename T>
        __global__ void columns(const T* x, T* y, Index* ids, Index rows, Index n, Index inner, Scan op)
        {
            for (Index row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += gridDim.x * blockDim.x)
            {
                const Index base = row / inner * inner * n + row % inner;
                Prefix<T> acc{T{}, -1};
                for (Index i = 0; i < n; ++i)
                {
                    const Index pos = base + i * inner;
                    acc = combine(acc, Prefix<T>{x[pos], i}, op);
                    y[pos] = acc.value;
                    if (ids) ids[pos] = acc.index;
                }
            }
        }

        template <typename T>
        __global__ void blocks(const T* x, T* y, Index* ids, Index rows, Index n, Index inner, Scan op)
        {
            __shared__ Prefix<T> totals[THREADS / 32];
            const int warp = threadIdx.x / 32;
            for (Index row = blockIdx.x; row < rows; row += gridDim.x)
            {
                const Index base = row / inner * inner * n + row % inner;
                Prefix<T> carry{T{}, -1};
                for (Index first = 0; first < n; first += THREADS)
                {
                    const Index i = first + threadIdx.x;
                    Prefix<T> item{T{}, -1};
                    if (i < n) item = {x[base + i * inner], i};
                    item = warpScan(item, op);
                    if (threadIdx.x % 32 == 31) totals[warp] = item;
                    __syncthreads();
                    if (warp == 0)
                    {
                        Prefix<T> value{T{}, -1};
                        if (threadIdx.x < THREADS / 32) value = totals[threadIdx.x];
                        value = warpScan(value, op);
                        if (threadIdx.x < THREADS / 32) totals[threadIdx.x] = value;
                    }
                    __syncthreads();
                    if (warp) item = combine(totals[warp - 1], item, op);
                    item = combine(carry, item, op);
                    carry = combine(carry, totals[THREADS / 32 - 1], op);
                    if (i < n)
                    {
                        y[base + i * inner] = item.value;
                        if (ids) ids[base + i * inner] = item.index;
                    }
                    __syncthreads();
                }
            }
        }

        template <typename T>
        void launch(const Tensor& x, Tensor& y, Index* ids, Index n, Index inner, Scan op, cudaStream_t stream)
        {
            const Index rows = x.numel() / n;
            if (inner >= 32 && rows >= 256)
            {
                const auto grid = static_cast<unsigned>(std::min<Index>((rows - 1) / THREADS + 1, 65535));
                columns<<<grid, THREADS, 0, stream>>>(x.data_ptr<T>(), y.data_ptr<T>(), ids, rows, n, inner, op);
            }
            else
            {
                const auto grid = static_cast<unsigned>(std::min<Index>(rows, 65535));
                blocks<<<grid, THREADS, 0, stream>>>(x.data_ptr<T>(), y.data_ptr<T>(), ids, rows, n, inner, op);
            }
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    void scanCuda(const Tensor& x, Tensor& y, Tensor& indices, Index n, Index inner, Scan op)
    {
        ::plamatrix::internal::cuda::DeviceGuard device_guard(x.device().index());
        auto& context = *tensor::Access::storage(x).context->execution;
        const auto stream = cuda::NativeAccess::stream(context);
        Index* ids = indices.defined() ? indices.data_ptr<Index>() : nullptr;
        if (x.dtype() == kFloat32) launch<float>(x, y, ids, n, inner, op, stream);
        else if (x.dtype() == kFloat64) launch<double>(x, y, ids, n, inner, op, stream);
        else launch<Index>(x, y, ids, n, inner, op, stream);
        context.synchronize();
    }
}
