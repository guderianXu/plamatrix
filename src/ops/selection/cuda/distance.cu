#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../distance.h"
#include "plamatrix/internal/ops/reduction.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal::distance
{
    namespace
    {
        constexpr int TILE = 16;
        constexpr int CHUNK = 1024;
        constexpr int THREADS = 256;

        template <typename T>
        __global__ void countBits(const T* x, Index* result, Index count)
        {
            for (Index i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
                result[i] = __popcll(static_cast<unsigned long long>(x[i]));
        }

        template <typename T>
        __device__ T square(T x)
        {
            if constexpr (std::is_same_v<T, float>) return __fmul_rn(x, x);
            else return __dmul_rn(x, x);
        }

        // A warp reduces one pair. Use direct differences and preserve the previous
        // 32-element summation tree for 128-component SIFT descriptors.
        template <typename T, typename R>
        __device__ R distanceWarp(const T* a, const T* b, Index width, DistanceMetric metric)
        {
            const int lane = threadIdx.x % 32;
            R total = 0;
            if constexpr (std::is_integral_v<T>)
            {
                for (Index j = lane; j < width; j += 32)
                    total += __popcll(static_cast<unsigned long long>(a[j] ^ b[j]));
                for (int delta = 16; delta; delta /= 2)
                    total += __shfl_down_sync(0xffffffff, total, delta);
            }
            else
            {
                for (Index start = 0; start < width; start += 32)
                {
                    const Index j = start + lane;
                    R part = j < width ? square(a[j] - b[j]) : R(0);
                    for (int delta = 1; delta < 32; delta *= 2)
                        part += __shfl_down_sync(0xffffffff, part, delta);
                    total += part;
                }
                if (metric == DistanceMetric::L2) total = sqrt(total);
            }
            return total;
        }

        template <typename T, typename R>
        __global__ void matrix(const T* a, const T* b, R* out, Index count, Index n,
                               Index width, DistanceMetric metric)
        {
            for (Index pos = blockIdx.x * (THREADS / 32) + threadIdx.x / 32; pos < count;
                 pos += gridDim.x * (THREADS / 32))
            {
                const R d = distanceWarp<T, R>(a + pos / n * width, b + pos % n * width, width, metric);
                if (threadIdx.x % 32 == 0) out[pos] = d;
            }
        }

        // A single shared tile serves both directions. Only the two best keys
        // per row and column leave the block, never the M*N distance matrix.
        template <typename T, typename R>
        __global__ void tiles(const T* q, const T* t, Index width, DistanceMetric metric,
                              int rows, int cols, Index qb, Index tb, Best<R>* f, Best<R>* r)
        {
            __shared__ R d[TILE][TILE + 1];
            const int baseQ = blockIdx.y * TILE, baseT = blockIdx.x * TILE;
            for (int p = threadIdx.x / 32; p < TILE * TILE; p += THREADS / 32)
            {
                const int i = p / TILE, j = p % TILE;
                if (baseQ + i < rows && baseT + j < cols)
                {
                    const R value = distanceWarp<T, R>(q + (qb + baseQ + i) * width,
                                                       t + (tb + baseT + j) * width, width, metric);
                    if (threadIdx.x % 32 == 0) d[i][j] = value;
                }
            }
            __syncthreads();
            const int lane = threadIdx.x % TILE;
            if (threadIdx.x < TILE && baseQ + lane < rows)
            {
                auto best = Best<R>::empty();
                for (int j = 0; j < TILE && baseT + j < cols; ++j)
                    best.insert({d[lane][j], tb + baseT + j});
                f[blockIdx.x * rows + baseQ + lane] = best;
            }
            if (r && threadIdx.x >= TILE && threadIdx.x < 2 * TILE && baseT + lane < cols)
            {
                auto best = Best<R>::empty();
                for (int i = 0; i < TILE && baseQ + i < rows; ++i)
                    best.insert({d[i][lane], qb + baseQ + i});
                r[blockIdx.y * cols + baseT + lane] = best;
            }
        }

        template <typename R>
        __global__ void combineTiles(const Best<R>* partial, int count, int rows, bool first, R* out, Index* ids)
        {
            const int row = blockIdx.x * blockDim.x + threadIdx.x;
            if (row >= rows) return;
            const int pos = row * 2;
            auto best = Best<R>::empty();
            if (!first) best = {{out[pos], ids[pos]}, {out[pos + 1], ids[pos + 1]}};
            for (int i = 0; i < count; ++i)
            {
                const auto item = partial[i * rows + row];
                best.insert(item.a);
                best.insert(item.b);
            }
            out[pos] = best.a.value;
            out[pos + 1] = best.b.value;
            ids[pos] = best.a.id;
            ids[pos + 1] = best.b.id;
        }

        template <typename T>
        void run(batch::Work& work, cudaStream_t stream, DistanceMetric metric, bool nearest)
        {
            using R = std::conditional_t<std::is_integral_v<T>, Index, T>;
            const auto& a = work.values[0];
            const auto& b = work.values[1];
            const auto m = a.size(0), n = b.size(0), width = a.size(1);
            const auto* q = a.data_ptr<T>();
            const auto* t = b.data_ptr<T>();
            if (!nearest)
            {
                const Index count = work.outputs[0].numel();
                if (!count) return;
                const auto groups = static_cast<unsigned>(std::min<Index>((count - 1) / (THREADS / 32) + 1, 65535));
                matrix<<<groups, THREADS, 0, stream>>>(q, t, work.outputs[0].data_ptr<R>(), count, n, width, metric);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                return;
            }
            const bool reverse = work.outputs.size() == 4;
            const auto merge = [&](int slot, Index start, int length, Best<R>* data, int count, bool first)
            {
                combineTiles<<<(length + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
                    data, count, length, first, work.outputs[slot].data_ptr<R>() + 2 * start,
                    work.outputs[slot + 1].data_ptr<Index>() + 2 * start);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            };
            if (!m || !n)
            {
                const auto rows = n && reverse ? n : m;
                for (Index i = 0; i < rows; i += CHUNK)
                    merge(m ? 0 : 2, i, static_cast<int>(std::min<Index>(rows - i, CHUNK)), nullptr, 0, true);
                return;
            }
            const auto height = std::min<Index>(m, CHUNK), length = std::min<Index>(n, CHUNK);
            const auto forward = height * ((length + TILE - 1) / TILE);
            const auto backward = reverse ? length * ((height + TILE - 1) / TILE) : 0;
            ReductionWorkspace workspace;
            workspace.reserveBytesAsync((forward + backward) * sizeof(Best<R>), stream);
            auto* f = static_cast<Best<R>*>(workspace.data());
            auto* r = reverse ? f + forward : nullptr;
            for (Index qb = 0; qb < m; qb += CHUNK)
            {
                const int rows = static_cast<int>(std::min<Index>(m - qb, CHUNK));
                for (Index tb = 0; tb < n; tb += CHUNK)
                {
                    const int cols = static_cast<int>(std::min<Index>(n - tb, CHUNK));
                    const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
                    tiles<<<grid, THREADS, 0, stream>>>(q, t, width, metric, rows, cols, qb, tb, f, r);
                    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                    merge(0, qb, rows, f, grid.x, tb == 0);
                    if (reverse) merge(2, tb, cols, r, grid.y, qb == 0);
                }
            }
            workspace.closeAsyncAllocation();
        }
    }

    void launch(batch::Work& work, cudaStream_t stream, DistanceMetric metric, bool nearest)
    {
        switch (work.values[0].dtype())
        {
        case kFloat32: return run<float>(work, stream, metric, nearest);
        case kFloat64: return run<double>(work, stream, metric, nearest);
        case kUInt8: return run<std::uint8_t>(work, stream, metric, nearest);
        case kUInt16: return run<std::uint16_t>(work, stream, metric, nearest);
        case kInt64: return run<Index>(work, stream, metric, nearest);
        default: throw std::invalid_argument("Unsupported distance dtype");
        }
    }

    void bits(batch::Work& work, cudaStream_t stream)
    {
        const auto& x = work.values.front();
        auto* out = work.outputs.front().data_ptr<Index>();
        const auto groups = static_cast<unsigned>(std::min<Index>((x.numel() - 1) / THREADS + 1, 65535));
        if (x.dtype() == kUInt8)
            countBits<<<groups, THREADS, 0, stream>>>(x.data_ptr<std::uint8_t>(), out, x.numel());
        else if (x.dtype() == kUInt16)
            countBits<<<groups, THREADS, 0, stream>>>(x.data_ptr<std::uint16_t>(), out, x.numel());
        else countBits<<<groups, THREADS, 0, stream>>>(x.data_ptr<Index>(), out, x.numel());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
    }
}
