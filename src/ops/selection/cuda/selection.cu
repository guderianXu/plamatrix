#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include "plamatrix/internal/ops/reduction.h"
#include <cmath>
#include <type_traits>

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/selection.h"

namespace plamatrix::internal::selection
{
    namespace
    {
        template <typename Scalar>
        __device__ bool better(Scalar a, Index ia, Scalar b, Index ib, bool largest)
        {
            if (ia < 0) return false;
            if (ib < 0) return true;
            if constexpr (std::is_floating_point_v<Scalar>)
            {
                const bool an = isnan(a), bn = isnan(b);
                if (an != bn) return largest ? an : bn;
                if (an) return ia < ib;
            }
            if (a == b) return ia < ib;
            return largest ? a > b : a < b;
        }

        template <typename Scalar>
        __device__ void insert(Scalar value, Index index, Scalar& first, Index& i1,
                               Scalar& second, Index& i2, bool largest)
        {
            if (better(value, index, first, i1, largest))
            {
                second = first; i2 = i1; first = value; i1 = index;
            }
            else if (better(value, index, second, i2, largest))
            {
                second = value; i2 = index;
            }
        }

        template <typename Scalar>
        __global__ void topTwo(const Scalar* input, Scalar* values, Index* indices, TopkShape p, bool largest)
        {
            __shared__ Scalar first[64], second[64];
            __shared__ Index i1[64], i2[64];
            const auto tid = threadIdx.x;
            for (Index lane = blockIdx.x; lane < p.lanes; lane += gridDim.x)
            {
                Scalar a{}, b{};
                Index ia = -1, ib = -1;
                const auto start = (lane / p.inner) * p.axis * p.inner + lane % p.inner;
                for (Index j = tid; j < p.axis; j += 64)
                    insert(input[start + j * p.inner], j, a, ia, b, ib, largest);
                first[tid] = a; second[tid] = b; i1[tid] = ia; i2[tid] = ib;
                __syncthreads();
                for (unsigned int step = 32; step > 0; step /= 2)
                {
                    if (tid < step)
                    {
                        insert(first[tid + step], i1[tid + step], a, ia, b, ib, largest);
                        insert(second[tid + step], i2[tid + step], a, ia, b, ib, largest);
                        first[tid] = a; second[tid] = b; i1[tid] = ia; i2[tid] = ib;
                    }
                    __syncthreads();
                }
                if (tid == 0)
                {
                    const auto out = (lane / p.inner) * p.k * p.inner + lane % p.inner;
                    values[out] = a; indices[out] = ia;
                    if (p.k == 2)
                    {
                        values[out + p.inner] = b; indices[out + p.inner] = ib;
                    }
                }
                __syncthreads();
            }
        }

        // One warp per row for the 3..16 nearest neighbours. The preceding winner
        // is a strict bound in the (value, source index) order, also for equal keys.
        template <typename T>
        __global__ void warpSelect(const T* x, T* y, Index* ids, TopkShape p, bool largest)
        {
            const int tid = threadIdx.x % 32;
            for (Index row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
                 row < p.lanes; row += gridDim.x * (blockDim.x / 32))
            {
                const Index base = (row / p.inner) * p.axis * p.inner + row % p.inner;
                T previous{};
                Index last = -1;
                for (Index rank = 0; rank < p.k; ++rank)
                {
                    T value{};
                    Index id = -1;
                    for (Index j = tid; j < p.axis; j += 32)
                    {
                        const T v = x[base + j * p.inner];
                        if (rank && !better(previous, last, v, j, largest)) continue;
                        if (better(v, j, value, id, largest))
                        {
                            value = v;
                            id = j;
                        }
                    }
                    for (int step = 16; step; step /= 2)
                    {
                        const T peer = __shfl_down_sync(0xffffffff, value, step);
                        const Index other = __shfl_down_sync(0xffffffff, id, step);
                        if (better(peer, other, value, id, largest))
                        {
                            value = peer;
                            id = other;
                        }
                    }
                    previous = __shfl_sync(0xffffffff, value, 0);
                    last = __shfl_sync(0xffffffff, id, 0);
                    if (tid == 0)
                    {
                        const Index out = ((row / p.inner) * p.k + rank) * p.inner + row % p.inner;
                        y[out] = previous;
                        ids[out] = last;
                    }
                }
            }
        }

        constexpr int TILE = 1024;

        // Sort a power-of-two tile in shared memory. A negative id marks padding.
        // Short rows write directly to the destination, with no global sort scratch.
        template <typename T>
        __global__ void sortTiles(const T* x, T* y, Index* ids, Index* permutation,
                                  TopkShape p, Index tiles, bool largest)
        {
            __shared__ T keys[TILE];
            __shared__ Index order[TILE];
            const int width = blockDim.x * 2;
            for (Index task = blockIdx.x; task < tiles * p.lanes; task += gridDim.x)
            {
                const Index row = task / tiles;
                const Index first = (task % tiles) * width;
                const Index base = row / p.inner * p.axis * p.inner + row % p.inner;
                for (int i = threadIdx.x; i < width; i += blockDim.x)
                {
                    const Index j = first + i;
                    order[i] = j < p.axis ? j : -1;
                    keys[i] = j < p.axis ? x[base + j * p.inner] : T{};
                }
                __syncthreads();
                for (int size = 2; size <= width; size *= 2)
                {
                    for (int step = size / 2; step; step /= 2)
                    {
                        const int a = (threadIdx.x / step) * 2 * step + threadIdx.x % step;
                        const int b = a + step;
                        const T left = keys[a], right = keys[b];
                        const Index i = order[a], j = order[b];
                        if (better(right, j, left, i, largest) != ((a & size) != 0))
                        {
                            keys[a] = right;
                            keys[b] = left;
                            order[a] = j;
                            order[b] = i;
                        }
                        __syncthreads();
                    }
                }
                for (int i = threadIdx.x; i < width; i += blockDim.x)
                {
                    if (permutation)
                    {
                        if (first + i < p.axis) permutation[row * p.axis + first + i] = order[i];
                    }
                    else if (i >= p.first && i - p.first < p.k)
                    {
                        const Index out = (row / p.inner * p.k + i - p.first) * p.inner + row % p.inner;
                        y[out] = keys[i];
                        ids[out] = order[i];
                    }
                }
                __syncthreads();
            }
        }

        // Binary-search the opposite run. The original axis index breaks all ties,
        // so every thread has a unique destination even for NaNs and signed zeros.
        template <typename T>
        __global__ void mergeRuns(const T* x, const Index* source, Index* dest, T* y, Index* ids,
                                  TopkShape p, Index width, bool largest)
        {
            for (Index pos = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 pos < p.lanes * p.axis; pos += gridDim.x * blockDim.x)
            {
                const Index row = pos / p.axis, col = pos % p.axis;
                const Index base = row / p.inner * p.axis * p.inner + row % p.inner;
                const Index j = source[pos];
                const T v = x[base + j * p.inner];
                const Index peer = ((col / width) ^ Index(1)) * width;
                Index lo = peer, hi = (p.axis - peer < width ? p.axis : peer + width);
                while (lo < hi)
                {
                    const Index mid = lo + (hi - lo) / 2;
                    const Index other = source[row * p.axis + mid];
                    if (better(x[base + other * p.inner], other, v, j, largest)) lo = mid + 1;
                    else hi = mid;
                }
                const Index rank = col / (width * 2) * (width * 2) + col % width + (lo - peer);
                if (dest) dest[row * p.axis + rank] = j;
                else if (rank >= p.first && rank - p.first < p.k)
                {
                    const Index out = (row / p.inner * p.k + rank - p.first) * p.inner + row % p.inner;
                    y[out] = v;
                    ids[out] = j;
                }
            }
        }

        template <typename T>
        void sortedSelection(const T* x, T* y, Index* ids, TopkShape p, bool largest, cudaStream_t stream)
        {
            int width = 32;
            while (width < p.axis && width < TILE) width *= 2;
            const Index tiles = (p.axis - 1) / width + 1;
            const Index count = p.lanes * p.axis;
            ReductionWorkspace workspace;
            Index* order = nullptr;
            Index* scratch = nullptr;
            if (tiles > 1)
            {
                const auto buffers = tiles > 2 ? 2u : 1u;
                if (static_cast<std::uint64_t>(count) > SIZE_MAX / sizeof(Index) / buffers)
                    throw std::overflow_error("Tensor sort workspace exceeds addressable memory");
                workspace.reserveBytesAsync(static_cast<std::size_t>(count) * sizeof(Index) * buffers, stream);
                order = static_cast<Index*>(workspace.data());
                if (buffers > 1) scratch = order + count;
            }
            const auto blocks = static_cast<unsigned>(std::min<Index>(tiles * p.lanes, 65535));
            sortTiles<<<blocks, width / 2, 0, stream>>>(x, y, ids, order, p, tiles, largest);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            for (Index run = width; run < p.axis; run *= 2)
            {
                const bool last = run >= p.axis - run;
                const auto groups = static_cast<unsigned>(std::min<Index>((count - 1) / 256 + 1, 65535));
                mergeRuns<<<groups, 256, 0, stream>>>(x, order, last ? nullptr : scratch, y, ids, p, run, largest);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                if (last) break;
                std::swap(order, scratch);
            }
            if (order) workspace.closeAsyncAllocation();
        }

        template <typename Scalar>
        void compute(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                     TopkShape p, bool largest)
        {
            ::plamatrix::internal::cuda::DeviceGuard device_guard(static_cast<int>(input.context->execution->device().index));
            const auto stream = cuda::NativeAccess::stream(*input.context->execution);
            const auto* x = static_cast<const Scalar*>(input.pointer()) + p.offset;
            auto* y = static_cast<Scalar*>(values.pointer());
            auto* idx = static_cast<Index*>(indices.pointer());
            if (p.k <= 2 && p.first == 0)
                topTwo<<<static_cast<unsigned int>(std::min<Index>(p.lanes, 65535)), 64, 0, stream>>>
                    (x, y, idx, p, largest);
            // A single tile is cheaper than repeated scans for medium k. Long
            // rows still use a warp for small k to avoid full-size scratch buffers.
            else if (p.k <= 16 && !p.first && (p.k <= 4 || p.axis > TILE || p.axis <= 32))
            {
                const auto blocks = static_cast<unsigned>(std::min<Index>((p.lanes - 1) / 4 + 1, 65535));
                warpSelect<<<blocks, 128, 0, stream>>>(x, y, idx, p, largest);
            }
            else
                sortedSelection(x, y, idx, p, largest, stream);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            input.context->execution->synchronize();
        }
    }

    void topkCuda(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                  TopkShape shape, bool largest)
    {
        if (input.dtype == kInt64) return compute<Index>(input, values, indices, shape, largest);
#ifdef PLAMATRIX_USE_FLOAT
        if (input.dtype == kFloat32) return compute<float>(input, values, indices, shape, largest);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (input.dtype == kFloat64) return compute<double>(input, values, indices, shape, largest);
#endif
        throw std::invalid_argument("topk CUDA dtype disabled in this build");
    }
}
