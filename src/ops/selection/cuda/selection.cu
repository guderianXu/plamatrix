#include <algorithm>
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

        template <typename Scalar>
        __global__ void selectGeneral(const Scalar* input, Scalar* values, Index* indices,
                                      TopkShape p, bool largest)
        {
            for (Index lane = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 lane < p.lanes; lane += static_cast<Index>(blockDim.x) * gridDim.x)
            {
                const auto start = (lane / p.inner) * p.axis * p.inner + lane % p.inner;
                Scalar previous{};
                Index previous_index = -1;
                for (Index rank = 0; rank < p.k; ++rank)
                {
                    Scalar best{};
                    Index best_index = -1;
                    for (Index j = 0; j < p.axis; ++j)
                    {
                        const auto candidate = input[start + j * p.inner];
                        if (rank > 0 && !better(previous, previous_index, candidate, j, largest)) continue;
                        if (better(candidate, j, best, best_index, largest))
                        {
                            best = candidate; best_index = j;
                        }
                    }
                    const auto out = (lane / p.inner) * p.k * p.inner + rank * p.inner + lane % p.inner;
                    values[out] = best; indices[out] = best_index;
                    previous = best; previous_index = best_index;
                }
            }
        }

        template <typename Scalar>
        void compute(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                     TopkShape p, bool largest)
        {
            PLAMATRIX_CHECK_CUDA(cudaSetDevice(static_cast<int>(input.context->execution->device().index)));
            const auto stream = cuda::NativeAccess::stream(*input.context->execution);
            const auto* x = static_cast<const Scalar*>(input.pointer());
            auto* y = static_cast<Scalar*>(values.pointer());
            auto* idx = static_cast<Index*>(indices.pointer());
            if (p.k <= 2)
                topTwo<<<static_cast<unsigned int>(std::min<Index>(p.lanes, 65535)), 64, 0, stream>>>
                    (x, y, idx, p, largest);
            else
                selectGeneral<<<static_cast<unsigned int>(std::min<Index>((p.lanes - 1) / 64 + 1, 65535)),
                                64, 0, stream>>>(x, y, idx, p, largest);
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
