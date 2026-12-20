#pragma once

#include <algorithm>

#include "../elementwise/algorithm.h"

namespace plamatrix::internal::tensorops::scatter_detail
{
    template <typename Key>
    __device__ unsigned matching(Key index)
    {
    #if __CUDA_ARCH__ >= 700
        return __match_any_sync(0xffffffffu, index);
    #else
        unsigned remaining = 0xffffffffu, result = 0;
        while (remaining)
        {
            const auto key = __shfl_sync(0xffffffffu, index, __ffs(remaining) - 1);
            const auto members = __ballot_sync(0xffffffffu, index == key);
            if (index == key) result = members;
            remaining &= ~members;
        }
        return result;
    #endif
    }

    inline bool denseRows(const Tensor& source, const Tensor& index, const Tensor& output, Index axis)
    {
        if (axis != output.dim() - 1 || !source.is_contiguous() || !index.is_contiguous() || !output.is_contiguous())
            return false;
        for (Index d = 0; d < axis; ++d)
            if (source.size(d) != output.size(d) || index.size(d) != output.size(d)) return false;
        return true;
    }

    inline bool denseRows(const Task& t)
    {
        return denseRows(t.a, t.b, t.out, t.parameters.args[0]);
    }

    template <typename T, bool Checked, bool Guarded = false, bool Dense = false>
    __global__ void histogram(const T* input, const Index* indices, const T* initial, T* output,
                              const Index* m, Index axis, Index bins, Index length, Index lanes,
                              int* invalid, int* mapped_status, Index source_row, int invalid_value = 1)
    {
        // The preceding validation kernel has finished on this stream before any destination write.
        if constexpr (Guarded)
            if (*invalid == invalid_value) return;
        constexpr unsigned MASK = 0xffffffffu;
        __shared__ T values[4][256];
        __shared__ int block_invalid;
        if constexpr (Checked)
        {
            if (threadIdx.x == 0) block_invalid = 0;
            __syncthreads();
        }
        const auto warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        for (Index group = static_cast<Index>(blockIdx.x) * 4 + warp;
             group < lanes; group += static_cast<Index>(gridDim.x) * 4)
        {
            Index ao = 0, bo = 0, co = 0, target = 0;
            Index a_stride = 1, b_stride = 1, c_stride = 1, out_stride = 1;
            bool active = true;
            if constexpr (Dense)
            {
                ao = group * source_row;
                bo = group * length;
                co = target = group * bins;
            }
            else
            {
                const auto rank = m[0];
                Index remainder = group;
                for (Index d = rank; d-- > 0;)
                {
                    if (d == axis) continue;
                    const auto pos = remainder % m[1 + d];
                    remainder /= m[1 + d];
                    ao += pos * m[1 + rank + d];
                    bo += pos * m[1 + 2 * rank + d];
                    co += pos * m[1 + 3 * rank + d];
                    target += pos * m[1 + 4 * rank + d];
                    active = active && pos < m[5 * rank + 5 + d];
                }
                a_stride = m[1 + rank + axis];
                b_stride = m[1 + 2 * rank + axis];
                c_stride = m[1 + 3 * rank + axis];
                out_stride = m[1 + 4 * rank + axis];
            }
            for (Index bin = lane; bin < bins; bin += 32)
                values[warp][bin] = initial[co + bin * c_stride];
            __syncwarp(MASK);
            if (active)
            {
                // Equal-index subgroups visit the original source lanes in ascending order.
                // Aggregate into the running bin, rather than adding a pre-reduced tile sum,
                // so floating-point source order is identical to the serial implementation.
                for (Index start = 0; start < length;)
                {
                    const auto valid = static_cast<Index>(lane) < length - start;
                    const auto j = valid ? start + lane : start;
                    // Guarded inputs were checked in full before this kernel: keys fit in [0, 255].
                    // Keep full-width checks on the staged path before narrowing is ever permitted.
                    using Key = std::conditional_t<Guarded, int, Index>;
                    auto bin = valid ? static_cast<Key>(indices[bo + j * b_stride]) : Key(-1);
                    if constexpr (Checked)
                    {
                        if (valid && static_cast<std::uint64_t>(bin) >= static_cast<std::uint64_t>(bins))
                        {
                            atomicExch(&block_invalid, 1);
                            bin = -1; // Never address the shared histogram through an invalid index.
                        }
                    }
                    const T value = valid ? input[ao + j * a_stride] : T(0);
                    const auto members = matching(bin);
                    if (bin >= 0)
                    {
                        T accumulated = values[warp][bin];
                        for (auto remaining = members; remaining; remaining &= remaining - 1)
                        {
                            const T term = static_cast<T>(__shfl_sync(members, value, __ffs(remaining) - 1));
                            accumulated = addValue(accumulated, term);
                        }
                        if (lane == static_cast<unsigned>(__ffs(members) - 1)) values[warp][bin] = accumulated;
                    }
                    __syncwarp(MASK);
                    if (length - start <= 32) break;
                    start += 32;
                }
            }
            for (Index bin = lane; bin < bins; bin += 32)
                output[target + bin * out_stride] = values[warp][bin];
            __syncwarp(MASK);
        }
        if constexpr (Checked)
        {
            __syncthreads();
            if (threadIdx.x == 0 && block_invalid)
            {
                // Device atomics gate the later commit kernel. Host slots have one writer per block.
                atomicExch(invalid, 1);
                if (mapped_status)
                {
                    mapped_status[blockIdx.x] = 1;
                    __threadfence_system();
                }
            }
        }
    }

    template <typename T, bool Guarded = false>
    void scatter(Task& t, const Index* metadata, cudaStream_t stream, int* invalid = nullptr, int invalid_value = 1)
    {
        const auto axis = t.parameters.args[0], bins = t.out.size(axis);
        const auto lanes = t.out.numel() / bins;
        const auto groups = static_cast<unsigned>(std::min<Index>((lanes - 1) / 4 + 1, 65535));
        if (Guarded && denseRows(t))
            histogram<T, false, Guarded, true><<<groups, 128, 0, stream>>>(t.a.data_ptr<T>(), t.b.data_ptr<Index>(),
                t.c.data_ptr<T>(), t.out.data_ptr<T>(), nullptr, axis, bins,
                t.parameters.args[1], lanes, invalid, nullptr, t.a.size(axis), invalid_value);
        else
            histogram<T, false, Guarded><<<groups, 128, 0, stream>>>(t.a.data_ptr<T>(), t.b.data_ptr<Index>(),
                t.c.data_ptr<T>(), t.out.data_ptr<T>(), metadata, axis, bins,
                t.parameters.args[1], lanes, invalid, nullptr, 0, invalid_value);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
    }

    template <typename T>
    __global__ void commit(const T* result, T* destination, const Index* m, Index count,
                           const int* invalid, bool contiguous)
    {
        // All histogram blocks finish before this kernel starts on the same stream.
        // On any invalid index, leave every byte of the original destination unchanged.
        if (*invalid) return;
        for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
        {
            Index target = i;
            if (!contiguous)
            {
                target = 0;
                Index remainder = i;
                for (Index d = m[0]; d-- > 0;)
                {
                    target += (remainder % m[1 + d]) * m[1 + 3 * m[0] + d];
                    remainder /= m[1 + d];
                }
            }
            destination[target] = result[i];
        }
    }

    template <typename T> bool sortedScatter(Task& task, cudaStream_t stream, const int* invalid, int invalid_value);
    template <typename T> bool countingScatter(Task& task, cudaStream_t stream, const int* invalid, int invalid_value);

    template <typename T>
    void checkedScatter(Task& t, const Index* metadata, cudaStream_t stream, unsigned groups,
                        int* invalid, int* mapped_status, bool direct, int invalid_value = 1)
    {
        if (direct)
        {
            if (countingScatter<T>(t, stream, invalid, invalid_value)) return;
            if (sortedScatter<T>(t, stream, invalid, invalid_value)) return;
            return scatter<T, true>(t, metadata, stream, invalid, invalid_value);
        }
        const auto axis = t.parameters.args[0], bins = t.out.size(axis);
        histogram<T, true><<<groups, 128, 0, stream>>>(t.a.data_ptr<T>(), t.b.data_ptr<Index>(),
            t.c.data_ptr<T>(), t.out.data_ptr<T>(), metadata, axis, bins,
            t.parameters.args[1], t.out.numel() / bins, invalid, mapped_status, 0);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        const auto copy_groups = static_cast<unsigned>(std::min<Index>((t.out.numel() - 1) / 256 + 1, 65535));
        commit<<<copy_groups, 256, 0, stream>>>(t.out.data_ptr<T>(), t.c.data_ptr<T>(), metadata,
            t.out.numel(), invalid, t.c.is_contiguous());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
    }
}

#include "cuda_sorted_scatter.cuh"
#include "cuda_counting_scatter.cuh"
