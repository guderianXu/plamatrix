#pragma once

#include <cstdlib>
#include <cstring>

#include <cub/block/block_radix_sort.cuh>

namespace plamatrix::internal::tensorops::scatter_detail
{
    template <typename T>
    __global__ void sortedHistogram(const T* source, const Index* index, T* destination,
                                   Index rows, Index length, Index source_row, Index bins,
                                   const int* invalid, int end_bit, int invalid_value = 1)
    {
        if (*invalid == invalid_value) return;
        constexpr int ITEMS = 4, THREADS = 256, CAPACITY = ITEMS * THREADS;
        using Sort = cub::BlockRadixSort<unsigned, THREADS, ITEMS, T>;
        __shared__ typename Sort::TempStorage scratch;
        __shared__ unsigned keys[CAPACITY];
        __shared__ T values[CAPACITY];
        __shared__ int starts[THREADS], ends[THREADS];
        for (Index row = blockIdx.x; row < rows; row += gridDim.x)
        {
            unsigned local_keys[ITEMS];
            T local_values[ITEMS];
#pragma unroll
            for (int item = 0; item < ITEMS; ++item)
            {
                const auto position = static_cast<Index>(threadIdx.x) * ITEMS + item;
                local_keys[item] = position < length ? static_cast<unsigned>(index[row * length + position]) :
                    static_cast<unsigned>(bins);
                local_values[item] = position < length ? source[row * source_row + position] : T(0);
            }
            // CUB's stable blocked sort keeps the original source order inside each bin.
            // Values are moved unchanged; only the unsigned bin key participates in sorting.
            Sort(scratch).Sort(local_keys, local_values, 0, end_bit);
#pragma unroll
            for (int item = 0; item < ITEMS; ++item)
            {
                const auto position = threadIdx.x * ITEMS + item;
                keys[position] = local_keys[item];
                values[position] = local_values[item];
            }
            starts[threadIdx.x] = CAPACITY;
            ends[threadIdx.x] = 0;
            __syncthreads();
#pragma unroll
            for (int item = 0; item < ITEMS; ++item)
            {
                const auto position = threadIdx.x * ITEMS + item;
                const auto key = keys[position];
                if (key < bins)
                {
                    if (position == 0 || keys[position - 1] != key) starts[key] = position;
                    if (position == CAPACITY - 1 || keys[position + 1] != key) ends[key] = position + 1;
                }
            }
            __syncthreads();
            if (threadIdx.x < bins)
            {
                auto value = destination[row * bins + threadIdx.x];
                for (int position = starts[threadIdx.x]; position < ends[threadIdx.x]; ++position)
                    value = addValue(value, values[position]);
                destination[row * bins + threadIdx.x] = value;
            }
            __syncthreads();
        }
    }

    template <typename T>
    bool sortedScatter(Task& task, cudaStream_t stream, const int* invalid, int invalid_value)
    {
        const auto axis = task.parameters.args[0], length = task.parameters.args[1], bins = task.out.size(axis);
        if (length < 512 || length > 1024 || bins < 16 || bins > 256 || !denseRows(task)) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_SORTED_SCATTER");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled) return false;
        int end_bit = 0;
        for (Index maximum = bins - (length == 1024); maximum != 0; maximum >>= 1) ++end_bit;
        const auto rows = task.out.numel() / bins;
        const auto groups = static_cast<unsigned>(std::min<Index>(rows, 65535));
        sortedHistogram<<<groups, 256, 0, stream>>>(task.a.data_ptr<T>(), task.b.data_ptr<Index>(),
            task.out.data_ptr<T>(), rows, length, task.a.size(axis), bins, invalid, end_bit, invalid_value);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        return true;
    }
}
