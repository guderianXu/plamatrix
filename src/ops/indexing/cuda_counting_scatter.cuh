#pragma once
#include <cstdlib>
#include <cstring>

#include <cub/block/block_scan.cuh>

namespace plamatrix::internal::tensorops::scatter_detail
{
    template <typename T, int Capacity>
    __global__ void countingHistogram(const T* source, const Index* index, T* destination,
                                     Index rows, int length, Index source_row, int bins, const int* invalid,
                                     int invalid_value = 1)
    {
        // The preceding full-index check completes before any destination write.
        if (*invalid == invalid_value) return;
        using Scan = cub::BlockScan<int, 256>;
        __shared__ typename Scan::TempStorage scratch;
        __shared__ T values[Capacity];
        __shared__ int starts[256];
        extern __shared__ unsigned membership[];
        const int tiles = (length + 31) / 32;
        const unsigned lower_lanes = (1u << (threadIdx.x % 32)) - 1u;
        for (Index row = blockIdx.x; row < rows; row += gridDim.x)
        {
            for (int i = threadIdx.x; i < bins * tiles; i += blockDim.x) membership[i] = 0;
            __syncthreads();
            int local_bins[Capacity / 256], ranks[Capacity / 256];
            T local_values[Capacity / 256];
#pragma unroll
            for (int item = 0; item < Capacity / 256; ++item)
            {
                const int position = item * 256 + threadIdx.x;
                const int bin = position < length ? static_cast<int>(index[row * length + position]) : -1;
                const auto members = matching(bin);
                local_bins[item] = bin;
                local_values[item] = position < length ? source[row * source_row + position] : T(0);
                ranks[item] = __popc(members & lower_lanes);
                if (bin >= 0 && threadIdx.x % 32 == static_cast<unsigned>(__ffs(members) - 1))
                    membership[(position / 32) * bins + bin] = members;
            }
            __syncthreads();
            int count = 0, start = 0;
            if (threadIdx.x < bins)
                for (int tile = 0; tile < tiles; ++tile)
                {
                    const int slot = tile * bins + threadIdx.x;
                    const int tile_count = __popc(membership[slot]);
                    membership[slot] = count;
                    count += tile_count;
                }
            // Prefixes across tiles and bins give each source item a unique, stable rank.
            Scan(scratch).ExclusiveSum(count, start);
            starts[threadIdx.x] = start;
            __syncthreads();
#pragma unroll
            for (int item = 0; item < Capacity / 256; ++item)
            {
                const int bin = local_bins[item];
                if (bin >= 0)
                {
                    const int tile = (item * 256 + threadIdx.x) / 32;
                    values[starts[bin] + membership[tile * bins + bin] + ranks[item]] = local_values[item];
                }
            }
            __syncthreads();
            if (threadIdx.x < bins)
            {
                T value = destination[row * bins + threadIdx.x];
                for (int position = start; position < start + count; ++position)
                    value = addValue(value, values[position]);
                destination[row * bins + threadIdx.x] = value;
            }
            // All bins finish reading the shared values before the next row reuses them.
            __syncthreads();
        }
    }

    template <typename T>
    bool countingScatter(Task& task, cudaStream_t stream, const int* invalid, int invalid_value)
    {
        const auto axis = task.parameters.args[0], length = task.parameters.args[1], bins = task.out.size(axis);
        if (length < 256 || length > 1024 || bins < 16 || bins > 256 || !denseRows(task)) return false;
        const auto rows = task.out.numel() / bins;
        // Limit prefix-table occupancy on longer rows; small row counts favor the radix path.
        if (length > 512 && (bins > (sizeof(T) > 4 ? 64 : 128) || (bins > 64 && rows < 32))) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_COUNTING_SCATTER");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled) return false;
        const auto groups = static_cast<unsigned>(std::min<Index>(rows, 65535));
        const auto shared_bytes = bins * ((length + 31) / 32) * sizeof(unsigned);
        const auto* source = task.a.data_ptr<T>();
        const auto* index = task.b.data_ptr<Index>();
        auto* destination = task.out.data_ptr<T>();
        const auto source_row = task.a.size(axis);
        if (length <= 256)
            countingHistogram<T, 256><<<groups, 256, shared_bytes, stream>>>(source, index, destination,
                rows, static_cast<int>(length), source_row, static_cast<int>(bins), invalid, invalid_value);
        else if (length <= 512)
            countingHistogram<T, 512><<<groups, 256, shared_bytes, stream>>>(source, index, destination,
                rows, static_cast<int>(length), source_row, static_cast<int>(bins), invalid, invalid_value);
        else
            countingHistogram<T, 1024><<<groups, 256, shared_bytes, stream>>>(source, index, destination,
                rows, static_cast<int>(length), source_row, static_cast<int>(bins), invalid, invalid_value);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        return true;
    }
}
