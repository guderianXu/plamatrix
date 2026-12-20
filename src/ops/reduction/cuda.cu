#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "../elementwise/algorithm.h"
#include "../reduction_kernels.cuh"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        constexpr int BLOCK_SIZE = 256;

        template <typename T>
        __global__ void orderedRows(const T* input, const T* initial, T* output,
                                    Index count, Index length, Index initial_step)
        {
            for (Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 row < count; row += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                T value = initial[row * initial_step];
                for (Index j = 0; j < length; ++j)
                {
                    if constexpr (std::is_same_v<T, float>) value = __fadd_rn(value, input[row * length + j]);
                    else if constexpr (std::is_same_v<T, double>) value = __dadd_rn(value, input[row * length + j]);
                }
                output[row] = value;
            }
        }

        template <typename T> struct Sum
        {
            __host__ __device__ T operator()(T a, T b) const { return addValue(a, b); }
        };

        void* scratch(Task& t, std::size_t bytes, ReductionWorkspace& overflow, cudaStream_t stream)
        {
            constexpr std::size_t CACHE_LIMIT = 16 * 1024 * 1024;
            if (bytes > CACHE_LIMIT)
            {
                overflow.reserveBytesAsync(bytes, stream);
                return overflow.data();
            }
            auto& context = *tensor::Access::storage(t.out).context;
            if (!context.reduction_scratch) context.reduction_scratch = std::make_shared<ReductionWorkspace>();
            context.reduction_scratch->reserveBytes(bytes);
            return context.reduction_scratch->data();
        }

        template <typename T, int Operation>
        __global__ void rows(const T* input, T* output, Index* indices, Index count, Index length)
        {
            using Pair = reduction_detail::ExtremePair<T>;
            using Value = std::conditional_t<Operation == 0, T, Pair>;
            using Block = cub::BlockReduce<Value, BLOCK_SIZE>;
            __shared__ typename Block::TempStorage temporary;
            for (Index row = blockIdx.x; row < count; row += gridDim.x)
            {
                if constexpr (Operation == 0)
                {
                    T value = 0;
                    for (Index j = threadIdx.x; j < length; j += BLOCK_SIZE)
                        value = addValue(value, input[row * length + j]);
                    const auto total = Block(temporary).Reduce(value, Sum<T>{});
                    if (threadIdx.x == 0) output[row] = total;
                }
                else
                {
                    const reduction_detail::ExtremeReducer<Operation == 2, T> reducer;
                    Pair value{T(0), Index(-1)};
                    for (Index j = threadIdx.x; j < length; j += BLOCK_SIZE)
                        value = reducer(value, Pair{input[row * length + j], j});
                    const auto selected = Block(temporary).Reduce(value, reducer);
                    if (threadIdx.x == 0)
                    {
                        output[row] = selected.value;
                        indices[row] = selected.source_index;
                    }
                }
                __syncthreads(); // Shared CUB storage is reused by the next grid-stride row.
            }
        }

        template <typename T, int Operation> void execute(Task& t, cudaStream_t stream)
        {
            const auto* input = t.a.data_ptr<T>();
            auto* output = t.out.data_ptr<T>();
            const auto count = t.parameters.count, length = t.parameters.args[0];
            auto* indices = Operation == 0 ? nullptr : t.aux.data_ptr<Index>();
            if (count != 1 || length == 0)
            {
                const auto groups = static_cast<unsigned>(std::min<Index>(count, 65535));
                rows<T, Operation><<<groups, BLOCK_SIZE, 0, stream>>>(input, output, indices, count, length);
            }
            else
            {
                // The context mutex protects cached scratch. Large requests use the existing
                // Matrix workspace's stream-ordered lifetime instead of increasing retained memory.
                ReductionWorkspace workspace;
                std::size_t bytes = 0;
                if constexpr (Operation == 0)
                {
                    PLAMATRIX_CHECK_CUDA(cub::DeviceReduce::Reduce(nullptr, bytes, input, output,
                        length, Sum<T>{}, T(0), stream));
                    auto* temporary = scratch(t, bytes, workspace, stream);
                    PLAMATRIX_CHECK_CUDA(cub::DeviceReduce::Reduce(temporary, bytes, input, output,
                        length, Sum<T>{}, T(0), stream));
                }
                else
                {
                    using Pair = reduction_detail::ExtremePair<T>;
                    const auto values = thrust::make_transform_iterator(thrust::counting_iterator<Index>(0),
                        reduction_detail::LoadExtremePair<T>{input});
                    const reduction_detail::ExtremeReducer<Operation == 2, T> reducer;
                    const Pair initial{T(0), Index(-1)};
                    PLAMATRIX_CHECK_CUDA(cub::DeviceReduce::Reduce(nullptr, bytes, values,
                        static_cast<Pair*>(nullptr), length, reducer, initial, stream));
                    if (bytes > std::numeric_limits<std::size_t>::max() - alignof(Pair) - sizeof(Pair))
                        throw std::overflow_error("Tensor reduction workspace size overflow");
                    const auto offset = (bytes + alignof(Pair) - 1) & ~(alignof(Pair) - 1);
                    auto* temporary = scratch(t, offset + sizeof(Pair), workspace, stream);
                    auto* selected = reinterpret_cast<Pair*>(static_cast<unsigned char*>(temporary) + offset);
                    PLAMATRIX_CHECK_CUDA(cub::DeviceReduce::Reduce(temporary, bytes, values,
                        selected, length, reducer, initial, stream));
                    reduction_detail::storeExtremeKernel<<<1, 1, 0, stream>>>(selected, output, indices);
                }
                workspace.closeAsyncAllocation();
            }
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }

        template <typename T> void dispatch(Task& t, cudaStream_t stream)
        {
            if (t.parameters.op == 3)
            {
                const auto groups = static_cast<unsigned>(std::min<Index>((t.parameters.count - 1) / 256 + 1, 65535));
                orderedRows<<<groups, 256, 0, stream>>>(t.a.data_ptr<T>(), t.b.data_ptr<T>(), t.out.data_ptr<T>(),
                    t.parameters.count, t.parameters.args[0], t.parameters.args[1]);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                return;
            }
            switch (t.parameters.op)
            {
            case 0: return execute<T, 0>(t, stream);
            case 1: return execute<T, 1>(t, stream);
            case 2: return execute<T, 2>(t, stream);
            }
            throw std::invalid_argument("Unsupported Tensor reduction");
        }
    }

    void reduceCuda(Task& t, cudaStream_t stream)
    {
        switch (t.a.dtype())
        {
        case kFloat32: return dispatch<float>(t, stream);
        case kFloat64: return dispatch<double>(t, stream);
        case kInt64: return dispatch<Index>(t, stream);
        case kInt32: return dispatch<std::int32_t>(t, stream);
        case kUInt8: return dispatch<std::uint8_t>(t, stream);
        case kUInt16: return dispatch<std::uint16_t>(t, stream);
        case kBool: return dispatch<bool>(t, stream);
        }
    }
}
