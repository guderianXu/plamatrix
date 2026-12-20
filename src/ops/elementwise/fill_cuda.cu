#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstring>

#include "fill.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/reduction.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        struct Layout
        {
            Index sizes[8]{}, strides[8]{};
            int rank = 0;
        };

        __global__ void denseFill(unsigned char* data, std::size_t head, std::size_t vectors,
            std::size_t tail, unsigned width, std::uint64_t bits, uint4 pattern)
        {
            const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (thread == 0)
            {
                for (std::size_t i = 0; i < head; ++i) data[i] = bits >> ((i % width) * 8);
                const auto end = head + vectors * 16;
                for (std::size_t i = 0; i < tail; ++i) data[end + i] = bits >> ((i % width) * 8);
            }
            auto* output = reinterpret_cast<uint4*>(data + head);
            for (auto i = thread; i < vectors; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
                output[i] = pattern;
        }

        template <typename T, bool Inline>
        __global__ void stridedFill(T* output, T value, Index count, Layout layout, const Index* metadata)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                Index position = 0, logical = i;
                const auto rank = Inline ? layout.rank : metadata[0];
                for (Index d = rank; d-- > 0;)
                {
                    const auto size = Inline ? layout.sizes[d] : metadata[1 + d];
                    const auto stride = Inline ? layout.strides[d] : metadata[1 + 4 * rank + d];
                    position += logical % size * stride;
                    logical /= size;
                }
                output[position] = value;
            }
        }

        template <typename T>
        void execute(Tensor& target, std::uint64_t bits, Layout layout, const Index* metadata,
            bool serial, cudaStream_t stream)
        {
            T value;
            std::memcpy(&value, &bits, sizeof(T));
            const auto groups = serial ? 1u :
                static_cast<unsigned>(std::min<Index>((target.numel() - 1) / 256 + 1, 65535));
            const auto threads = serial ? 1u : 256u;
            if (metadata)
                stridedFill<T, false><<<groups, threads, 0, stream>>>(target.data_ptr<T>(), value,
                    target.numel(), layout, metadata);
            else
                stridedFill<T, true><<<groups, threads, 0, stream>>>(target.data_ptr<T>(), value,
                    target.numel(), layout, nullptr);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    void fillCuda(Tensor& target, std::uint64_t bits, bool dense, bool serial)
    {
        auto& context = *tensor::Access::storage(target).context->execution;
        ::plamatrix::internal::cuda::DeviceGuard device_guard(target.device().index());
        const auto stream = cuda::NativeAccess::stream(context);
        ReductionWorkspace overflow;
        if (dense)
        {
            const auto width = static_cast<unsigned>(tensor::scalarBytes(target.dtype()));
            const auto bytes = static_cast<std::size_t>(target.numel()) * width;
            auto* data = static_cast<unsigned char*>(tensor::Access::storage(target).pointer()) +
                static_cast<std::size_t>(tensor::Access::offset(target)) * width;
            const auto head = std::min<std::size_t>((16 - reinterpret_cast<std::uintptr_t>(data) % 16) % 16, bytes);
            const auto vectors = (bytes - head) / 16, tail = (bytes - head) % 16;
            auto low = static_cast<unsigned>(bits), high = static_cast<unsigned>(bits >> 32);
            if (width == 1) low = (low & 255u) * 0x01010101u;
            if (width == 2) low = (low & 65535u) * 0x00010001u;
            if (width != 8) high = low;
            const auto groups = static_cast<unsigned>(std::min<std::size_t>(vectors / 256 + 1, 65535));
            denseFill<<<groups, 256, 0, stream>>>(data, head, vectors, tail, width, bits,
                make_uint4(low, high, low, high));
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
        else
        {
            Layout layout;
            Task operation;
            const Index* metadata = nullptr;
            if (target.dim() <= 8)
            {
                layout.rank = static_cast<int>(target.dim());
                std::copy(target.sizes().begin(), target.sizes().end(), layout.sizes);
                std::copy(target.strides().begin(), target.strides().end(), layout.strides);
            }
            else
            {
                operation = task(target, target, target, target);
                metadata = cudaMetadata(operation, overflow, stream);
            }
            switch (target.dtype())
            {
            case kFloat32: execute<float>(target, bits, layout, metadata, serial, stream); break;
            case kFloat64: execute<double>(target, bits, layout, metadata, serial, stream); break;
            case kInt64: execute<Index>(target, bits, layout, metadata, serial, stream); break;
            case kInt32: execute<std::int32_t>(target, bits, layout, metadata, serial, stream); break;
            case kUInt8: execute<std::uint8_t>(target, bits, layout, metadata, serial, stream); break;
            case kUInt16: execute<std::uint16_t>(target, bits, layout, metadata, serial, stream); break;
            case kBool: execute<bool>(target, bits, layout, metadata, serial, stream); break;
            }
        }
        overflow.closeAsyncAllocation();
        context.synchronize();
    }
}
