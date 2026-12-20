#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/internal/ops/reduction.h"

namespace plamatrix::internal::tensorops
{
    const Index* cudaMetadata(const Task& t, ReductionWorkspace& overflow, cudaStream_t stream)
    {
        const auto bytes = detail::checkedAllocationBytes<Index>(t.metadata.size());
        void* destination = nullptr;
        if (bytes <= 64 * 1024)
        {
            auto& context = *tensor::Access::storage(t.out).context;
            if (!context.operation_metadata) context.operation_metadata = std::make_shared<ReductionWorkspace>();
            context.operation_metadata->reserveBytes(bytes);
            destination = context.operation_metadata->data();
        }
        else
        {
            overflow.reserveBytesAsync(bytes, stream);
            destination = overflow.data();
        }
        PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(destination, t.metadata.data(), bytes, cudaMemcpyHostToDevice, stream));
        return static_cast<const Index*>(destination);
    }
}
