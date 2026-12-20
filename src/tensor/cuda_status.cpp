#include "plamatrix/internal/cuda/device_guard.h"
#include <algorithm>
#include <cstdlib>
#include <string>

#include "plamatrix/internal/core/allocator.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::tensor
{
    int* indexStatusMapped(Context& context)
    {
        // CPU resets/reads only outside GPU execution; each block owns a distinct status word.
        // Caller owns context.mutex through launch, completion and inspection.
        if (context.index_status_mapping_checked) return context.index_mapped_status;
        const auto* disabled = std::getenv("PLAMATRIX_TENSOR_DISABLE_MAPPED_STATUS");
        if (disabled && std::string(disabled) == "1")
        {
            context.index_status_mapping_checked = true;
            return nullptr;
        }
        const auto device = static_cast<int>(context.execution->device().index);
        ::plamatrix::internal::cuda::DeviceGuard device_guard(device);
        int can_map = 0, unified = 0;
        PLAMATRIX_CHECK_CUDA(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device));
        PLAMATRIX_CHECK_CUDA(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device));
        if (!can_map || !unified)
        {
            context.index_status_mapping_checked = true;
            return nullptr;
        }
        auto host = std::shared_ptr<int>(PinnedCpuAllocator<int>::allocate(CUDA_INDEX_STATUS_GROUPS),
            [](int* pointer) { PinnedCpuAllocator<int>::deallocateNoThrow(pointer); });
        void* mapped = nullptr;
        const auto result = cudaHostGetDevicePointer(&mapped, host.get(), 0);
        if (result == cudaErrorInvalidValue || result == cudaErrorNotSupported)
        {
            // Mapping can be unavailable in an existing caller-owned context. Keep copied status.
            static_cast<void>(cudaGetLastError());
            context.index_status_mapping_checked = true;
            return nullptr;
        }
        PLAMATRIX_CHECK_CUDA(result);
        std::fill_n(host.get(), CUDA_INDEX_STATUS_GROUPS, 0);
        context.index_host_status = std::move(host);
        context.index_mapped_status = static_cast<int*>(mapped);
        context.index_status_mapping_checked = true;
        return context.index_mapped_status;
    }
}
