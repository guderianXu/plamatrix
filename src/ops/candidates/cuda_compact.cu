#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/candidates.h"
#include "plamatrix/internal/ops/indexing.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        constexpr std::size_t CACHE_LIMIT = 16 * 1024 * 1024;

        std::shared_ptr<IndexingWorkspace> makeWorkspace(std::shared_ptr<ExecutionContext> execution)
        {
            // Retain the execution/stream until its last lease has enqueued scratch release.
            return std::shared_ptr<IndexingWorkspace>(new IndexingWorkspace,
                [execution = std::move(execution)](IndexingWorkspace* workspace) noexcept
                {
                    int previous_device = -1;
                    try
                    {
                        PLAMATRIX_CHECK_CUDA(cudaGetDevice(&previous_device));
                        const auto device = static_cast<int>(execution->device().index);
                        PLAMATRIX_CHECK_CUDA(cudaSetDevice(device));
                        delete workspace;
                        workspace = nullptr;
                        if (previous_device != device) PLAMATRIX_CHECK_CUDA(cudaSetDevice(previous_device));
                    }
                    catch (...)
                    {
                        // Runtime teardown/device failure must not escape a shared_ptr deleter.
                        delete workspace;
                    }
                });
        }

        std::shared_ptr<IndexingWorkspace> lease(tensor::Context& context, std::size_t bytes, cudaStream_t stream)
        {
            // Context::mutex serializes all leases through synchronization, including error unwinding.
            // Large one-off requests must not permanently enlarge the context cache.
            auto workspace = bytes > CACHE_LIMIT ? makeWorkspace(context.execution) : context.compaction_scratch;
            if (!workspace)
            {
                workspace = makeWorkspace(context.execution);
                context.compaction_scratch = workspace;
            }
            try
            {
                // Reject cross-stream reuse; grow only on the owning stream.
                workspace->reserveBytesAsync(bytes, stream);
            }
            catch (...)
            {
                if (workspace == context.compaction_scratch) context.compaction_scratch.reset();
                throw;
            }
            return workspace;
        }

        void validate(const Task& task, bool host_count = false)
        {
            if (task.a->dtype() != kBool || task.out->dtype() != kInt64 ||
                task.out->numel() != task.a->numel() || !task.a->is_contiguous() ||
                !task.out->is_contiguous() || task.out->device() != task.a->device() ||
                (!host_count && (!task.count || task.count->dtype() != kInt64 || task.count->numel() != 1 ||
                    !task.count->is_contiguous() || task.count->device() != task.a->device())))
            {
                throw std::invalid_argument("Tensor compaction requires contiguous Bool input and Int64 indices/count");
            }
            const auto overlaps = [](const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes)
            {
                const auto first = reinterpret_cast<std::uintptr_t>(a), second = reinterpret_cast<std::uintptr_t>(b);
                return a_bytes && b_bytes && (first <= second ? second - first < a_bytes : first - second < b_bytes);
            };
            const auto n = static_cast<std::size_t>(task.a->numel());
            const auto* flags = task.a->data_ptr<bool>();
            const auto* indices = task.out->data_ptr<Index>();
            const auto* count = host_count ? nullptr : task.count->data_ptr<Index>();
            if (overlaps(flags, n, indices, n * sizeof(Index)) || (!host_count &&
                (overlaps(flags, n, count, sizeof(Index)) || overlaps(indices, n * sizeof(Index), count, sizeof(Index)))))
            {
                throw std::invalid_argument("Tensor compaction output storage must not overlap");
            }
        }
    }

    template <typename Count>
    void executeCompact(const Tensor& mask, Tensor& output, Count* count, bool fill_tail)
    {
        auto& context = *tensor::Access::storage(mask).context;
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto n = mask.numel();
        const auto* flags = mask.data_ptr<bool>();
        auto* indices = output.data_ptr<Index>();
        const auto source = thrust::counting_iterator<Index>(0);
        std::shared_ptr<IndexingWorkspace> workspace;
        try
        {
            std::size_t temporary_bytes = 0;
            PLAMATRIX_CHECK_CUDA(cub::DeviceSelect::Flagged(
                nullptr, temporary_bytes, source, flags, indices, count, n, stream));
            // No DeviceStatusBatch: source indices are generated in range, not supplied by a caller.
            // Check CUB/runtime errors and stream execution errors before exposing results instead.
            workspace = lease(context, std::max<std::size_t>(temporary_bytes, 1), stream);
            if (fill_tail)
            {
                PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(indices, 0xff, static_cast<std::size_t>(n) * sizeof(Index), stream));
            }
            PLAMATRIX_CHECK_CUDA(cub::DeviceSelect::Flagged(
                workspace->data(), temporary_bytes, source, flags, indices, count, n, stream));
            execution.synchronize();
        }
        catch (...)
        {
            // Retain the lease and tensors until stream work is drained (or reports device failure).
            try
            {
                execution.synchronize();
            }
            catch (...)
            {
            }
            if (workspace == context.compaction_scratch) context.compaction_scratch.reset();
            throw;
        }
    }

    void compactCuda(const Task& task)
    {
        validate(task);
        executeCompact(*task.a, *task.out, task.count->data_ptr<Index>(), true);
    }

    bool compactCountCuda(const Tensor& mask, Tensor& indices, Index& count)
    {
        if (!mask.is_cuda() || mask.numel() > std::numeric_limits<int>::max()) return false;
        static const bool disabled = []
        {
            const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_MAPPED_COUNT");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (disabled) return false;
        validate(Task{Operation::Compact, &mask, nullptr, &indices}, true);
        auto& context = *tensor::Access::storage(mask).context;
        std::lock_guard<std::recursive_mutex> lock(context.mutex);
        if (mask.numel() == 0)
        {
            count = 0;
            return true;
        }
        auto* mapped = tensor::indexStatusMapped(context);
        if (!mapped) return false;
        PLAMATRIX_CHECK_CUDA(cudaSetDevice(mask.device().index()));
        // The mutex excludes index/cast status leases until CUB completes and CPU reads slot zero.
        // Count fits int32 by the numel guard; no aliasing a pair of int status objects as Index.
        executeCompact(mask, indices, mapped, false);
        count = context.index_host_status.get()[0];
        if (count < 0 || count > mask.numel()) throw std::runtime_error("Invalid mapped compaction count");
        return true;
    }
}
