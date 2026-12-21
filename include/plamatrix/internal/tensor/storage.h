#pragma once

#include <cstdint>
#include <chrono>
#include "plamatrix/tensor/cuda_memory.h"
#include <mutex>

#include "plamatrix/internal/device/detail/resident_buffer.h"
#include "plamatrix/internal/tensor/shape.h"
#include "plamatrix/tensor/tensor.h"

namespace plamatrix::internal { class ReductionWorkspace; class IndexingWorkspace; }

namespace plamatrix::internal::tensor
{
    class CudaPool;
    class CpuPool;
    struct Context
    {
        std::shared_ptr<ExecutionContext> execution;
        std::recursive_mutex mutex;
        CudaMemoryStats stats;

        std::unique_lock<std::recursive_mutex> acquire()
        {
            std::unique_lock<std::recursive_mutex> lock(mutex, std::defer_lock);
            if (execution->backend() != Backend::Cuda)
                lock.lock();
            else if (!lock.try_lock())
            {
                const auto start = std::chrono::steady_clock::now();
                lock.lock();
                ++stats.lockContentions;
                stats.lockWaitNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count();
            }
            return lock;
        }
        // Diagnostic payload counter, updated under mutex. Metadata/status transfers are separate.
        std::uint64_t host_download_bytes = 0;
        // Serialized Tensor reductions reuse at most 16 MiB per context; destroyed before execution.
        std::shared_ptr<ReductionWorkspace> reduction_scratch;
        // Indices-only CUDA compaction, leased under mutex on execution's stream (at most 16 MiB).
        std::shared_ptr<IndexingWorkspace> compaction_scratch;
        std::shared_ptr<CudaPool> cuda_pool;
        std::shared_ptr<CpuPool> cpu_pool;
        std::shared_ptr<ReductionWorkspace> operation_metadata;
        std::shared_ptr<ReductionWorkspace> index_status;
        // Direct CUDA scatter uses unique failure tokens instead of clearing a device flag per call.
        std::shared_ptr<ReductionWorkspace> scatter_status;
        int scatter_status_epoch = 0;
        std::shared_ptr<int> index_host_status;
        int* index_mapped_status = nullptr;
        bool index_status_mapping_checked = false;
    };

    struct Storage
    {
        std::shared_ptr<Context> context;
        ScalarType dtype;
        Index count;
        resident_detail::ResidentBuffer<std::uint8_t> bytes;
        void* borrowed = nullptr;
        void* cuda_data = nullptr;
        std::size_t cuda_capacity = 0;
        void* cpu_data = nullptr;
        std::size_t cpu_bytes = 0;

        Storage(std::shared_ptr<Context> context, ScalarType dtype, Index count, void* borrowed = nullptr,
                bool stream_ordered = false);
        ~Storage() noexcept;
        void* pointer() const;
        void* native() const noexcept { return bytes.nativeHandle(); }
        void download(void* destination) const;
        void upload(const void* source);
        void readStatus(void* destination, std::size_t size) const;
        void copyFrom(const Storage& source);
    };

    struct Access
    {
        static Storage& storage(const Tensor& value);
        static Index offset(const Tensor& value) noexcept { return value._offset; }
        static Tensor make(std::shared_ptr<Storage> storage, std::vector<Index> shape);
        static Tensor view(const Tensor& source, std::vector<Index> shape, std::vector<Index> strides, Index offset);
    };

    PLAMATRIX_API std::shared_ptr<Context> contextFor(plamatrix::Device device, ScalarType dtype);
#ifdef PLAMATRIX_WITH_CUDA
    // Caller holds Context::mutex until the status transfer and stream completion finish.
    constexpr unsigned CUDA_INDEX_STATUS_GROUPS = 4096;
    PLAMATRIX_API int* indexStatusMapped(Context& context);
#endif
    // Private output only. A nonempty CUDA result must be written and synchronized on the
    // context stream before it is returned, read on the host or submitted to another stream.
    Tensor emptyForWrite(std::vector<Index> shape, TensorOptions options);
    Backend backendFor(DeviceType type);
    plamatrix::Device publicDevice(const ExecutionContext& context);
    std::size_t scalarBytes(ScalarType dtype);
    void validateDtype(ScalarType dtype);
    std::vector<std::uint8_t> logicalHostData(const Tensor& value);
    void writeHostData(Tensor& value, const void* source);
}
