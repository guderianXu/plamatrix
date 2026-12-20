#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/tensor/storage.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <limits>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/internal/tensor/cpu_pool.h"
#ifdef PLAMATRIX_WITH_CUDA
#include "plamatrix/internal/tensor/cuda_pool.h"
#endif
#ifdef PLAMATRIX_WITH_OPENCL
#include "plamatrix/internal/opencl/native.h"
#include "plamatrix/internal/opencl/runtime.h"
#endif

namespace plamatrix::internal::tensor
{
    namespace
    {
        bool viewTransfersEnabled()
        {
            static const bool enabled = []
            {
                const auto* value = std::getenv("PLAMATRIX_TENSOR_DISABLE_VIEW_TRANSFER");
                return !value || std::strcmp(value, "1") != 0;
            }();
            return enabled;
        }
        std::size_t byteCount(ScalarType dtype, Index count)
        {
            const auto size = scalarBytes(dtype);
            if (count < 0 || static_cast<std::uint64_t>(count) > std::numeric_limits<std::size_t>::max() / size)
                throw std::overflow_error("Tensor byte count overflows size_t");
            return static_cast<std::size_t>(count) * size;
        }

        std::size_t allocationBytes(ScalarType dtype, Index count)
        {
            const auto bytes = byteCount(dtype, count);
            if ((dtype != kBool && dtype != kUInt8 && dtype != kUInt16) || bytes == 0) return bytes;
            if (bytes > std::numeric_limits<std::size_t>::max() - 3)
                throw std::overflow_error("Tensor packed allocation overflows size_t");
            return (bytes + 3) & ~std::size_t(3);
        }

        Index physicalOffset(const Tensor& value, Index index)
        {
            Index offset = Access::offset(value);
            for (std::size_t axis = value.sizes().size(); axis-- > 0;)
            {
                offset += (index % value.sizes()[axis]) * value.strides()[axis];
                index /= value.sizes()[axis];
            }
            return offset;
        }
    }

    Storage::Storage(std::shared_ptr<Context> context, ScalarType dtype, Index count, void* borrowed)
        : context(std::move(context)), dtype(dtype), count(count),
          bytes(0, *this->context->execution), borrowed(borrowed)
    {
        const auto size = allocationBytes(dtype, count);
        if (borrowed || size == 0) return;
        auto lock = this->context->acquire();
        if (this->context->execution->backend() == Backend::Cpu)
        {
            if (!this->context->cpu_pool) this->context->cpu_pool = std::make_shared<CpuPool>();
            if (this->context->cpu_pool->enabled())
            {
                cpu_data = this->context->cpu_pool->allocate(size);
                cpu_bytes = size;
                return;
            }
        }
#ifdef PLAMATRIX_WITH_CUDA
        if (this->context->execution->backend() == Backend::Cuda)
        {
            if (!this->context->cuda_pool)
                this->context->cuda_pool = std::make_shared<CudaPool>(*this->context->execution);
            if (this->context->cuda_pool->enabled())
            {
                cuda_data = this->context->cuda_pool->allocate(size);
            }
            else
                bytes = resident_detail::ResidentBuffer<std::uint8_t>(size, *this->context->execution);
            auto& stats = this->context->stats;
            ++stats.allocations;
            stats.activeBytes += size;
            stats.peakActiveBytes = std::max(stats.peakActiveBytes, stats.activeBytes);
            return;
        }
#endif
        bytes = resident_detail::ResidentBuffer<std::uint8_t>(size, *this->context->execution);
    }

    Storage::~Storage() noexcept
    {
        if (cpu_data) context->cpu_pool->release(cpu_data, cpu_bytes);
#ifdef PLAMATRIX_WITH_CUDA
        if (!borrowed && count && context->execution->backend() == Backend::Cuda)
        {
            auto lock = context->acquire();
            const auto size = allocationBytes(dtype, count);
            context->stats.activeBytes -= size;
            if (cuda_data) context->cuda_pool->release(cuda_data, size);
        }
#endif
    }

    void* Storage::pointer() const
    {
        return borrowed ? borrowed : cpu_data ? cpu_data : cuda_data ? cuda_data :
            const_cast<std::uint8_t*>(bytes.data());
    }

    void Storage::download(void* destination) const
    {
        if (count == 0) return;
        auto lock = context->acquire();
        context->host_download_bytes += byteCount(dtype, count);
        readStatus(destination, byteCount(dtype, count));
    }

    void Storage::upload(const void* source)
    {
        if (count == 0) return;
        auto lock = context->acquire();
        if (borrowed || cpu_data) std::memcpy(pointer(), source, byteCount(dtype, count));
#ifdef PLAMATRIX_WITH_CUDA
        else if (cuda_data) context->cuda_pool->write(cuda_data, source, byteCount(dtype, count));
#endif
        else bytes.copyFromHost(static_cast<const std::uint8_t*>(source), byteCount(dtype, count));
    }

    void Storage::readStatus(void* destination, std::size_t size) const
    {
        if (size > byteCount(dtype, count)) throw std::out_of_range("Tensor status read exceeds storage");
        if (size == 0) return;
        auto lock = context->acquire();
        if (borrowed || cpu_data) std::memcpy(destination, pointer(), size);
#ifdef PLAMATRIX_WITH_CUDA
        else if (cuda_data) context->cuda_pool->read(destination, cuda_data, size);
#endif
        else bytes.copyToHost(static_cast<std::uint8_t*>(destination), size);
    }

    void Storage::copyFrom(const Storage& source)
    {
        if (context != source.context || count != source.count || dtype != source.dtype || borrowed || source.borrowed)
            throw std::invalid_argument("Tensor storage copy requires matching owned storages");
        if (count == 0 || this == &source) return;
        auto lock = context->acquire();
        if (cpu_data)
        {
            std::memcpy(cpu_data, source.pointer(), byteCount(dtype, count));
            return;
        }
#ifdef PLAMATRIX_WITH_CUDA
        if (cuda_data)
        {
            context->cuda_pool->copy(cuda_data, source.pointer(), byteCount(dtype, count));
            return;
        }
#endif
        bytes.copyFromResident(source.bytes);
    }

    Storage& Access::storage(const Tensor& value)
    {
        if (!value.defined()) throw std::logic_error("Operation requires a defined Tensor");
        return *value._storage;
    }

    Tensor Access::make(std::shared_ptr<Storage> storage, std::vector<Index> shape)
    {
        Tensor result;
        result._numel = checkedProduct(shape);
        result._strides = contiguousStrides(shape);
        result._sizes = std::move(shape);
        result._storage = std::move(storage);
        return result;
    }

    Tensor Access::view(const Tensor& source, std::vector<Index> shape, std::vector<Index> strides, Index offset)
    {
        storage(source);
        Tensor result = source;
        result._numel = checkedProduct(shape);
        result._sizes = std::move(shape);
        result._strides = std::move(strides);
        result._offset = offset;
        return result;
    }

    std::vector<std::uint8_t> logicalHostData(const Tensor& value)
    {
        const auto& storage = Access::storage(value);
        const auto element_size = scalarBytes(storage.dtype);
        if (viewTransfersEnabled())
        {
            const auto size = byteCount(storage.dtype, value.numel());
            if (size == 0) return {};
            // Portable Vulkan transfers currently address a buffer prefix. Pack an offset/strided
            // view on its device first; CUDA/OpenCL contiguous views can directly read their span.
            if (!value.is_cpu() && (!value.is_contiguous() ||
                (value.device().type() == kVulkan && Access::offset(value) != 0)))
            {
                return logicalHostData(tensorops::materialize(value));
            }
            std::vector<std::uint8_t> logical(size);
            auto lock = storage.context->acquire();
            const auto offset = static_cast<std::size_t>(Access::offset(value)) * element_size;
            if (value.is_cpu())
            {
                const auto* source = static_cast<const std::uint8_t*>(storage.pointer());
                if (value.is_contiguous()) std::memcpy(logical.data(), source + offset, size);
                else
                    for (Index i = 0; i < value.numel(); ++i)
                        std::memcpy(logical.data() + i * element_size,
                            source + physicalOffset(value, i) * element_size, element_size);
            }
            else if (offset == 0)
            {
                storage.readStatus(logical.data(), size);
            }
#ifdef PLAMATRIX_WITH_CUDA
            else if (value.is_cuda())
            {
                ::plamatrix::internal::cuda::DeviceGuard device_guard(value.device().index());
                PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(logical.data(),
                    static_cast<const std::uint8_t*>(storage.pointer()) + offset, size, cudaMemcpyDeviceToHost,
                    cuda::NativeAccess::stream(*storage.context->execution)));
                storage.context->execution->synchronize();
            }
#endif
#ifdef PLAMATRIX_WITH_OPENCL
            else if (value.device().type() == kOpenCL)
            {
                opencl::checkOpenCl(clEnqueueReadBuffer(opencl::NativeAccess::queue(*storage.context->execution),
                    static_cast<cl_mem>(storage.native()), CL_TRUE, offset, size, logical.data(),
                    0, nullptr, nullptr), "Read Tensor view span");
            }
#endif
            else throw std::runtime_error("Tensor view download backend unavailable");
            storage.context->host_download_bytes += size;
            return logical;
        }
        std::vector<std::uint8_t> physical(byteCount(storage.dtype, storage.count));
        storage.download(physical.data());
        std::vector<std::uint8_t> logical(byteCount(storage.dtype, value.numel()));
        for (Index index = 0; index < value.numel(); ++index)
        {
            std::memcpy(logical.data() + index * element_size,
                        physical.data() + physicalOffset(value, index) * element_size, element_size);
        }
        return logical;
    }

    void writeHostData(Tensor& value, const void* source)
    {
        auto& storage = Access::storage(value);
        const auto element_size = scalarBytes(storage.dtype);
        if (value.is_contiguous() && Access::offset(value) == 0 && value.numel() == storage.count)
        {
            storage.upload(source);
            return;
        }
        if (viewTransfersEnabled() && !value.is_cpu() && nonOverlapping(value.sizes(), value.strides()))
        {
            if (value.numel() == 0) return;
            const auto host = from_blob(const_cast<void*>(source), value.sizes(), value.options().device(kCPU));
            const auto staged = host.to(value.device());
            tensorops::copy(staged, value);
            return;
        }
        std::vector<std::uint8_t> physical(byteCount(storage.dtype, storage.count));
        storage.download(physical.data());
        for (Index index = 0; index < value.numel(); ++index)
        {
            std::memcpy(physical.data() + physicalOffset(value, index) * element_size,
                        static_cast<const std::uint8_t*>(source) + index * element_size, element_size);
        }
        storage.upload(physical.data());
    }
}
