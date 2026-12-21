#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>
#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/core/error_check.h>
#include <plamatrix/internal/tensor/cuda_pool.h>
#endif

namespace
{
    namespace pm = plamatrix;

    class TensorCudaSmallCache : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(pm::kCUDA, pm::kUInt8)) GTEST_SKIP();
#ifdef PLAMATRIX_WITH_CUDA
            context = pm::internal::tensor::contextFor(pm::kCUDA, pm::kUInt8);
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            {
                auto warm = pm::empty({4096}, options());
            }
            if (context->cuda_pool->cachedBytes() == 0) GTEST_SKIP() << "Ready cache disabled/unavailable";
            context->cuda_pool->trim();
#endif
        }
        pm::TensorOptions options(pm::ScalarType type = pm::kUInt8) const
        {
            return pm::TensorOptions().device(pm::kCUDA).dtype(type);
        }
        bool smallEnabled() const
        {
            const auto* disabled = std::getenv("PLAMATRIX_TENSOR_DISABLE_SMALL_CACHE");
            return !disabled || std::string(disabled) != "1";
        }
        std::shared_ptr<pm::internal::tensor::Context> context;
    };

#ifdef PLAMATRIX_WITH_CUDA
    struct RawBlock
    {
        pm::internal::tensor::CudaPool& pool;
        void* pointer;
        std::size_t bytes;
        RawBlock(pm::internal::tensor::CudaPool& owner, std::size_t size)
            : pool(owner), pointer(owner.allocate(size)), bytes(size)
        {
        }
        RawBlock(const RawBlock&) = delete;
        RawBlock(RawBlock&& other) noexcept
            : pool(other.pool), pointer(std::exchange(other.pointer, nullptr)), bytes(other.bytes)
        {
        }
        ~RawBlock()
        {
            reset();
        }
        void reset() noexcept
        {
            if (pointer) pool.release(std::exchange(pointer, nullptr), bytes);
        }
    };
#endif

    TEST_F(TensorCudaSmallCache, ExactPhysicalByteSizesAndBoundaryRemainReadyForNativeStreams)
    {
#ifdef PLAMATRIX_WITH_CUDA
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        auto& pool = *context->cuda_pool;
        cudaStream_t native = nullptr;
        PLAMATRIX_CHECK_CUDA(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
        try
        {
            // Tensor byte/halfword allocations round up to four bytes; exercise raw pool sizes here.
            for (const std::size_t bytes : {1u, 2u, 4u, 8u, 4095u, 4096u})
            {
                SCOPED_TRACE(bytes);
                pool.trim();
                const bool cached = smallEnabled() || bytes >= pool.MIN_BLOCK_BYTES;
                RawBlock original(pool, bytes);
                const auto pointer = original.pointer;
                original.reset();
                EXPECT_EQ(pool.cachedBytes(), cached ? bytes : 0);
                RawBlock different(pool, bytes + 1);
                EXPECT_EQ(pool.cachedBytes(), cached ? bytes : 0);
                RawBlock reused(pool, bytes);
                if (cached) EXPECT_EQ(reused.pointer, pointer);
                EXPECT_EQ(pool.cachedBytes(), 0);
                EXPECT_NE(reused.pointer, different.pointer);
                std::vector<std::uint8_t> host(bytes, 0);
                PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(reused.pointer, 0x5b, bytes, native));
                PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(host.data(), reused.pointer, bytes,
                    cudaMemcpyDeviceToHost, native));
                PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(native));
                EXPECT_EQ(host, std::vector<std::uint8_t>(bytes, 0x5b));
                pool.trim(); // Live allocations remain valid after removing cached entries.
            }
        }
        catch (...)
        {
            EXPECT_EQ(cudaStreamDestroy(native), cudaSuccess);
            throw;
        }
        PLAMATRIX_CHECK_CUDA(cudaStreamDestroy(native));
#endif
    }

    TEST_F(TensorCudaSmallCache, SmallQuotaRecoversAfterTakeReturnAndTrim)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!smallEnabled()) GTEST_SKIP() << "Small cache disabled";
        using Pool = pm::internal::tensor::CudaPool;
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        auto& pool = *context->cuda_pool;
        constexpr std::size_t BYTES = 8;
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            std::vector<RawBlock> blocks;
            for (std::size_t i = 0; i < Pool::MAX_SMALL_CACHED_BLOCKS + 1; ++i)
                blocks.emplace_back(pool, BYTES);
            blocks.clear();
            EXPECT_EQ(pool.cachedBytes(), Pool::MAX_SMALL_CACHED_BLOCKS * BYTES);
            for (std::size_t i = 0; i < Pool::MAX_SMALL_CACHED_BLOCKS; ++i)
                blocks.emplace_back(pool, BYTES);
            EXPECT_EQ(pool.cachedBytes(), 0);
            blocks.clear();
            EXPECT_EQ(pool.cachedBytes(), Pool::MAX_SMALL_CACHED_BLOCKS * BYTES);
            {
                RawBlock different(pool, BYTES + 1);
            }
            EXPECT_EQ(pool.cachedBytes(), Pool::MAX_SMALL_CACHED_BLOCKS * BYTES);
            pool.trim();
            EXPECT_EQ(pool.cachedBytes(), 0);
        }
#endif
    }

    TEST_F(TensorCudaSmallCache, SmallBlocksShareTheGlobalBlockBudgetWithoutEvictingLargeBlocks)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!smallEnabled()) GTEST_SKIP() << "Small cache disabled";
        using Pool = pm::internal::tensor::CudaPool;
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        auto& pool = *context->cuda_pool;
        std::vector<RawBlock> small, large;
        constexpr auto SMALL_BLOCKS = Pool::MAX_SMALL_CACHED_BLOCKS - 1;
        for (std::size_t i = 0; i < SMALL_BLOCKS; ++i) small.emplace_back(pool, 8);
        for (std::size_t i = 0; i < Pool::MAX_CACHED_BLOCKS - SMALL_BLOCKS; ++i)
            large.emplace_back(pool, Pool::MIN_BLOCK_BYTES);
        small.clear();
        large.clear();
        const auto retained = SMALL_BLOCKS * 8 +
            (Pool::MAX_CACHED_BLOCKS - SMALL_BLOCKS) * Pool::MIN_BLOCK_BYTES;
        EXPECT_EQ(pool.cachedBytes(), retained);
        {
            RawBlock rejected(pool, 4095);
        }
        EXPECT_EQ(pool.cachedBytes(), retained);
        for (std::size_t i = 0; i < Pool::MAX_CACHED_BLOCKS - SMALL_BLOCKS; ++i)
            large.emplace_back(pool, Pool::MIN_BLOCK_BYTES);
        EXPECT_EQ(pool.cachedBytes(), SMALL_BLOCKS * 8);
#endif
    }

    TEST_F(TensorCudaSmallCache, ScalarDtypesAndReductionResultsReuseExactAllocationBytes)
    {
#ifdef PLAMATRIX_WITH_CUDA
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        auto& pool = *context->cuda_pool;
        for (const auto type : {pm::kBool, pm::kUInt8, pm::kUInt16, pm::kInt32, pm::kInt64,
                               pm::kFloat32, pm::kFloat64})
        {
            SCOPED_TRACE(static_cast<int>(type));
            if (!pm::isAvailable(pm::kCUDA, type)) continue;
            pool.trim();
            const pm::Index bytes = type == pm::kInt64 || type == pm::kFloat64 ? 8 : 4;
            auto raw = pm::empty({bytes}, options());
            const auto pointer = raw.data_ptr<std::uint8_t>();
            raw = {};
            auto scalar = pm::empty({}, options(type));
            if (smallEnabled()) EXPECT_EQ(pm::internal::tensor::Access::storage(scalar).pointer(), pointer);
            if (type == pm::kFloat32 || type == pm::kFloat64)
            {
                scalar.fill_(3.5);
                EXPECT_EQ(scalar.item<double>(), 3.5);
                continue;
            }
            const pm::Index value = type == pm::kBool ? 1 : type == pm::kUInt8 ? 231 :
                type == pm::kUInt16 ? 43123 : type == pm::kInt32 ? 123456789 : (pm::Index(1) << 54) + 17;
            scalar.fill_(value);
            EXPECT_EQ(scalar.item<pm::Index>(), value);
        }
        const auto source = pm::ones({513}, options(pm::kInt64));
        pool.trim();
        void* previous = nullptr;
        for (int repeat = 0; repeat < 16; ++repeat)
        {
            auto result = source.sum();
            const auto pointer = result.data_ptr<pm::Index>();
            if (previous && smallEnabled()) EXPECT_EQ(pointer, previous);
            EXPECT_EQ(result.item<pm::Index>(), 513);
            previous = pointer;
        }
        EXPECT_EQ(pool.cachedBytes(), smallEnabled() ? sizeof(pm::Index) : 0);
#endif
    }

    TEST_F(TensorCudaSmallCache, ScalarViewKeepsAllocationLiveUntilTheLastOwner)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!smallEnabled()) GTEST_SKIP() << "Small cache disabled";
        auto owner = pm::empty({}, options(pm::kInt64));
        const auto pointer = owner.data_ptr<pm::Index>();
        auto view = owner.view({1});
        owner = {};
        auto distinct = pm::empty({}, options(pm::kInt64));
        EXPECT_NE(distinct.data_ptr<pm::Index>(), pointer);
        EXPECT_EQ(context->cuda_pool->cachedBytes(), 0);
        distinct = {};
        EXPECT_EQ(context->cuda_pool->cachedBytes(), 8);
        view = {};
        EXPECT_EQ(context->cuda_pool->cachedBytes(), 16);
        auto reused = pm::full({}, pm::Index(99), options(pm::kInt64));
        EXPECT_EQ(reused.data_ptr<pm::Index>(), pointer);
        {
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            context->cuda_pool->trim();
        }
        EXPECT_EQ(reused.item<pm::Index>(), 99);
#endif
    }

#ifdef PLAMATRIX_WITH_CUDA
    struct SmallGate
    {
        std::atomic<bool> allow{false}, timed_out{false};
    };
    void CUDART_CB awaitSmallGate(void* opaque)
    {
        auto& gate = *static_cast<SmallGate*>(opaque);
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!gate.allow.load())
        {
            if (std::chrono::steady_clock::now() >= limit)
            {
                gate.timed_out = true;
                return;
            }
            std::this_thread::yield();
        }
    }
#endif

    TEST_F(TensorCudaSmallCache, PendingSmallBlockWaitsForItsOwnCompletionEvent)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!smallEnabled()) GTEST_SKIP() << "Small cache disabled";
        auto input = pm::empty({8}, options());
        const auto original = input.data_ptr<std::uint8_t>();
        const auto stream = pm::internal::cuda::NativeAccess::stream(*context->execution);
        SmallGate gate;
        std::future<pm::Tensor> pending;
        try
        {
            PLAMATRIX_CHECK_CUDA(cudaLaunchHostFunc(stream, awaitSmallGate, &gate));
            PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(original, 0x4b, 8, stream));
            input = {};
            // Starting the worker and initializing CUDA on its thread can take
            // longer than the observation window on a busy host.
            std::promise<void> entered;
            auto started = entered.get_future();
            pending = std::async(std::launch::async, [&, signal = std::move(entered)]() mutable
            {
                int device = 0;
                PLAMATRIX_CHECK_CUDA(cudaGetDevice(&device));
                auto lock = context->acquire();
                signal.set_value();
                return pm::empty({8}, options());
            });
            EXPECT_EQ(started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
            EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
            gate.allow = true;
            auto fresh = pending.get();
            EXPECT_FALSE(gate.timed_out.load());
            EXPECT_NE(fresh.data_ptr<std::uint8_t>(), original);
            auto completed = pm::empty({8}, options());
            EXPECT_EQ(completed.data_ptr<std::uint8_t>(), original);
            const auto host = completed.cpu();
            for (pm::Index i = 0; i < 8; ++i) EXPECT_EQ(host.data_ptr<std::uint8_t>()[i], 0x4b);
        }
        catch (...)
        {
            gate.allow = true;
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            if (pending.valid()) pending.wait();
            throw;
        }
#endif
    }
}
