#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>
#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/tensor/cuda_pool.h>
#endif

namespace
{
    namespace pm = plamatrix;
    class TensorCudaCache : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(pm::kCUDA, pm::kUInt8)) GTEST_SKIP();
#ifdef PLAMATRIX_WITH_CUDA
            auto initial = pm::empty({1}, options());
            auto context = pm::internal::tensor::Access::storage(initial).context;
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            context->cuda_pool->trim();
            {
                auto warm = pm::empty({4096}, options());
            }
            if (context->cuda_pool->cachedBytes() == 0) GTEST_SKIP() << "Ready cache disabled/unavailable";
            initial = {};
            context->cuda_pool->trim();
#endif
        }
        pm::TensorOptions options(pm::ScalarType type = pm::kUInt8) const
        {
            return pm::TensorOptions().device(pm::kCUDA).dtype(type);
        }
    };

    TEST_F(TensorCudaCache, InternalBucketsKeepLogicalLengths)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto input = pm::ones({1100}, options(pm::kFloat32));
        const auto before = pm::cudaMemoryStats();
        auto a = input.narrow(0, 0, 1025).mul(2);
        const auto capacity = pm::internal::tensor::Access::storage(a).cuda_capacity;
        EXPECT_GE(capacity, 4100u);
        EXPECT_LE(capacity, 4608u);
        EXPECT_EQ(pm::cudaMemoryStats().activeBytes, before.activeBytes + 4100);
        a = {};
        const auto released = pm::cudaMemoryStats();
        EXPECT_EQ(released.activeBytes, before.activeBytes);
        const auto b = input.narrow(0, 0, 1027).mul(3);
        if (capacity >= 4108) EXPECT_GT(pm::cudaMemoryStats().cacheHits, released.cacheHits);
        EXPECT_EQ(b.numel(), 1027);
        const auto host = b.cpu();
        EXPECT_EQ(host.data_ptr<float>()[1026], 3.0f);
#endif
    }

    TEST_F(TensorCudaCache, ConcurrentVariableShapesReleaseAllStorage)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto base = pm::cudaMemoryStats().activeBytes;
        for (int workers : {1, 2, 4, 8})
        {
            std::vector<std::future<bool>> jobs;
            for (int j = 0; j < workers; ++j)
                jobs.emplace_back(std::async(std::launch::async, [this, j]()
                {
                    for (int i = 0; i < 16; ++i)
                    {
                        const int size = 1025 + 13 * j + i;
                        auto x = pm::full({size}, i, options(pm::kFloat32));
                        const auto value = x.mul(2).add(j).cpu();
                        if (value.data_ptr<float>()[size - 1] != 2 * i + j) return false;
                    }
                    return true;
                }));
            for (auto& job : jobs) EXPECT_TRUE(job.get());
            EXPECT_EQ(pm::cudaMemoryStats().activeBytes, base);
        }
    }

    TEST_F(TensorCudaCache, ExactSizesPreserveLiveViewsAndAreReadyForNativeStreams)
    {
#ifdef PLAMATRIX_WITH_CUDA
        constexpr pm::Index BYTES = 16384;
        auto owner = pm::empty({BYTES}, options());
        auto* original = owner.data_ptr<std::uint8_t>();
        auto context = pm::internal::tensor::Access::storage(owner).context;
        auto view = owner.narrow(0, 1, BYTES - 2);
        owner = {};
        auto distinct = pm::empty({BYTES}, options());
        EXPECT_NE(distinct.data_ptr<std::uint8_t>(), original);
        EXPECT_EQ(context->cuda_pool->cachedBytes(), 0);
        distinct = {};
        view = {};
        EXPECT_EQ(context->cuda_pool->cachedBytes(), 2 * BYTES);
        auto reused = pm::empty({BYTES / 8}, options(pm::kInt64));
        EXPECT_EQ(static_cast<void*>(reused.data_ptr<pm::Index>()), original);
        // Exact byte matching: a smaller logical request cannot consume the remaining block.
        auto smaller = pm::empty({BYTES - 4}, options());
        EXPECT_EQ(context->cuda_pool->cachedBytes(), BYTES);
        std::vector<pm::Index> values(BYTES / 8, (pm::Index(1) << 54) + 17);
        cudaStream_t native = nullptr;
        PLAMATRIX_CHECK_CUDA(cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
        try
        {
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(reused.data_ptr<pm::Index>(), values.data(), BYTES,
                cudaMemcpyHostToDevice, native));
            PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(native));
        }
        catch (...)
        {
            static_cast<void>(cudaStreamDestroy(native));
            throw;
        }
        PLAMATRIX_CHECK_CUDA(cudaStreamDestroy(native));
        {
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            context->cuda_pool->trim();
            EXPECT_EQ(context->cuda_pool->cachedBytes(), 0);
        }
        const auto host = reused.cpu();
        for (pm::Index i = 0; i < host.numel(); ++i) EXPECT_EQ(host.data_ptr<pm::Index>()[i], values[i]);
#endif
    }

    TEST_F(TensorCudaCache, CachedPayloadAndBlockCountsAreBounded)
    {
#ifdef PLAMATRIX_WITH_CUDA
        using Pool = pm::internal::tensor::CudaPool;
        auto live = pm::full({2048}, pm::Index(73), options(pm::kInt64));
        auto context = pm::internal::tensor::Access::storage(live).context;
        std::vector<pm::Tensor> blocks;
        for (int i = 0; i < 5; ++i) blocks.push_back(pm::empty({Pool::MAX_BLOCK_BYTES}, options()));
        blocks.clear();
        EXPECT_EQ(context->cuda_pool->cachedBytes(), Pool::MAX_CACHED_BYTES);
        {
            auto small = pm::empty({8}, options());
        }
        EXPECT_EQ(context->cuda_pool->cachedBytes(), Pool::MAX_CACHED_BYTES);
        {
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            context->cuda_pool->trim();
        }
        for (std::size_t i = 0; i < Pool::MAX_CACHED_BLOCKS + 1; ++i)
            blocks.push_back(pm::empty({Pool::MIN_BLOCK_BYTES}, options()));
        blocks.clear();
        const auto retained = Pool::MAX_CACHED_BLOCKS * Pool::MIN_BLOCK_BYTES;
        EXPECT_EQ(context->cuda_pool->cachedBytes(), retained);
        {
            auto small = pm::empty({Pool::MIN_BLOCK_BYTES - 4}, options());
        }
        {
            auto large = pm::empty({Pool::MAX_BLOCK_BYTES + 4}, options());
        }
        EXPECT_EQ(context->cuda_pool->cachedBytes(), retained);
        const auto host = live.cpu();
        EXPECT_EQ(host.data_ptr<pm::Index>()[0], 73);
        EXPECT_EQ(host.data_ptr<pm::Index>()[2047], 73);
#endif
    }

#ifdef PLAMATRIX_WITH_CUDA
    struct Gate
    {
        std::atomic<bool> allow{false}, timed_out{false};
    };
    void CUDART_CB awaitGate(void* opaque)
    {
        auto& gate = *static_cast<Gate*>(opaque);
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

    TEST_F(TensorCudaCache, PendingStreamAccessIsNotRecycledBeforeItsEventCompletes)
    {
#ifdef PLAMATRIX_WITH_CUDA
        constexpr pm::Index BYTES = 16384;
        auto input = pm::empty({BYTES}, options());
        auto* original = input.data_ptr<std::uint8_t>();
        auto context = pm::internal::tensor::Access::storage(input).context;
        const auto stream = pm::internal::cuda::NativeAccess::stream(*context->execution);
        Gate gate;
        std::future<pm::Tensor> pending;
        try
        {
            PLAMATRIX_CHECK_CUDA(cudaLaunchHostFunc(stream, awaitGate, &gate));
            PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(original, 0x4b, BYTES, stream));
            input = {}; // Pending Context work requires a completion event before this block can be returned.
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
                return pm::empty({BYTES}, options());
            });
            EXPECT_EQ(started.wait_for(std::chrono::seconds(2)), std::future_status::ready);
            EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
            gate.allow = true;
            auto fresh = pending.get();
            EXPECT_FALSE(gate.timed_out.load());
            EXPECT_NE(fresh.data_ptr<std::uint8_t>(), original);
            auto completed = pm::empty({BYTES}, options());
            EXPECT_EQ(completed.data_ptr<std::uint8_t>(), original);
            const auto host = completed.cpu();
            EXPECT_EQ(host.data_ptr<std::uint8_t>()[0], 0x4b);
            EXPECT_EQ(host.data_ptr<std::uint8_t>()[BYTES - 1], 0x4b);
        }
        catch (...)
        {
            gate.allow = true;
            static_cast<void>(cudaStreamSynchronize(stream));
            if (pending.valid()) pending.wait();
            throw;
        }
#endif
    }
}
