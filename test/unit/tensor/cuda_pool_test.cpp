#include <gtest/gtest.h>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <plamatrix/tensor.h>
#include <plamatrix/linalg.h>
#include <plamatrix/internal/cuda/device_guard.h>
#include <plamatrix/internal/tensor/storage.h>
#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/tensor/cuda_pool.h>
#include <plamatrix/internal/core/error_check.h>
#endif

namespace
{
    namespace pm = plamatrix;

    TEST(TensorCudaPool, StatisticsRejectOtherDevices)
    {
        EXPECT_THROW(pm::cudaMemoryStats(pm::kCPU), std::invalid_argument);
        EXPECT_THROW(pm::trimCudaMemory(pm::kCPU), std::invalid_argument);
    }

#ifdef PLAMATRIX_WITH_CUDA
    TEST(TensorCudaPool, StatisticsTrackLiveViewsReuseAndTrim)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        const auto opts = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
        pm::trimCudaMemory();
        const auto before = pm::cudaMemoryStats();
        constexpr std::uint64_t bytes = 2048 * sizeof(pm::Index);
        {
            auto view = pm::empty({2048}, opts).narrow(0, 1, 7);
            const auto active = pm::cudaMemoryStats();
            EXPECT_EQ(active.activeBytes, before.activeBytes + bytes);
            EXPECT_GE(active.peakActiveBytes, active.activeBytes);
            EXPECT_EQ(active.allocations, before.allocations + 1);
            pm::trimCudaMemory();
            view.fill_(17);
            EXPECT_EQ(view.cpu().data_ptr<pm::Index>()[2], 17);
        }
        const auto released = pm::cudaMemoryStats();
        EXPECT_EQ(released.activeBytes, before.activeBytes);
        { auto again = pm::empty({2048}, opts); }
        const auto reused = pm::cudaMemoryStats();
        if (released.cachedBytes >= bytes) EXPECT_GT(reused.cacheHits, released.cacheHits);
        EXPECT_GE(reused.cacheHitRate(), 0);
        EXPECT_LE(reused.cacheHitRate(), 1);
        pm::trimCudaMemory();
        const auto after = pm::cudaMemoryStats();
        EXPECT_EQ(after.activeBytes, before.activeBytes);
        EXPECT_EQ(after.cachedBytes, 0u);
        if (after.poolEnabled) EXPECT_GT(after.trims, before.trims);
        if (reused.cachedBytes) EXPECT_GT(after.evictions, reused.evictions);
    }

    TEST(TensorCudaPool, ShortLivedWorkersReleaseStorageAndHandles)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto opts = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kFloat32);
        const auto baseline = pm::cudaMemoryStats();
        for (int round = 0; round < 3; ++round)
        {
            std::atomic<int> failures{0};
            std::vector<std::thread> workers;
            for (int worker = 0; worker < 4; ++worker)
                workers.emplace_back([&, worker]
                {
                    try
                    {
                        for (int i = 0; i < 12; ++i)
                        {
                            const int n = 128 + ((worker + i) % 4) * 17;
                            auto image = pm::full({n, n + 3}, 2.0, opts);
                            auto reduced = image.matmul(pm::ones({n + 3, 1}, opts));
                            if (reduced.max().item<float>() != 2 * (n + 3)) ++failures;
                        }
                        auto a = pm::zeros({65, 65}, opts);
                        EXPECT_THROW(pm::linalg::solve_ex(a, pm::ones({65}, opts), true, true), std::runtime_error);
                        if (a.matmul(a).sum().item<float>() != 0) ++failures;
                    }
                    catch (...) { ++failures; }
                });
            for (auto& thread : workers) thread.join();
            EXPECT_EQ(failures.load(), 0);
            const auto stats = pm::cudaMemoryStats();
            EXPECT_EQ(stats.activeBytes, baseline.activeBytes);
            EXPECT_LE(stats.cachedBytes, pm::internal::tensor::CudaPool::MAX_CACHED_BYTES);
            EXPECT_GE(stats.lockWaitNanoseconds, baseline.lockWaitNanoseconds);
            RecordProperty("active_bytes", std::to_string(stats.activeBytes));
            RecordProperty("cached_bytes", std::to_string(stats.cachedBytes));
            RecordProperty("peak_active_bytes", std::to_string(stats.peakActiveBytes));
            RecordProperty("contentions", std::to_string(stats.lockContentions - baseline.lockContentions));
            RecordProperty("wait_ns", std::to_string(stats.lockWaitNanoseconds - baseline.lockWaitNanoseconds));
            RecordProperty("cache_hits", std::to_string(stats.cacheHits - baseline.cacheHits));
            RecordProperty("allocations", std::to_string(stats.allocations - baseline.allocations));
        }
    }

    TEST(TensorCudaPool, RestoresDeviceOnSuccessAndFailure)
    {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP();
        int original = -1;
        ASSERT_EQ(cudaGetDevice(&original), cudaSuccess);
        const auto device = pm::Device(pm::kCUDA, count > 1 ? (original + 1) % count : original);
        const auto opts = pm::TensorOptions().device(device).dtype(pm::kFloat32);
        auto zeros = pm::zeros({9, 9}, opts);
        EXPECT_EQ(zeros.matmul(zeros).sum().item<float>(), 0);
        int current = -1;
        ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
        EXPECT_EQ(current, original);
        EXPECT_THROW(pm::linalg::solve_ex(zeros, pm::ones({9}, opts), true, true), std::runtime_error);
        ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
        EXPECT_EQ(current, original);
        EXPECT_THROW(pm::internal::cuda::DeviceGuard(count + 1), std::runtime_error);
        static_cast<void>(cudaGetLastError());
        ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
        EXPECT_EQ(current, original);
    }

    TEST(TensorCudaPool, AlternatingDevicesHaveIndependentStatistics)
    {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) GTEST_SKIP() << "Requires two CUDA devices";
        const pm::Device first(pm::kCUDA, 0), second(pm::kCUDA, 1);
        const auto before = pm::cudaMemoryStats(second);
        for (const auto device : {first, second, first, second})
        {
            const auto x = pm::ones({33, 33}, pm::TensorOptions().device(device).dtype(pm::kFloat32));
            EXPECT_EQ(x.matmul(x).max().item<float>(), 33);
            if (device == first) EXPECT_EQ(pm::cudaMemoryStats(second).activeBytes, before.activeBytes);
        }
        EXPECT_EQ(pm::cudaMemoryStats(second).activeBytes, before.activeBytes);
    }
#endif

    TEST(TensorCudaPool, PrivatePoolTrimPreservesLiveViewsAndDefaultDevicePool)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
        auto context = pm::internal::tensor::contextFor(pm::kCUDA, pm::kInt64);
        pm::Tensor view;
#if CUDART_VERSION >= 11020
        cudaMemPool_t original = nullptr;
        PLAMATRIX_CHECK_CUDA(cudaDeviceGetMemPool(&original, 0));
#endif
        {
            const auto owner = pm::arange(1024, options);
            view = owner.narrow(0, 17, 129);
        }
        for (int repeat = 0; repeat < 12; ++repeat)
        {
            auto temporary = pm::full({8193}, pm::Index(repeat), options);
            auto copied = temporary.clone();
            EXPECT_EQ(copied.select(0, 8192).item<pm::Index>(), repeat);
        }
        {
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            ASSERT_TRUE(context->cuda_pool);
            if (context->cuda_pool->enabled())
            {
                const auto before = context->cuda_pool->reservedBytes();
                EXPECT_GT(before, 0);
                context->cuda_pool->trim();
                EXPECT_LE(context->cuda_pool->reservedBytes(), before);
            }
        }
        const auto host = view.cpu();
        for (pm::Index i = 0; i < host.numel(); ++i) EXPECT_EQ(host.data_ptr<pm::Index>()[i], i + 17);
#if CUDART_VERSION >= 11020
        cudaMemPool_t after = nullptr;
        PLAMATRIX_CHECK_CUDA(cudaDeviceGetMemPool(&after, 0));
        EXPECT_EQ(after, original);
#endif
#else
        GTEST_SKIP() << "CUDA not built";
#endif
    }

    TEST(TensorCudaPool, ConcurrentOwnersRecycleAndCloneAcrossDtypes)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        std::atomic<int> failed{0};
        std::vector<std::thread> threads;
        for (int worker = 0; worker < 4; ++worker)
            threads.emplace_back([&, worker]
            {
                try
                {
                    const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
                    for (int repeat = 0; repeat < 10; ++repeat)
                    {
                        const auto input = pm::arange(513, options).add(worker + repeat);
                        const auto copy = input.clone().to(pm::kInt32).to(pm::kInt64).cpu();
                        for (pm::Index i = 0; i < copy.numel(); ++i)
                            if (copy.data_ptr<pm::Index>()[i] != i + worker + repeat) ++failed;
                    }
                }
                catch (...) { ++failed; }
            });
        for (auto& thread : threads) thread.join();
        EXPECT_EQ(failed.load(), 0);
    }

    TEST(TensorCudaPool, EmptyAllocationIsReadyForNativeStreamConsumer)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        auto input = pm::empty({33}, pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64));
        std::vector<pm::Index> values(33, 12345);
        cudaStream_t stream = nullptr;
        PLAMATRIX_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try
        {
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(input.data_ptr<pm::Index>(), values.data(),
                values.size() * sizeof(pm::Index), cudaMemcpyHostToDevice, stream));
            PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        catch (...)
        {
            static_cast<void>(cudaStreamDestroy(stream));
            throw;
        }
        PLAMATRIX_CHECK_CUDA(cudaStreamDestroy(stream));
        const auto host = input.cpu();
        for (pm::Index i = 0; i < 33; ++i) EXPECT_EQ(host.data_ptr<pm::Index>()[i], 12345);
#else
        GTEST_SKIP() << "CUDA not built";
#endif
    }

    TEST(TensorCudaPool, IndexStatusReusesMappedHostBufferAndRecoversAfterInvalidIndex)
    {
#ifdef PLAMATRIX_WITH_CUDA
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
        const auto input = pm::full({1, 257}, pm::Index(91), options);
        const auto valid = pm::full({1, 8193}, pm::Index(256), options);
        const auto invalid = pm::full({1, 8193}, std::numeric_limits<pm::Index>::max(), options);
        const auto context = pm::internal::tensor::Access::storage(input).context;
        EXPECT_EQ(input.gather(1, valid).select(1, 8192).item<pm::Index>(), 91);
        EXPECT_TRUE(context->index_status_mapping_checked);
        auto* status = context->index_host_status.get();
        if (context->index_mapped_status)
        {
            ASSERT_NE(status, nullptr);
            unsigned flags = 0;
            PLAMATRIX_CHECK_CUDA(cudaHostGetFlags(&flags, status));
            EXPECT_EQ(flags & cudaHostAllocWriteCombined, 0u);
            cudaPointerAttributes attributes{};
            PLAMATRIX_CHECK_CUDA(cudaPointerGetAttributes(&attributes, status));
            EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
        }
        else EXPECT_EQ(status, nullptr);
        for (int repeat = 0; repeat < 4; ++repeat)
        {
            EXPECT_THROW(input.gather(1, invalid), std::out_of_range);
            EXPECT_EQ(input.gather(1, valid).select(1, 8192).item<pm::Index>(), 91);
            EXPECT_EQ(context->index_host_status.get(), status);
            if (status) EXPECT_EQ(*status, 0);
        }
#else
        GTEST_SKIP() << "CUDA not built";
#endif
    }

    TEST(TensorCudaPool, ConcurrentIndexStatusChecksDoNotLeakErrorsBetweenCalls)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int worker = 0; worker < 4; ++worker)
            threads.emplace_back([&, worker]
            {
                try
                {
                    const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
                    const auto input = pm::full({1, 257}, pm::Index(31 + worker), options);
                    const auto valid = pm::full({8193}, pm::Index(256), options);
                    const auto invalid = pm::full({8193}, pm::Index(-1), options);
                    for (int repeat = 0; repeat < 5; ++repeat)
                    {
                        bool rejected = false;
                        try { input.index_select(1, invalid); }
                        catch (const std::out_of_range&) { rejected = true; }
                        if (!rejected) ++failures;
                        if (input.index_select(1, valid).select(1, 8192).item<pm::Index>() != 31 + worker)
                            ++failures;
                    }
                }
                catch (...) { ++failures; }
            });
        for (auto& thread : threads) thread.join();
        EXPECT_EQ(failures.load(), 0);
    }

    TEST(TensorCudaPool, IndexStatusCoversLastBlockGridStrideTailAndChangingOutputSizes)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        constexpr pm::Index LENGTH = 1048593;
        const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
        const auto input = pm::full({1, 257}, pm::Index(57), options);
        std::vector<pm::Index> ids(static_cast<std::size_t>(LENGTH), 0);
        const auto upload = [&]
        {
            return pm::from_blob(ids.data(), {1, LENGTH}, options.device(pm::kCPU)).to(pm::kCUDA);
        };
        for (const pm::Index position : {pm::Index(1048575), LENGTH - 1})
        {
            ids[static_cast<std::size_t>(position)] = std::numeric_limits<pm::Index>::max();
            const auto invalid = upload();
            EXPECT_THROW(input.gather(1, invalid), std::out_of_range);
            const auto small = pm::zeros({1, 5}, options);
            EXPECT_EQ(input.gather(1, small).select(1, 4).item<pm::Index>(), 57);
            ids[static_cast<std::size_t>(position)] = 0;
            EXPECT_EQ(input.gather(1, upload()).select(1, LENGTH - 1).item<pm::Index>(), 57);
        }
    }

    TEST(TensorCudaPool, HighRankGatherAndCastKeepTemporaryMetadataAlive)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kInt64);
        for (const std::size_t rank : {std::size_t(3), std::size_t(1700), std::size_t(7)})
        {
            const std::vector<pm::Index> shape(rank, 1);
            const auto input = pm::full(shape, pm::Index(123), options);
            const auto index = pm::zeros(shape, options);
            EXPECT_EQ(input.gather(static_cast<pm::Index>(rank - 1), index).item<pm::Index>(), 123);
            EXPECT_EQ(input.to(pm::kInt32).item<std::int32_t>(), 123);
        }
    }
}
