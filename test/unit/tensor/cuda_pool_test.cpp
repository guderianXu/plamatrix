#include <gtest/gtest.h>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>
#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/tensor/cuda_pool.h>
#include <plamatrix/internal/core/error_check.h>
#endif

namespace
{
    namespace pm = plamatrix;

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
