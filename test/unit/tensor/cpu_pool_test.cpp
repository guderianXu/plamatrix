#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include <plamatrix/internal/tensor/cpu_pool.h>
#include <plamatrix/internal/tensor/storage.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    using pm::internal::tensor::CpuPool;

    TEST(TensorCpuPool, ExactSizeReuseAndTrimPreserveLiveAllocation)
    {
        CpuPool pool;
        if (!pool.enabled()) GTEST_SKIP() << "CPU cache disabled";
        auto* live = static_cast<unsigned char*>(pool.allocate(8193));
        std::memset(live, 97, 8193);
        auto* first = pool.allocate(8193);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(first) % 32, 0u);
        pool.release(first, 8193);
        EXPECT_EQ(pool.cachedBytes(), 8193u);
        auto* different = pool.allocate(8194);
        EXPECT_NE(different, first);
        auto* reused = pool.allocate(8193);
        EXPECT_EQ(reused, first);
        EXPECT_EQ(pool.cachedBytes(), 0u);
        pool.release(reused, 8193);
        pool.release(different, 8194);
        EXPECT_EQ(pool.cachedBytes(), 8193u + 8194u);
        pool.trim();
        EXPECT_EQ(pool.cachedBytes(), 0u);
        for (std::size_t i = 0; i < 8193; ++i) EXPECT_EQ(live[i], 97);
        pool.release(live, 8193);
    }

    TEST(TensorCpuPool, RetainedBytesAreBoundedAndThresholdRequestsStayUncached)
    {
        CpuPool pool;
        EXPECT_EQ(pool.allocate(0), nullptr);
        pool.release(nullptr, 0);
        for (const auto bytes : {CpuPool::MIN_BLOCK_BYTES - 1, CpuPool::MAX_BLOCK_BYTES + 1})
        {
            auto* pointer = pool.allocate(bytes);
            pool.release(pointer, bytes);
            EXPECT_EQ(pool.cachedBytes(), 0u);
        }
        std::vector<void*> blocks;
        for (int i = 0; i < 5; ++i) blocks.push_back(pool.allocate(CpuPool::MAX_BLOCK_BYTES));
        for (auto* pointer : blocks) pool.release(pointer, CpuPool::MAX_BLOCK_BYTES);
        EXPECT_EQ(pool.cachedBytes(), pool.enabled() ? CpuPool::MAX_CACHED_BYTES : 0u);
        auto* smaller = pool.allocate(CpuPool::MIN_BLOCK_BYTES);
        pool.release(smaller, CpuPool::MIN_BLOCK_BYTES);
        EXPECT_LE(pool.cachedBytes(), CpuPool::MAX_CACHED_BYTES);
        auto* reused = pool.allocate(CpuPool::MIN_BLOCK_BYTES);
        if (pool.enabled()) EXPECT_EQ(reused, smaller);
        pool.release(reused, CpuPool::MIN_BLOCK_BYTES);
        pool.trim();
        EXPECT_EQ(pool.cachedBytes(), 0u);
    }

    TEST(TensorCpuPool, ViewsClonesConversionsAndBorrowedBuffersKeepTheirOwners)
    {
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
        auto owner = pm::arange(8193, options);
        auto view = owner.narrow(0, 17, 4097);
        owner = {};
        for (int i = 0; i < 8; ++i)
        {
            const auto scratch = pm::full({8193}, pm::Index(-19), options);
            EXPECT_EQ(scratch.select(0, 0).item<pm::Index>(), -19);
        }
        const auto copy = view.clone().to(pm::kInt32).to(pm::kInt64);
        for (pm::Index i = 0; i < view.numel(); ++i)
        {
            EXPECT_EQ(view.data_ptr<pm::Index>()[i], i + 17);
            EXPECT_EQ(copy.data_ptr<pm::Index>()[i], i + 17);
        }
        const auto context = pm::internal::tensor::Access::storage(view).context;
        ASSERT_TRUE(context->cpu_pool);
        context->cpu_pool->trim();
        EXPECT_EQ(view.data_ptr<pm::Index>()[4096], 4113);
        std::vector<pm::Index> values(8193, 37);
        {
            auto borrowed = pm::from_blob(values.data(), {8193}, options);
            auto alias = borrowed.narrow(0, 17, 4097);
            alias.fill_(pm::Index(41));
        }
        EXPECT_EQ(values[0], 37);
        EXPECT_EQ(values[17], 41);
        EXPECT_EQ(values[8192], 37);
    }

    TEST(TensorCpuPool, ContextOutlivesTensorAndReleasesItsCacheAfterFinalOwner)
    {
        auto context = std::make_shared<pm::internal::tensor::Context>();
        context->execution = pm::internal::ExecutionContext::createShared({pm::internal::Backend::Cpu, 0});
        auto tensor = pm::internal::tensor::Access::make(
            std::make_shared<pm::internal::tensor::Storage>(context, pm::kInt64, 8193), {8193});
        tensor.fill_(pm::Index(73));
        std::weak_ptr<CpuPool> pool = context->cpu_pool;
        context.reset();
        EXPECT_FALSE(pool.expired());
        EXPECT_EQ(tensor.select(0, 8192).item<pm::Index>(), 73);
        tensor = {};
        EXPECT_TRUE(pool.expired());
    }

    TEST(TensorCpuPool, ConcurrentRecyclePreservesMixedDtypeCopies)
    {
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int worker = 0; worker < 4; ++worker)
            threads.emplace_back([&, worker]
            {
                try
                {
                    const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
                    for (int repeat = 0; repeat < 24; ++repeat)
                    {
                        const auto value = worker * 31 + repeat;
                        const auto source = pm::full({4097 + worker}, pm::Index(value), options);
                        const auto copy = source.clone().to(pm::kUInt8).to(pm::kInt64);
                        for (pm::Index i = 0; i < copy.numel(); ++i)
                            if (copy.data_ptr<pm::Index>()[i] != value) ++failures;
                    }
                }
                catch (...) { ++failures; }
            });
        for (auto& thread : threads) thread.join();
        EXPECT_EQ(failures.load(), 0);
    }
}
