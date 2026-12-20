#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/internal/ops/candidates.h>
#include <plamatrix/internal/ops/indexing.h>
#include <plamatrix/tensor.h>

#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/cuda/native.h>

namespace
{
    namespace pm = plamatrix;
    namespace impl = pm::internal;

    std::shared_ptr<impl::tensor::Context> isolatedContext()
    {
        auto context = std::make_shared<impl::tensor::Context>();
        context->execution = impl::ExecutionContext::createShared({impl::Backend::Cuda, 0});
        return context;
    }

    pm::Tensor maskOn(const std::shared_ptr<impl::tensor::Context>& context, pm::Index n, int rate)
    {
        auto host = pm::empty({n}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kBool));
        for (pm::Index i = 0; i < n; ++i) host.data_ptr<bool>()[i] = i % 100 < rate;
        auto storage = std::make_shared<impl::tensor::Storage>(context, pm::kBool, n);
        storage->upload(host.data_ptr<bool>());
        return impl::tensor::Access::make(std::move(storage), {n});
    }

    void checkCompact(const pm::Tensor& mask, int rate)
    {
        const auto options = mask.options().dtype(pm::kInt64);
        auto indices = pm::empty({mask.numel()}, options), count = pm::empty({}, options);
        impl::candidates::compact(mask, indices, count);
        auto host = indices.cpu();
        pm::Index selected = 0;
        for (pm::Index i = 0; i < mask.numel(); ++i)
        {
            if (i % 100 < rate) EXPECT_EQ(host.data_ptr<pm::Index>()[selected++], i);
        }
        EXPECT_EQ(count.item<pm::Index>(), selected);
        for (pm::Index i = selected; i < mask.numel(); ++i)
            EXPECT_EQ(host.data_ptr<pm::Index>()[i], -1);
    }

    TEST(TensorCudaCompaction, StableIndicesCountAndTailAcrossDensitiesAndGrowth)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kBool)) GTEST_SKIP();
        const auto context = isolatedContext();
        for (const pm::Index n : {1, 32, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65537, 33})
        {
            for (const int rate : {0, 1, 50, 100}) checkCompact(maskOn(context, n, rate), rate);
        }
    }

    TEST(TensorCudaCompaction, CacheReusesStorageAndRetainsExecutionUntilLastLease)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kBool)) GTEST_SKIP();
        auto context = isolatedContext();
        std::weak_ptr<impl::ExecutionContext> execution = context->execution;
        checkCompact(maskOn(context, 129, 50), 50);
        const auto workspace = context->compaction_scratch.get();
        ASSERT_NE(workspace, nullptr);
        checkCompact(maskOn(context, 1048576, 1), 1);
        EXPECT_EQ(context->compaction_scratch.get(), workspace);
        const auto capacity = workspace->capacityBytes();
        void* const data = workspace->data();
        for (int repeat = 0; repeat < 4; ++repeat)
        {
            checkCompact(maskOn(context, 128, repeat == 0 ? 0 : 100), repeat == 0 ? 0 : 100);
            EXPECT_EQ(workspace->capacityBytes(), capacity);
            EXPECT_EQ(workspace->data(), data);
        }
        EXPECT_LE(capacity, 16 * 1024 * 1024);
        auto lease = context->compaction_scratch;
        context.reset();
        EXPECT_FALSE(execution.expired());
        lease.reset();
        EXPECT_TRUE(execution.expired());
    }

    TEST(TensorCudaCompaction, SeparateContextsOwnSeparateStreamsAndRejectForeignScratch)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kBool)) GTEST_SKIP();
        const auto first = isolatedContext(), second = isolatedContext();
        EXPECT_NE(impl::cuda::NativeAccess::stream(*first->execution),
            impl::cuda::NativeAccess::stream(*second->execution));
        checkCompact(maskOn(first, 257, 50), 50);
        checkCompact(maskOn(second, 257, 1), 1);
        EXPECT_NE(first->compaction_scratch->data(), second->compaction_scratch->data());
        auto original = first->compaction_scratch;
        first->compaction_scratch = second->compaction_scratch;
        const auto mask = maskOn(first, 129, 50);
        auto indices = pm::empty({129}, mask.options().dtype(pm::kInt64));
        auto count = pm::empty({}, indices.options());
        EXPECT_THROW(impl::candidates::compact(mask, indices, count), std::logic_error);
        EXPECT_EQ(first->compaction_scratch, nullptr);
        checkCompact(mask, 50);
        checkCompact(maskOn(second, 129, 100), 100);
        EXPECT_NE(first->compaction_scratch, original);
    }

    TEST(TensorCudaCompaction, RejectsInvalidOutputsWithoutPoisoningCache)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kBool)) GTEST_SKIP();
        const auto context = isolatedContext();
        const auto mask = maskOn(context, 129, 50);
        checkCompact(mask, 50);
        auto workspace = context->compaction_scratch;
        auto indices = pm::empty({128}, mask.options().dtype(pm::kInt64));
        auto count = pm::empty({}, indices.options());
        EXPECT_THROW(impl::candidates::compact(mask, indices, count), std::invalid_argument);
        indices = pm::empty({129}, indices.options());
        auto alias = indices.narrow(0, 0, 1);
        EXPECT_THROW(impl::candidates::compact(mask, indices, alias), std::invalid_argument);
        EXPECT_EQ(context->compaction_scratch, workspace);
        checkCompact(mask, 50);
    }

    TEST(TensorCudaCompaction, ConcurrentPublicCallsKeepCountsAndCandidatesIndependent)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kBool)) GTEST_SKIP();
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int worker = 0; worker < 4; ++worker)
        {
            threads.emplace_back([&, worker]
            {
                try
                {
                    const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kBool);
                    for (int repeat = 0; repeat < 5; ++repeat)
                    {
                        const pm::Index n = 127 + repeat * 65 + worker;
                        auto host = pm::empty({n}, options);
                        pm::Index expected = 0;
                        for (pm::Index i = 0; i < n; ++i)
                        {
                            host.data_ptr<bool>()[i] = i % 4 == worker;
                            expected += i % 4 == worker;
                        }
                        const auto mask = host.to(pm::kCUDA);
                        const auto result = mask.nonzero().cpu();
                        if (result.size(0) != expected)
                        {
                            ++failures;
                            continue;
                        }
                        for (pm::Index i = 0; i < expected; ++i)
                            if (result.data_ptr<pm::Index>()[i] != worker + i * 4) ++failures;
                        const auto fixed = pm::nonzero_static(mask, n).cpu();
                        for (pm::Index i = expected; i < n; ++i)
                            if (fixed.data_ptr<pm::Index>()[i] != -1) ++failures;
                    }
                }
                catch (...)
                {
                    ++failures;
                }
            });
        }
        for (auto& thread : threads) thread.join();
        EXPECT_EQ(failures.load(), 0);
    }
}
#endif
