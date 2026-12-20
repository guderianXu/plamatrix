#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <tuple>

#include <gtest/gtest.h>
#include <plamatrix/internal/ops/batch.h>
#include <plamatrix/internal/tensor/storage.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    namespace batch = pm::internal::batch;

    constexpr pm::ScalarType contractType()
    {
#ifdef PLAMATRIX_USE_FLOAT
        return pm::kFloat32;
#else
        return pm::kFloat64;
#endif
    }

    class TensorBatchTest : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::TensorOptions options() const
        {
            return pm::TensorOptions().device(std::get<0>(GetParam())).dtype(std::get<1>(GetParam()));
        }
        void SetUp() override
        {
            if (!pm::isAvailable(std::get<0>(GetParam()), std::get<1>(GetParam())))
                GTEST_SKIP();
        }
    };

    TEST_P(TensorBatchTest, SnapshotStridedInputsAndBranchingOutliveBuilder)
    {
        auto source = pm::arange(30, options()).view({5, 6});
        auto input = source.narrow(1, 1, 3).transpose(0, 1);
        const auto scale = pm::full({}, 0.25, options());
        const auto reference = ((input + scale) * scale + input).cpu();
        pm::TensorBatchJob job;
        {
            pm::TensorBatch graph;
            auto x = graph.input(input), y = graph.input(scale);
            auto a = graph.add(x, y), b = graph.mul(a, y), c = graph.add(b, x);
            job = graph.submit({c, x, a});
        }
        source.fill_(99);
        input = {};
        source = {};
        auto result = job.wait();
        const auto actual = result[0].cpu();
        EXPECT_EQ(actual.sizes(), reference.sizes());
        const auto bytes = actual.numel() * (actual.dtype() == pm::kFloat32 ? sizeof(float) : sizeof(double));
        const auto pointer = [](const pm::Tensor& tensor) -> const void*
        {
            return tensor.dtype() == pm::kFloat32 ? static_cast<const void*>(tensor.data_ptr<float>())
                                                  : static_cast<const void*>(tensor.data_ptr<double>());
        };
        EXPECT_EQ(std::memcmp(pointer(actual), pointer(reference), static_cast<std::size_t>(bytes)), 0);
        EXPECT_TRUE(job.ready());
        EXPECT_FALSE(job.cancel());
        EXPECT_EQ(pointer(job.wait()[0]), pointer(result[0]));
        EXPECT_NE(pointer(result[1].cpu()), pointer(actual));
    }

    TEST_P(TensorBatchTest, FusedSubtractSquareBranchesAndRepeatedStreamJobs)
    {
        const auto x = pm::arange(2049, options());
        pm::TensorStream stream(x.device());
        pm::TensorBatch graph;
        const auto a = graph.input(x);
        const auto b = graph.input(pm::full({}, 3, options()));
        const auto delta = graph.sub(b, a);
        const auto squared = graph.mul(delta, delta);
        const auto branch = graph.sub(squared, delta);
        auto one = graph.submit({branch, delta}, stream);
        auto two = graph.submit({squared}, stream);
        const auto second = two.wait();
        const auto first = one.wait();
        const auto d = first[1].cpu().to(pm::kInt64);
        const auto y = first[0].cpu().to(pm::kInt64);
        const auto z = second[0].cpu().to(pm::kInt64);
        for (pm::Index i = 0; i < x.numel(); ++i)
        {
            const auto diff = 3 - i;
            ASSERT_EQ(d.data_ptr<pm::Index>()[i], diff);
            ASSERT_EQ(y.data_ptr<pm::Index>()[i], diff * diff - diff);
            ASSERT_EQ(z.data_ptr<pm::Index>()[i], diff * diff);
        }
        pm::TensorBatch simple;
        const auto s = simple.input(x);
        const auto delta2 = simple.sub(s, simple.input(pm::full({}, 3, options())));
        const auto result = simple.submit({simple.mul(delta2, delta2)}, stream).wait();
        EXPECT_EQ(result[0].select(0, 5).item<double>(), 4.0);
        if (x.is_cuda())
        {
            const pm::TensorStream host(pm::kCPU);
            EXPECT_THROW(simple.submit({delta2}, host), std::invalid_argument);
        }
    }

    TEST_P(TensorBatchTest, ReusableGraphMultipleJobsAndEmptyOutput)
    {
        auto x = pm::full({257}, 2, options());
        pm::TensorBatch graph;
        auto a = graph.input(x), value = a;
        for (int i = 0; i < 32; ++i)
            value = graph.add(value, a);
        auto first = graph.submit({value});
        x.fill_(3);
        auto second = graph.submit({value});
        auto moved = std::move(first);
        EXPECT_FALSE(first.ready());
        EXPECT_THROW(first.wait(), std::logic_error);
        EXPECT_EQ(moved.wait()[0].sum().item<double>(), 66.0 * 257);
        EXPECT_EQ(second.wait()[0].sum().item<double>(), 99.0 * 257);
        pm::TensorBatch empty;
        auto e = empty.input(pm::empty({0, 2}, options()));
        auto s = empty.input(pm::full({}, 1, options()));
        EXPECT_EQ(empty.submit({empty.mul(e, s)}).wait()[0].numel(), 0);
    }

    TEST_P(TensorBatchTest, CancellationDoesNotExposeOutputsAndDestructionDrains)
    {
        pm::TensorBatch graph;
        auto x = graph.input(pm::full({65537}, 1, options()));
        for (int i = 0; i < 32; ++i)
            x = graph.add(x, x);
        {
            auto job = graph.submit({x});
            EXPECT_TRUE(job.cancel());
            EXPECT_THROW(job.wait(), pm::TensorBatchCancelled);
            EXPECT_TRUE(job.ready());
            EXPECT_THROW(job.wait(), pm::TensorBatchCancelled);
        }
        {
            auto discarded = graph.submit({x});
        }
        EXPECT_EQ(graph.submit({x}).wait()[0].select(0, 0).item<double>(), 4294967296.0);
    }

    TEST(TensorBatchContract, RejectsForeignTokensTypesShapesAndLimits)
    {
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(contractType());
        pm::TensorBatch a, b;
        const auto x = a.input(pm::ones({2, 3}, options));
        const auto y = b.input(pm::ones({2, 3}, options));
        EXPECT_THROW(a.add(x, y), std::invalid_argument);
        EXPECT_THROW(a.submit({}), std::invalid_argument);
        EXPECT_THROW(a.submit({{}}), std::invalid_argument);
        EXPECT_THROW(a.input(pm::ones({1}, options.dtype(pm::kInt64))), std::invalid_argument);
#if defined(PLAMATRIX_USE_FLOAT) && defined(PLAMATRIX_USE_DOUBLE)
        EXPECT_THROW(a.input(pm::ones({1}, options.dtype(pm::kFloat64))), std::invalid_argument);
#endif
        const auto bad = a.input(pm::ones({2, 1}, options));
        EXPECT_THROW(a.add(x, bad), std::invalid_argument);
        pm::TensorBatch tiny(3);
        EXPECT_THROW(tiny.input(pm::ones({1}, options)), std::length_error);
        pm::TensorBatch limit;
        auto value = limit.input(pm::ones({1}, options));
        for (int i = 0; i < 64; ++i)
            value = limit.add(value, value);
        EXPECT_THROW(limit.mul(value, value), std::length_error);
        auto moved = std::move(a);
        EXPECT_NO_THROW(moved.submit({x}).wait());
        EXPECT_THROW(a.input(pm::ones({1}, options)), std::logic_error);
    }

#ifndef PLAMATRIX_BUILD_SHARED
    // Fault injection inspects private storage; these symbols are intentionally not exported by a DLL.
    struct Probe final : batch::Completion
    {
        std::weak_ptr<pm::internal::tensor::Storage> storage;
        std::atomic<int> waits{0};
        bool fail = false;
        bool ready() const override
        {
            return false;
        }
        void wait() override
        {
            EXPECT_FALSE(storage.expired());
            ++waits;
            if (fail)
                throw std::domain_error("Injected completion failure");
        }
    };

    pm::TensorBatchJob probeJob(const std::shared_ptr<Probe>& completion, std::exception_ptr error = {})
    {
        auto storage = std::make_shared<pm::internal::tensor::Storage>(
            pm::internal::tensor::contextFor(pm::kCPU, contractType()), contractType(), 1);
        completion->storage = storage;
        batch::Work work;
        work.values.push_back(pm::internal::tensor::Access::make(std::move(storage), {1}));
        return batch::Access::make(std::move(work), completion, error);
    }

    TEST(TensorBatchContract, CompletionErrorsWinOverCancellationAndRepeat)
    {
        auto completion = std::make_shared<Probe>();
        completion->fail = true;
        auto job = probeJob(completion);
        EXPECT_TRUE(job.cancel());
        EXPECT_THROW(job.wait(), std::domain_error);
        EXPECT_THROW(job.wait(), std::domain_error);
        EXPECT_EQ(completion->waits, 1);
        EXPECT_TRUE(completion->storage.expired());
        EXPECT_FALSE(job.cancel());
        auto launch = std::make_shared<Probe>();
        auto failed = probeJob(launch, std::make_exception_ptr(std::overflow_error("Injected launch failure")));
        EXPECT_TRUE(failed.ready());
        failed.cancel();
        EXPECT_THROW(failed.wait(), std::overflow_error);
        EXPECT_EQ(launch->waits, 1);
    }

    TEST(TensorBatchContract, DestructorAndMoveAssignmentDrainUndeliveredWork)
    {
        auto a = std::make_shared<Probe>(), b = std::make_shared<Probe>();
        {
            auto first = probeJob(a);
            auto second = probeJob(b);
            first = std::move(second);
            EXPECT_EQ(a->waits, 1);
            EXPECT_TRUE(a->storage.expired());
        }
        EXPECT_EQ(b->waits, 1);
        EXPECT_TRUE(b->storage.expired());
    }

    TEST(TensorBatchContract, ConcurrentWaitAndCancelHaveOneDeliveryBoundary)
    {
        for (int iteration = 0; iteration < 40; ++iteration)
        {
            auto completion = std::make_shared<Probe>();
            auto job = probeJob(completion);
            std::atomic<bool> cancelled{false}, accepted{false};
            std::thread cancel([&] { accepted = job.cancel(); });
            std::thread wait(
                [&]
                {
                    try
                    {
                        job.wait();
                    }
                    catch (const pm::TensorBatchCancelled&)
                    {
                        cancelled = true;
                    }
                });
            cancel.join();
            wait.join();
            EXPECT_EQ(accepted.load(), cancelled.load());
            EXPECT_EQ(completion->waits, 1);
        }
    }

#endif

    INSTANTIATE_TEST_SUITE_P(CpuCuda,
                             TensorBatchTest,
                             ::testing::Combine(::testing::Values(pm::kCPU, pm::kCUDA),
                                                ::testing::Values(pm::kFloat32, pm::kFloat64)));
} // namespace
