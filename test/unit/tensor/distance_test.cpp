#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    using I = pm::Index;
    using Metric = pm::DistanceMetric;

    class Distance : public ::testing::TestWithParam<pm::DeviceType>
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(GetParam(), pm::kInt64)) GTEST_SKIP();
        }

        pm::TensorOptions options(pm::ScalarType type = pm::kInt64) const
        {
            return pm::TensorOptions().device(GetParam()).dtype(type);
        }

        template <typename T> void floating(pm::ScalarType type)
        {
            if (!pm::isAvailable(GetParam(), type)) return;
            pm::TensorStream queue(GetParam());
            for (I width : {1, 2, 31, 32, 33, 128, 259})
            {
                SCOPED_TRACE(width);
                std::vector<T> a(19 * width), b(35 * width);
                for (I i = 0; i < static_cast<I>(a.size()); ++i) a[i] = T((i * 17 % 83) - 35) / 64;
                for (I i = 0; i < static_cast<I>(b.size()); ++i) b[i] = T((i * 23 % 91) - 42) / 64;
                std::copy_n(a.data() + width, width, b.data());
                std::copy_n(b.data(), width, b.data() + 34 * width);
                const auto host = options(type).device(pm::kCPU);
                const auto x = pm::from_blob(a.data(), {19, width}, host).to(GetParam()).narrow(0, 1, 18);
                const auto y = pm::from_blob(b.data(), {35, width}, host).to(GetParam());
                auto job = queue.nearest2(x, y, Metric::SquaredL2, true);
                auto full = queue.pairwiseDistance(x, y, Metric::L2);
                const auto out = job.wait();
                ASSERT_EQ(out.size(), 4u);
                const auto norms = full.wait()[0].cpu();
                const auto distances = pm::pairwise_distance(x, y, Metric::SquaredL2).cpu();
                std::vector<std::vector<std::pair<T, I>>> rows(18), cols(35);
                for (I i = 0; i < 18; ++i)
                {
                    for (I j = 0; j < 35; ++j)
                    {
                        T expected = 0;
                        for (I k = 0; k < width; ++k)
                        {
                            const T d = a[(i + 1) * width + k] - b[j * width + k];
                            expected += d * d;
                        }
                        ASSERT_EQ(distances.template data_ptr<T>()[i*35+j], expected);
                        ASSERT_NEAR(norms.template data_ptr<T>()[i*35+j], std::sqrt(expected),
                                    32 * std::numeric_limits<T>::epsilon());
                        rows[i].emplace_back(expected, j);
                        cols[j].emplace_back(expected, i);
                    }
                }
                const auto check = [&](auto& source, int slot)
                {
                    const auto values = out[slot].cpu(), ids = out[slot+1].cpu();
                    for (std::size_t i = 0; i < source.size(); ++i)
                    {
                        std::sort(source[i].begin(), source[i].end());
                        for (int k = 0; k < 2; ++k)
                        {
                            ASSERT_EQ(values.template data_ptr<T>()[2*i+k], source[i][k].first);
                            ASSERT_EQ(ids.template data_ptr<I>()[2*i+k], source[i][k].second);
                        }
                    }
                };
                check(rows, 0);
                check(cols, 2);
                EXPECT_TRUE(job.ready());
                EXPECT_FALSE(job.cancel());
            }
        }
    };

    TEST_P(Distance, PairwiseAndBidirectionalMatchIndependentReference)
    {
        floating<float>(pm::kFloat32);
        floating<double>(pm::kFloat64);
    }

    TEST_P(Distance, CloseLargeValuesNaNsAndStableTies)
    {
        if (!pm::isAvailable(GetParam(), pm::kFloat32)) GTEST_SKIP();
        const auto opts = options(pm::kFloat32);
        const auto x = pm::full({1, 2}, 8192, opts);
        float data[] = {NAN, 0, 8192, 8192.25f, 8192, 8192.125f, 8192, 8192.125f};
        const auto y = pm::from_blob(data, {4, 2}, opts.device(pm::kCPU)).to(GetParam());
        auto [d, i] = pm::nearest2(x, y, Metric::SquaredL2);
        EXPECT_EQ(i.cpu().data_ptr<I>()[0], 2);
        EXPECT_EQ(i.cpu().data_ptr<I>()[1], 3);
        EXPECT_EQ(d.cpu().data_ptr<float>()[0], 0.015625f);
    }

    TEST_P(Distance, HammingCrossesChunksWithoutChangingTieOrder)
    {
        for (const auto type : {pm::kUInt8, pm::kUInt16, pm::kInt64})
        {
            auto q = pm::full({1026, 3}, 7, options(type));
            auto t = pm::full({1031, 3}, 0, options(type));
            t.select(0, 11).fill_(7);
            t.select(0, 1029).fill_(7);
            const auto counts = pm::popcount(q.transpose(0, 1)).cpu();
            EXPECT_EQ(counts.data_ptr<I>()[3], 3);
            auto job = pm::TensorStream(GetParam()).nearest2(q, t, Metric::Hamming, true);
            auto out = job.wait();
            const auto ids = out[1].cpu(), reverse = out[3].cpu(), back = out[2].cpu();
            for (I row = 0; row < q.size(0); ++row)
            {
                ASSERT_EQ(ids.data_ptr<I>()[row*2], 11);
                ASSERT_EQ(ids.data_ptr<I>()[row*2+1], 1029);
            }
            for (I row = 0; row < t.size(0); ++row)
            {
                ASSERT_EQ(reverse.data_ptr<I>()[row*2], 0);
                ASSERT_EQ(reverse.data_ptr<I>()[row*2+1], 1);
                ASSERT_EQ(back.data_ptr<I>()[row*2], row == 11 || row == 1029 ? 0 : 9);
            }
        }
        const auto x = pm::full({2, 1}, I(-1), options());
        EXPECT_EQ(pm::popcount(x).cpu().data_ptr<I>()[0], 64);
        const auto h = pm::pairwise_distance(x, pm::zeros({1, 1}, options()), Metric::Hamming);
        EXPECT_EQ(h.cpu().data_ptr<I>()[1], 64);
    }

    TEST_P(Distance, EmptySingletonCancellationAndValidation)
    {
        pm::TensorStream stream(GetParam());
        const auto one = pm::ones({1, 7}, options());
        const auto none = pm::empty({0, 7}, options());
        const auto empty = stream.nearest2(none, one, Metric::Hamming, true).wait();
        EXPECT_EQ(empty[0].numel(), 0);
        EXPECT_EQ(empty[3].cpu().data_ptr<I>()[0], -1);
        const auto single = stream.nearest2(one, one, Metric::Hamming).wait();
        EXPECT_EQ(single[1].cpu().data_ptr<I>()[0], 0);
        EXPECT_EQ(single[1].cpu().data_ptr<I>()[1], -1);
        EXPECT_EQ(single[0].cpu().data_ptr<I>()[1], std::numeric_limits<I>::max());
        auto cancelled = stream.nearest2(one, one, Metric::Hamming);
        EXPECT_TRUE(cancelled.cancel());
        EXPECT_THROW(cancelled.wait(), pm::TensorBatchCancelled);
        EXPECT_THROW(cancelled.wait(), pm::TensorBatchCancelled);
        EXPECT_THROW(stream.nearest2(one, none, Metric::L2), std::invalid_argument);
        EXPECT_THROW(stream.pairwiseDistance(one, one.transpose(0, 1), Metric::Hamming), std::invalid_argument);
        EXPECT_THROW(stream.transfer(one, GetParam()), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(pm::TensorStream(pm::kAuto)), std::invalid_argument);
    }

    TEST(DistanceTransfer, IndependentQueuesSnapshotBorrowedUploadAndRetainDownload)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        pm::TensorBatchJob down;
        {
            pm::TensorStream uploads(pm::kCUDA), downloads(pm::kCUDA);
            std::vector<I> raw(4099);
            for (I i = 0; i < 4099; ++i) raw[i] = i;
            auto host = pm::from_blob(raw.data(), {4099}, pm::TensorOptions(pm::kInt64).device(pm::kCPU));
            auto up = uploads.transfer(host.narrow(0, 1, 4096), pm::kCUDA);
            std::fill(raw.begin(), raw.end(), -1);
            auto x = up.wait()[0];
            down = downloads.transfer(x.view({64, 64}).transpose(0, 1), pm::kCPU);
            auto cancelled = downloads.transfer(x, pm::kCPU);
            ASSERT_TRUE(cancelled.cancel());
            EXPECT_THROW(cancelled.wait(), pm::TensorBatchCancelled);
        }
        const auto y = down.wait()[0];
        ASSERT_TRUE(y.is_cpu());
        for (I i = 0; i < 4096; ++i) ASSERT_EQ(y.data_ptr<I>()[i], i / 64 + (i % 64) * 64 + 1);
        EXPECT_EQ(down.wait()[0].data_ptr<I>(), y.data_ptr<I>());
    }

    INSTANTIATE_TEST_SUITE_P(CpuCuda, Distance, ::testing::Values(pm::kCPU, pm::kCUDA));
}
