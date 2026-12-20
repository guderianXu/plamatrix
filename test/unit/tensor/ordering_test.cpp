#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    using I = pm::Index;

    class TensorOrdering : public ::testing::TestWithParam<pm::DeviceType>
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(GetParam(), pm::kInt64)) GTEST_SKIP() << "Backend unavailable";
        }
        pm::TensorOptions options() const { return pm::TensorOptions().device(GetParam()).dtype(pm::kInt64); }

        pm::Tensor tensor(std::vector<I>& data, std::vector<I> shape) const
        {
            return pm::from_blob(data.data(), shape, options().device(pm::kCPU)).clone().to(GetParam());
        }
    };

    TEST_P(TensorOrdering, StableMultiTileSortAndRanks)
    {
        for (I n : {3, 16, 31, 33, 511, 512, 513, 1024, 1025, 2049, 4097})
        {
            if (n > 513 && GetParam() != pm::kCPU && GetParam() != pm::kCUDA) continue;
            SCOPED_TRACE(n);
            std::vector<I> data(2 * n + 1);
            for (I i = 0; i < 2 * n; ++i) data[i + 1] = (I(1) << 55) + ((i * 47) % 113);
            const auto x = tensor(data, {2 * n + 1}).narrow(0, 1, 2 * n).view({n, 2});
            for (bool desc : {false, true})
            {
                const auto [values, ids] = pm::stable_sort(x, 0, desc);
                EXPECT_EQ(ids.device(), x.device());
                const auto v = values.cpu(), idx = ids.cpu(), perm = pm::argsort(x, -2, desc).cpu();
                const auto [near, nearest] = x.topk(std::min<I>(10, n), 0, desc, false);
                const auto top = nearest.cpu();
                const auto [middle, where] = pm::kthvalue(x, n / 2 + 1, 0, true);
                ASSERT_EQ(middle.sizes(), (std::vector<I>{1, 2}));
                const auto mv = middle.cpu(), mi = where.cpu();
                for (I col = 0; col < 2; ++col)
                {
                    std::vector<I> ref(n);
                    std::iota(ref.begin(), ref.end(), I(0));
                    const auto value = [&](I i) { return data[1 + 2*i + col]; };
                    std::stable_sort(ref.begin(), ref.end(), [&](I a, I b)
                    {
                        return desc ? value(a) > value(b) : value(a) < value(b);
                    });
                    for (I i = 0; i < n; ++i)
                    {
                        ASSERT_EQ(idx.data_ptr<I>()[2*i + col], ref[i]);
                        ASSERT_EQ(perm.data_ptr<I>()[2*i + col], ref[i]);
                        ASSERT_EQ(v.data_ptr<I>()[2*i + col], value(ref[i]));
                    }
                    if (!desc)
                    {
                        ASSERT_EQ(mi.data_ptr<I>()[col], ref[n / 2]);
                        ASSERT_EQ(mv.data_ptr<I>()[col], value(ref[n / 2]));
                    }
                    const auto k = std::min<I>(10, n);
                    std::vector<I> found;
                    for (I i = 0; i < k; ++i) found.push_back(top.data_ptr<I>()[2*i + col]);
                    EXPECT_TRUE(std::is_permutation(found.begin(), found.end(), ref.begin()));
                }
            }
        }
    }

    TEST_P(TensorOrdering, InclusiveScansAcrossWarpsAndTiles)
    {
        for (I inner : {1, 3, 257})
        {
            const I n = inner > 32 ? 17 : 1031;
            std::vector<I> data(n * inner + 1);
            for (I i = 1; i <= n * inner; ++i) data[i] = (i * 31) % 73 - 36;
            auto x = tensor(data, {n * inner + 1}).narrow(0, 1, n * inner).view({n, inner});
            auto sums = pm::cumsum(x, 0).cpu();
            auto transposed = pm::cumsum(x.transpose(0, 1), -1).cpu().contiguous();
            auto [mx, maxi] = pm::cummax(x, 0);
            auto [mn, mini] = pm::cummin(x, 0);
            const auto high = mx.cpu(), low = mn.cpu(), hi = maxi.cpu(), lo = mini.cpu();
            for (I col = 0; col < inner; ++col)
            {
                I sum = 0, a = 0, b = 0;
                for (I i = 0; i < n; ++i)
                {
                    const I pos = i * inner + col;
                    sum += data[1 + pos];
                    if (data[1 + pos] > data[1 + a * inner + col]) a = i;
                    if (data[1 + pos] < data[1 + b * inner + col]) b = i;
                    ASSERT_EQ(sums.data_ptr<I>()[pos], sum);
                    ASSERT_EQ(transposed.data_ptr<I>()[col * n + i], sum);
                    ASSERT_EQ(hi.data_ptr<I>()[pos], a);
                    ASSERT_EQ(lo.data_ptr<I>()[pos], b);
                    ASSERT_EQ(high.data_ptr<I>()[pos], data[1 + a * inner + col]);
                    ASSERT_EQ(low.data_ptr<I>()[pos], data[1 + b * inner + col]);
                }
            }
        }
    }

    TEST_P(TensorOrdering, ScalarEmptyPromotionAndErrors)
    {
        const auto x = pm::arange(8, options()).view({2, 4});
        EXPECT_EQ(pm::median(x).item<I>(), 3);
        EXPECT_EQ(std::get<0>(pm::median(x, 1)).cpu().data_ptr<I>()[1], 5);
        const auto scalar = pm::full({}, 42, options());
        EXPECT_EQ(pm::cumsum(scalar, -1).item<I>(), 42);
        EXPECT_EQ(pm::median(scalar).item<I>(), 42);
        const auto mask = x.ge(2);
        const auto counts = pm::cumsum(mask, -1);
        EXPECT_EQ(counts.dtype(), pm::kInt64);
        EXPECT_EQ(counts.cpu().data_ptr<I>()[3], 2);
        EXPECT_EQ(pm::argsort(mask).cpu().data_ptr<I>()[1], 1);
        const auto empty = pm::empty({2, 0}, options());
        EXPECT_EQ(pm::cumsum(empty, 1).numel(), 0);
        EXPECT_EQ(pm::argsort(empty).numel(), 0);
        EXPECT_THROW(pm::median(empty), std::invalid_argument);
        EXPECT_THROW(pm::kthvalue(x, 0), std::invalid_argument);
        EXPECT_THROW(pm::kthvalue(x, 5), std::invalid_argument);
        EXPECT_THROW(pm::cumsum(x, -3), std::out_of_range);
        EXPECT_THROW(pm::sort(x, 2), std::out_of_range);
    }

    TEST_P(TensorOrdering, StableSpecialValues)
    {
        for (auto dtype : {pm::kFloat32, pm::kFloat64})
        {
            if (!pm::isAvailable(GetParam(), dtype)) continue;
            const auto host = options().device(pm::kCPU).dtype(dtype);
            auto x = pm::zeros({1031}, host);
            x.narrow(0, 0, 1).fill_(-0.0);
            for (I i : {1, 513, 1030}) x.narrow(0, i, 1).fill_(std::numeric_limits<double>::quiet_NaN());
            x = x.to(GetParam());
            auto [v, ids] = pm::sort(x, 0, true);
            const auto order = ids.cpu();
            EXPECT_EQ(order.data_ptr<I>()[0], 1);
            EXPECT_EQ(order.data_ptr<I>()[1], 513);
            EXPECT_EQ(order.data_ptr<I>()[2], 1030);
            EXPECT_EQ(order.data_ptr<I>()[3], 0);
            const auto [values, indices] = pm::cummax(x, 0);
            EXPECT_TRUE(std::isnan(values.select(0, 1030).item<double>()));
            EXPECT_EQ(indices.select(0, 1030).item<I>(), 1);
            const auto [a, b] = pm::cummin(x, 0);
            EXPECT_EQ(b.select(0, 1025).item<I>(), 1);
            EXPECT_TRUE(std::isnan(pm::cumsum(x, 0).select(0, 1030).item<double>()));
        }
    }

    INSTANTIATE_TEST_SUITE_P(Devices, TensorOrdering, ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan));
}
