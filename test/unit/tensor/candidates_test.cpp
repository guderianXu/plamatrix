#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <plamatrix/nn/functional.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
    class Candidates : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::DeviceType device() const { return std::get<0>(GetParam()); }
        pm::ScalarType dtype() const { return std::get<1>(GetParam()); }
        pm::TensorOptions options() const { return pm::TensorOptions().device(device()).dtype(dtype()); }
        void SetUp() override
        {
            if (!pm::isAvailable(device(), dtype())) GTEST_SKIP() << "Backend/dtype unavailable";
        }
        pm::Tensor input(const std::vector<pm::Index>& shape, const std::vector<double>& values)
        {
            auto x = pm::empty(shape, options().device(pm::kCPU));
            for (pm::Index i = 0; i < x.numel(); ++i)
            {
                if (dtype() == pm::kBool) x.data_ptr<bool>()[i] = values[i] != 0;
                else if (dtype() == pm::kInt64) x.data_ptr<pm::Index>()[i] = static_cast<pm::Index>(values[i]);
                else if (dtype() == pm::kFloat32) x.data_ptr<float>()[i] = static_cast<float>(values[i]);
                else x.data_ptr<double>()[i] = values[i];
            }
            return x.to(device());
        }
        double at(const pm::Tensor& host, pm::Index i)
        {
            if (host.dtype() == pm::kBool) return host.data_ptr<bool>()[i];
            if (host.dtype() == pm::kInt64) return static_cast<double>(host.data_ptr<pm::Index>()[i]);
            if (host.dtype() == pm::kFloat32) return host.data_ptr<float>()[i];
            return host.data_ptr<double>()[i];
        }
    };

    TEST_P(Candidates, BoolStorageComparisonLogicalAndBroadcast)
    {
        const auto x = input({2, 3}, {0, 1, 2, 3, 0, 5});
        auto mask = x.ne(pm::zeros({}, x.options()));
        EXPECT_EQ(mask.dtype(), pm::kBool);
        EXPECT_EQ(mask.device(), x.device());
        auto host = mask.cpu();
        const bool expected[]{false, true, true, true, false, true};
        for (int i = 0; i < 6; ++i) EXPECT_EQ(host.data_ptr<bool>()[i], expected[i]);
        const auto same = x.eq(x).cpu();
        for (int i = 0; i < 6; ++i) EXPECT_TRUE(same.data_ptr<bool>()[i]);
        const auto both = mask.logical_and(mask.logical_not()).cpu();
        const auto either = mask.logical_or(mask.logical_not()).cpu();
        for (int i = 0; i < 6; ++i)
        {
            EXPECT_FALSE(both.data_ptr<bool>()[i]); EXPECT_TRUE(either.data_ptr<bool>()[i]);
        }
        const auto row = input({3}, {0, 1, 2});
        EXPECT_EQ(x.gt(row).sizes(), x.sizes());
        const auto scalar = x.ge(pm::zeros({}, x.options())).cpu();
        for (int i = 0; i < 6; ++i) EXPECT_TRUE(scalar.data_ptr<bool>()[i]);
        EXPECT_EQ(x.lt(x).nonzero().size(0), 0);
        EXPECT_EQ(x.le(x).nonzero().size(0), 6);
        auto copied = mask.transpose(0, 1).clone().contiguous().cpu();
        const bool transposed[]{false, true, true, false, true, true};
        for (int i = 0; i < 6; ++i) EXPECT_EQ(copied.data_ptr<bool>()[i], transposed[i]);
    }

    TEST_P(Candidates, StableCompactionCoordinatesAndStaticPadding)
    {
        const auto x = input({2, 3}, {0, 1, 2, 0, 0, 5});
        const auto coords = pm::nonzero(x).cpu();
        EXPECT_EQ(coords.sizes(), (std::vector<pm::Index>{3, 2}));
        const pm::Index expected[]{0, 1, 0, 2, 1, 2};
        for (int i = 0; i < 6; ++i) EXPECT_EQ(coords.data_ptr<pm::Index>()[i], expected[i]);
        const auto fixed = pm::nonzero_static(x, 5, -7).cpu();
        for (int i = 0; i < 6; ++i) EXPECT_EQ(fixed.data_ptr<pm::Index>()[i], expected[i]);
        for (int i = 6; i < 10; ++i) EXPECT_EQ(fixed.data_ptr<pm::Index>()[i], -7);
        const auto clipped = pm::nonzero_static(x, 1).cpu();
        EXPECT_EQ(clipped.data_ptr<pm::Index>()[1], 1);
        const auto t = x.transpose(0, 1);
        const auto tc = t.nonzero().cpu();
        const pm::Index te[]{1, 0, 2, 0, 2, 1};
        for (int i = 0; i < 6; ++i) EXPECT_EQ(tc.data_ptr<pm::Index>()[i], te[i]);
        EXPECT_EQ(pm::nonzero_static(x, 0).size(0), 0);
        EXPECT_THROW(pm::nonzero_static(x, -1), std::invalid_argument);
    }

    TEST_P(Candidates, CompactionBlockBoundariesAndMaskedValues)
    {
        for (const int n : {1, 3, 63, 64, 65, 127, 129, 1025})
        {
            std::vector<double> values(n);
            for (int i = 0; i < n; ++i) values[i] = i % 5 == 0 ? 0 : i + 1;
            const auto x = input({n}, values);
            const auto mask = x.ne(pm::zeros({}, x.options()));
            const auto coordinates = x.nonzero().cpu();
            const auto selected = x.masked_select(mask).cpu();
            pm::Index count = 0;
            for (int i = 0; i < n; ++i)
            {
                if (i % 5 == 0) continue;
                EXPECT_EQ(coordinates.data_ptr<pm::Index>()[count], i);
                EXPECT_EQ(at(selected, count), dtype() == pm::kBool ? 1 : values[i]);
                ++count;
            }
            EXPECT_EQ(selected.numel(), count);
            EXPECT_EQ(coordinates.size(0), count);
        }
        const auto x = input({2, 3}, {1, 2, 3, 4, 5, 6});
        const auto mask = input({3}, {1, 0, 1}).ne(pm::zeros({}, x.options()));
        const auto selected = x.masked_select(mask).cpu();
        const double expected[]{1, 3, 4, 6};
        for (int i = 0; i < 4; ++i) EXPECT_EQ(at(selected, i), dtype() == pm::kBool ? 1 : expected[i]);
        if (dtype() != pm::kBool) EXPECT_THROW(x.masked_select(x), std::invalid_argument);
    }

    TEST_P(Candidates, EmptyScalarAndNanMasks)
    {
        auto empty = pm::empty({2, 0, 3}, options());
        EXPECT_EQ(empty.nonzero().sizes(), (std::vector<pm::Index>{0, 3}));
        const auto fixed = pm::nonzero_static(empty, 2).cpu();
        for (int i = 0; i < 6; ++i) EXPECT_EQ(fixed.data_ptr<pm::Index>()[i], -1);
        auto scalar = pm::ones({}, options());
        EXPECT_EQ(scalar.nonzero().sizes(), (std::vector<pm::Index>{1, 0}));
        EXPECT_EQ(pm::zeros({}, options()).nonzero().sizes(), (std::vector<pm::Index>{0, 0}));
        EXPECT_EQ(scalar.masked_select(scalar.eq(scalar)).numel(), 1);
        if (dtype() == pm::kFloat32 || dtype() == pm::kFloat64)
        {
            const auto nan = pm::full({3}, std::numeric_limits<double>::quiet_NaN(), options());
            EXPECT_EQ(nan.nonzero().size(0), 3);
            EXPECT_EQ(nan.eq(nan).nonzero().size(0), 0);
        }
    }

    TEST_P(Candidates, ScalarComparisonPreservesInt64AndBoolConversion)
    {
        if (dtype() == pm::kInt64)
        {
            constexpr pm::Index value = (pm::Index{1} << 53) + 1;
            const auto x = pm::full({3}, value, options());
            EXPECT_EQ(x.eq(value).nonzero().size(0), 3);
            EXPECT_EQ(pm::gt(x, value - 1).nonzero().size(0), 3);
            EXPECT_EQ(x.eq(value - 1).nonzero().size(0), 0);
            EXPECT_THROW(x.eq(std::numeric_limits<std::uint64_t>::max()), std::out_of_range);
        }
        if (dtype() == pm::kBool)
        {
            const auto x = pm::ones({3}, options());
            EXPECT_EQ(x.eq(2).nonzero().size(0), 0);
            EXPECT_EQ(x.lt(2).nonzero().size(0), 3);
            EXPECT_EQ(x.to(pm::kInt64).cpu().data_ptr<pm::Index>()[0], 1);
            EXPECT_FALSE(pm::full({}, 0, options()).item<bool>());
            EXPECT_TRUE(pm::full({}, -2, options()).item<bool>());
        }
        if (dtype() == pm::kFloat32 || dtype() == pm::kFloat64)
        {
            const auto converted = input({3}, {0, 0.25, -0.25}).to(pm::kBool).cpu();
            EXPECT_FALSE(converted.data_ptr<bool>()[0]);
            EXPECT_TRUE(converted.data_ptr<bool>()[1]);
            EXPECT_TRUE(converted.data_ptr<bool>()[2]);
        }
    }

    TEST_P(Candidates, ExtremaThresholdBorderModesAndNonFiniteNeighbors)
    {
        if (dtype() != pm::kFloat32 && dtype() != pm::kFloat64) GTEST_SKIP();
        auto x = input({3, 3}, {-1, -1, -1, -1, 0, -1, -1, -1, -1});
        EXPECT_EQ(pm::local_extrema2d(x).nonzero().size(0), 1); // Zero is a valid strict maximum.
        EXPECT_EQ(pm::local_extrema2d(x, pm::LocalExtremaOptions().maxima(false)).nonzero().size(0), 0);
        EXPECT_EQ(pm::local_extrema2d(x, pm::LocalExtremaOptions().threshold(0.1)).nonzero().size(0), 0);
        x = input({3, 3}, {-1, -1, -1, -1, 2, -1, -1, -1, -1});
        EXPECT_EQ(pm::local_extrema2d(x, pm::LocalExtremaOptions().threshold(2)).nonzero().size(0), 1);
        x = input({3, 3}, {3, 0, 0, 0, 0, 0, 0, 0, 0});
        EXPECT_EQ(pm::local_extrema2d(x).nonzero().size(0), 0);
        const auto border = pm::local_extrema2d(x, pm::LocalExtremaOptions().exclude_border(false)).cpu();
        EXPECT_TRUE(border.data_ptr<bool>()[0]);
        for (const double bad : {std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()})
        {
            x = input({3, 3}, {bad, -1, -1, -1, 2, -1, -1, -1, -1});
            EXPECT_EQ(pm::local_extrema2d(x).nonzero().size(0), 0);
        }
        EXPECT_THROW(pm::local_extrema2d(x, pm::LocalExtremaOptions().threshold(-1)), std::invalid_argument);
        EXPECT_THROW(pm::local_extrema2d(x, pm::LocalExtremaOptions().maxima(false).minima(false)),
                     std::invalid_argument);
    }

    TEST_P(Candidates, Strict3dExtremaChecksTwentySixNeighborsAndContrast)
    {
        if (dtype() != pm::kFloat32 && dtype() != pm::kFloat64) GTEST_SKIP();
        std::vector<double> values(5 * 7 * 7, 0);
        const auto offset = [](int s, int y, int x) { return (s * 7 + y) * 7 + x; };
        values[offset(1, 2, 2)] = 2;
        values[offset(3, 4, 4)] = -3;
        values[offset(0, 1, 5)] = 10; // depth boundary
        values[offset(2, 0, 2)] = 8; // height boundary
        values[offset(2, 3, 2)] = 0.01; // contrast rejection
        const auto volume = input({1, 1, 5, 7, 7}, values);
        const auto mask = pm::local_extrema3d(volume, pm::LocalExtremaOptions().threshold(0.1));
        EXPECT_EQ(mask.device(), volume.device());
        EXPECT_EQ(mask.dtype(), pm::kBool);
        const auto coordinates = mask.nonzero().cpu();
        ASSERT_EQ(coordinates.sizes(), (std::vector<pm::Index>{2, 5}));
        const pm::Index expected[]{0, 0, 1, 2, 2, 0, 0, 3, 4, 4};
        for (int i = 0; i < 10; ++i) EXPECT_EQ(coordinates.data_ptr<pm::Index>()[i], expected[i]);
        const auto selected = volume.masked_select(mask).cpu();
        EXPECT_EQ(at(selected, 0), 2); EXPECT_EQ(at(selected, 1), -3);
        // A tie in an adjacent depth plane must reject both points under strict comparison.
        values[offset(2, 2, 2)] = 2;
        const auto tied = input({5, 7, 7}, values);
        auto strict = pm::local_extrema3d(tied, pm::LocalExtremaOptions().threshold(0.1)).cpu();
        EXPECT_FALSE(strict.data_ptr<bool>()[offset(1, 2, 2)]);
        EXPECT_FALSE(strict.data_ptr<bool>()[offset(2, 2, 2)]);
        auto weak = pm::local_extrema3d(tied, pm::LocalExtremaOptions().threshold(0.1).strict(false)).cpu();
        EXPECT_TRUE(weak.data_ptr<bool>()[offset(1, 2, 2)]);
        EXPECT_TRUE(weak.data_ptr<bool>()[offset(2, 2, 2)]);
    }

    TEST_P(Candidates, Pool2d3dMatchesExplicitWindowReduction)
    {
        if (dtype() != pm::kFloat32 && dtype() != pm::kFloat64) GTEST_SKIP();
        std::vector<double> values(2 * 3 * 4);
        for (int i = 0; i < 24; ++i) values[i] = (i * 7) % 29 - 20;
        const auto x = input({1, 2, 3, 4}, values);
        const auto pooled = F::max_pool2d(x, F::MaxPool2dFuncOptions(3).stride(1).padding(1)).cpu();
        EXPECT_EQ(pooled.sizes(), x.sizes());
        for (int c = 0; c < 2; ++c) for (int y = 0; y < 3; ++y) for (int z = 0; z < 4; ++z)
        {
            double expected = -std::numeric_limits<double>::infinity();
            for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz)
            {
                if (y + dy < 0 || y + dy >= 3 || z + dz < 0 || z + dz >= 4) continue;
                expected = std::max(expected, values[(c * 3 + y + dy) * 4 + z + dz]);
            }
            EXPECT_EQ(at(pooled, (c * 3 + y) * 4 + z), expected);
        }
        const auto volume = input({1, 1, 2, 3, 4}, values);
        const auto p3 = F::max_pool3d(volume, F::MaxPool3dFuncOptions(2).stride(1)).cpu();
        EXPECT_EQ(p3.sizes(), (std::vector<pm::Index>{1, 1, 1, 2, 3}));
        for (int y = 0; y < 2; ++y) for (int z = 0; z < 3; ++z)
        {
            double expected = -std::numeric_limits<double>::infinity();
            for (int s = 0; s < 2; ++s) for (int dy = 0; dy < 2; ++dy) for (int dz = 0; dz < 2; ++dz)
                expected = std::max(expected, values[(s * 3 + y + dy) * 4 + z + dz]);
            EXPECT_EQ(at(p3, y * 3 + z), expected);
        }
        EXPECT_EQ(F::max_pool2d(x, F::MaxPool2dFuncOptions(2).ceil_mode(true)).size(-1), 2);
        EXPECT_THROW(F::max_pool2d(x, F::MaxPool2dFuncOptions(0)), std::invalid_argument);
        EXPECT_THROW(pm::local_extrema3d(volume, pm::LocalExtremaOptions(2)), std::invalid_argument);
    }

    TEST_P(Candidates, DilatedPoolingAndNonContiguousInput)
    {
        if (dtype() != pm::kFloat32 && dtype() != pm::kFloat64) GTEST_SKIP();
        std::vector<double> values(30);
        for (int i = 0; i < 30; ++i) values[i] = i - 20;
        const auto x = input({1, 1, 5, 6}, values).transpose(2, 3);
        const auto y = F::max_pool2d(x, F::MaxPool2dFuncOptions({2, 3}).stride({2, 2})
            .padding({1, 1}).dilation({2, 1}).ceil_mode(true)).cpu();
        ASSERT_EQ(y.sizes(), (std::vector<pm::Index>{1, 1, 4, 3}));
        for (int row = 0; row < 4; ++row) for (int col = 0; col < 3; ++col)
        {
            double expected = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 3; ++j)
            {
                const int r = row * 2 - 1 + i * 2, c = col * 2 - 1 + j;
                if (r >= 0 && r < 6 && c >= 0 && c < 5) expected = std::max(expected, values[c * 6 + r]);
            }
            EXPECT_EQ(at(y, row * 3 + col), expected);
        }
        const auto empty = pm::empty({0, 1, 3, 3}, options());
        EXPECT_EQ(F::max_pool2d(empty, F::MaxPool2dFuncOptions(2)).numel(), 0);
        EXPECT_THROW(F::max_pool2d(x, F::MaxPool2dFuncOptions(2).padding(2)), std::invalid_argument);
    }

    INSTANTIATE_TEST_SUITE_P(Backends, Candidates, ::testing::Combine(
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan),
        ::testing::Values(pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kBool)));
}
