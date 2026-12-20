#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    class OrderedReduction : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::TensorOptions options() const
        {
            return pm::TensorOptions().device(std::get<0>(GetParam())).dtype(std::get<1>(GetParam()));
        }
        void SetUp() override
        {
            if (!pm::isAvailable(std::get<0>(GetParam()), std::get<1>(GetParam()))) GTEST_SKIP();
        }
        pm::Tensor load(const std::vector<pm::Index>& shape, const std::vector<double>& values)
        {
            auto host = pm::empty(shape, options().device(pm::kCPU));
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                if (host.dtype() == pm::kFloat32) host.data_ptr<float>()[i] = static_cast<float>(values[i]);
                else host.data_ptr<double>()[i] = values[i];
            }
            return host.to(std::get<0>(GetParam()));
        }
        double at(const pm::Tensor& host, pm::Index index)
        {
            return host.dtype() == pm::kFloat32 ? host.data_ptr<float>()[index] : host.data_ptr<double>()[index];
        }
    };

    TEST_P(OrderedReduction, LeftFoldPreservesCancellationOrderAndInitial)
    {
        const double large = std::get<1>(GetParam()) == pm::kFloat32 ? 1e8 : 1e16;
        const auto x = load({2, 4}, {large, 1, -large, 3, 3, -large, 1, large});
        const auto result = pm::ordered_sum(x, -1).cpu();
        EXPECT_EQ(result.sizes(), (std::vector<pm::Index>{2}));
        EXPECT_EQ(at(result, 0), 3);
        // Independent volatile reference rounds after every scalar addition.
        const auto source = x.cpu();
        for (pm::Index row = 0; row < 2; ++row)
        {
            if (source.dtype() == pm::kFloat32)
            {
                volatile float expected = 0;
                for (pm::Index j = 0; j < 4; ++j) expected = expected + source.data_ptr<float>()[row * 4 + j];
                EXPECT_EQ(at(result, row), expected);
            }
            else
            {
                volatile double expected = 0;
                for (pm::Index j = 0; j < 4; ++j) expected = expected + source.data_ptr<double>()[row * 4 + j];
                EXPECT_EQ(at(result, row), expected);
            }
        }
        const auto initial = load({2, 1}, {7, -2});
        const auto ones = pm::ones({2, 3}, options());
        const auto kept = pm::ordered_sum(ones, 1, initial, true).cpu();
        EXPECT_EQ(kept.sizes(), (std::vector<pm::Index>{2, 1}));
        EXPECT_EQ(at(kept, 0), 10);
        EXPECT_EQ(at(kept, 1), 1);
        EXPECT_EQ(pm::ordered_sum(ones, 0, false, 2).select(0, 0).item<double>(), 4);
    }

    TEST_P(OrderedReduction, EmptyAxesSignedZerosAndNonfiniteValues)
    {
        const auto empty = pm::empty({2, 0}, options());
        const auto start = load({2}, {-0.0, 0.0});
        const auto unchanged = pm::ordered_sum(empty, 1, start).cpu();
        EXPECT_TRUE(std::signbit(at(unchanged, 0)));
        EXPECT_FALSE(std::signbit(at(unchanged, 1)));
        const auto zero = load({2, 2}, {-0.0, -0.0, 0.0, -0.0});
        const auto negative = pm::ordered_sum(zero, 1, false, -0.0).cpu();
        EXPECT_TRUE(std::signbit(at(negative, 0)));
        EXPECT_FALSE(std::signbit(at(negative, 1)));
        const auto positive = pm::ordered_sum(zero, 1).cpu();
        EXPECT_FALSE(std::signbit(at(positive, 0)));
        const double inf = std::numeric_limits<double>::infinity();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const auto special = load({4, 3}, {1, nan, 2, inf, 2, 3, -inf, 2, 3, inf, -inf, 0});
        const auto reduced = pm::ordered_sum(special, 1).cpu();
        EXPECT_TRUE(std::isnan(at(reduced, 0)));
        EXPECT_EQ(at(reduced, 1), inf);
        EXPECT_EQ(at(reduced, 2), -inf);
        EXPECT_TRUE(std::isnan(at(reduced, 3)));
        EXPECT_TRUE(std::isnan(pm::ordered_sum(pm::ones({2}, options()), 0, false, nan).item<double>()));
        EXPECT_EQ(pm::ordered_sum(pm::full({}, 3, options()), -1, true, 2).item<double>(), 5);
        EXPECT_EQ(pm::ordered_sum(pm::empty({0, 3}, options()), 1).numel(), 0);
    }

    TEST_P(OrderedReduction, LongAxisDoesNotSwitchToChunkedAccumulation)
    {
        const double large = std::get<1>(GetParam()) == pm::kFloat32 ? 1e8 : 1e16;
        std::vector<double> values(4102, 0);
        for (std::size_t i = 0; i + 2 < values.size(); i += 3)
        {
            values[i] = large;
            values[i + 1] = 1;
            values[i + 2] = -large;
        }
        values.back() = 3;
        EXPECT_EQ(pm::ordered_sum(load({4102}, values), 0).item<double>(), 3);
    }

    TEST_P(OrderedReduction, StridedAxisAndOffsetInitialPreserveLogicalOrder)
    {
        const auto base = load({4, 3}, {99, 99, 99, 1, 2, 3, 4, 5, 6, 7, 8, 9});
        const auto x = base.narrow(0, 1, 3).transpose(0, 1);
        const auto initial = load({4}, {99, 10, 20, 30}).narrow(0, 1, 3);
        const auto result = pm::ordered_sum(x, 0, initial).cpu();
        EXPECT_EQ(at(result, 0), 16);
        EXPECT_EQ(at(result, 1), 35);
        EXPECT_EQ(at(result, 2), 54);
        EXPECT_THROW(pm::ordered_sum(x, 2), std::out_of_range);
        EXPECT_THROW(pm::ordered_sum(x, -3), std::out_of_range);
        EXPECT_THROW(pm::ordered_sum(x, 0, pm::ones({2}, options())), std::invalid_argument);
        EXPECT_THROW(pm::ordered_sum(x, 0, pm::ones({3}, options().dtype(pm::kInt64))), std::invalid_argument);
    }

    TEST_P(OrderedReduction, GenericStrideMetadataHandlesInlineAndFallbackRanks)
    {
        for (const std::size_t rank : {2, 4, 8, 9, 16})
        {
            auto x = load({3, 4}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})
                .transpose(0, 1).narrow(0, 1, 2);
            std::vector<pm::Index> shape(rank, 1);
            shape[rank - 2] = 2;
            shape[rank - 1] = 3;
            x = x.view(shape);
            const auto row = load({3}, {0, 10, 20});
            const auto result = (x + row).cpu();
            for (pm::Index i = 0; i < 2; ++i)
                for (pm::Index j = 0; j < 3; ++j) EXPECT_EQ(at(result, i * 3 + j), i + 1 + j * 14);
            const auto condition = x.gt(5);
            const auto selected = pm::where(condition, x, row).cpu();
            for (pm::Index i = 0; i < 2; ++i)
                for (pm::Index j = 0; j < 3; ++j)
                {
                    const auto value = i + 1 + j * 4;
                    EXPECT_EQ(at(selected, i * 3 + j), value > 5 ? value : j * 10);
                }
        }
    }

    TEST_P(OrderedReduction, LargeScatterRetainsGeneralExecutorFallback)
    {
        auto index = pm::empty({2, 4}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64));
        const pm::Index positions[]{0, 257, 299, 257, 299, 0, 257, 299};
        std::copy(std::begin(positions), std::end(positions), index.data_ptr<pm::Index>());
        auto destination = pm::zeros({2, 300}, options());
        destination.scatter_add_(1, index.to(std::get<0>(GetParam())), pm::ones({2, 4}, options()));
        const auto result = destination.cpu();
        for (pm::Index row = 0; row < 2; ++row)
            for (pm::Index col = 0; col < 300; ++col)
            {
                int expected = 0;
                for (int i = 0; i < 4; ++i) expected += positions[row * 4 + i] == col;
                EXPECT_EQ(at(result, row * 300 + col), expected);
            }
    }

    TEST(OrderedReductionContract, RejectsIntegralDtype)
    {
        for (const auto dtype : {pm::kInt64, pm::kBool})
        {
            const auto x = pm::ones({3}, pm::TensorOptions().device(pm::kCPU).dtype(dtype));
            EXPECT_THROW(pm::ordered_sum(x, 0), std::invalid_argument);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Backends, OrderedReduction, ::testing::Combine(
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan),
        ::testing::Values(pm::kFloat32, pm::kFloat64)));
}
