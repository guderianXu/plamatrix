#include <gtest/gtest.h>
#include <limits>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    class TensorRange : public ::testing::TestWithParam<pm::DeviceType> {};

    TEST_P(TensorRange, StridedOffsetFiniteInclusiveBounds)
    {
        const auto device = GetParam();
        if (!pm::isAvailable(device, pm::kFloat32)) GTEST_SKIP();
        const auto options = pm::TensorOptions().device(device).dtype(pm::kFloat32);
        auto parent = pm::full({71, 139}, -1, options);
        auto region = parent.narrow(0, 1, 69).narrow(1, 3, 131);
        region.fill_(0.5);
        auto last = region.select(0, 68).select(0, 130);
        for (double value : {0., 1., -0.})
        {
            last.fill_(value);
            EXPECT_TRUE(pm::all_in_range(region, 0, 1));
            EXPECT_TRUE(pm::all_in_range(region.transpose(0, 1), 0, 1));
            EXPECT_FALSE(pm::all_in_range(parent, 0, 1));
        }
        for (double value : {-0.01, 1.01, std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        {
            last.fill_(value);
            EXPECT_FALSE(pm::all_in_range(region, 0, 1));
        }
        EXPECT_TRUE(pm::all_in_range(pm::empty({0, 9}, options), 0, 1));
        EXPECT_TRUE(pm::all_in_range(pm::full({}, 0.5, options), 0.5, 0.5));
        EXPECT_FALSE(pm::all_in_range(pm::full({2, 4, 3}, 1, options).transpose(1, 2), 0, 1.0 - 1e-12));
        EXPECT_THROW(pm::all_in_range(region, 1, 0), std::invalid_argument);
        EXPECT_THROW(pm::all_in_range(region, 0, std::numeric_limits<double>::infinity()), std::invalid_argument);
        EXPECT_THROW(pm::all_in_range(pm::ones({2}, options.dtype(pm::kUInt8)), 0, 1), std::invalid_argument);
    }

    TEST_P(TensorRange, DoubleGridStrideAndRepeatedCalls)
    {
        if (!pm::isAvailable(GetParam(), pm::kFloat64)) GTEST_SKIP();
        auto x = pm::zeros({1025, 1031}, pm::TensorOptions().device(GetParam()).dtype(pm::kFloat64));
        auto last = x.select(0, 1024).select(0, 1030);
        last.fill_(1.0 + 1e-12);
        EXPECT_FALSE(pm::all_in_range(x, 0, 1));
        last.fill_(1);
        EXPECT_TRUE(pm::all_in_range(x, 0, 1));
    }

    INSTANTIATE_TEST_SUITE_P(CpuCuda, TensorRange, ::testing::Values(pm::kCPU, pm::kCUDA));
}
