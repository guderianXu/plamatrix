#include <algorithm>
#include <limits>
#include <gtest/gtest.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;

    TEST(BlockExtrema, TileOrderSignsTiesAndStridedViews)
    {
        for (auto device : {pm::kCPU, pm::kCUDA})
            for (auto type : {pm::kFloat32, pm::kFloat64})
            {
                if (!pm::isAvailable(device, type)) continue;
                double values[5 * 9 * 11]{};
                const auto at = [&](int z, int y, int x) -> double&
                {
                    return values[(z * 9 + y) * 11 + x];
                };
                at(1, 2, 2) = at(1, 2, 3) = 3;
                at(2, 3, 3) = -5;
                at(3, 6, 8) = 6;
                at(4, 2, 6) = 9; // Final z lane can participate but cannot win.
                at(1, 5, 5) = at(1, 5, 6) = 4; // Tie across tiles rejects both.
                auto host = pm::zeros({5, 9, 11}, pm::TensorOptions().device(pm::kCPU).dtype(type));
                if (type == pm::kFloat32) std::copy_n(values, host.numel(), host.data_ptr<float>());
                else std::copy_n(values, host.numel(), host.data_ptr<double>());
                const auto input = host.to(device);
                const auto view = input.transpose(1, 2).contiguous().transpose(1, 2);
                const auto result = pm::block_extrema3d(view, 2).cpu();
                ASSERT_EQ(result.dtype(), pm::kInt64);
                ASSERT_EQ(result.size(0), 3);
                ASSERT_EQ(result.size(1), 3);
                const pm::Index expected[] = {1, 2, 2, 2, 3, 3, 3, 6, 8};
                EXPECT_TRUE(std::equal(expected, expected + 9, result.data_ptr<pm::Index>()));
                EXPECT_EQ(pm::block_extrema3d(input, 5).numel(), 0);
                EXPECT_EQ(pm::block_extrema3d(input.narrow(0, 1, 2)).numel(), 0);
                EXPECT_THROW(pm::block_extrema3d(input, 0), std::invalid_argument);
                EXPECT_THROW(pm::block_extrema3d(input.select(0, 1)), std::invalid_argument);
                EXPECT_THROW(pm::block_extrema3d(input.to(pm::kInt64)), std::invalid_argument);
            }
    }

    TEST(BlockExtrema, ExcludesNaNAndUniformNeighborhoods)
    {
        if (!pm::isAvailable(pm::kCPU, pm::kFloat32)) GTEST_SKIP();
        auto host = pm::zeros({3, 3, 3}, pm::TensorOptions().dtype(pm::kFloat32).device(pm::kCPU));
        EXPECT_EQ(pm::block_extrema3d(host).numel(), 0);
        host.data_ptr<float>()[13] = 3;
        EXPECT_EQ(pm::block_extrema3d(host).numel(), 3);
        host.data_ptr<float>()[14] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(pm::block_extrema3d(host).numel(), 0);
        if (pm::isAvailable(pm::kCUDA, pm::kFloat32))
            EXPECT_EQ(pm::block_extrema3d(host.to(pm::kCUDA)).numel(), 0);
    }
}
