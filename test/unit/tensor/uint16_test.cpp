#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/nn/functional.h>

namespace
{
    namespace pm = plamatrix;

    TEST(TensorUInt16Storage, BorrowedMemoryHasTwoByteElementsAndAliasesViews)
    {
        std::uint16_t buffer[]{256, 32768, 65535};
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kUInt16);
        auto x = pm::from_blob(buffer, {3}, options);
        EXPECT_EQ(x.data_ptr<std::uint16_t>(), buffer);
        EXPECT_EQ(x.narrow(0, 1, 2).data_ptr<std::uint16_t>(), buffer + 1);
        x.select(0, 1).fill_(65535);
        EXPECT_EQ(buffer[1], 65535);
        EXPECT_EQ(x.select(0, 2).item<pm::Index>(), 65535);
    }

    class TensorUInt16 : public ::testing::TestWithParam<pm::DeviceType>
    {
    protected:
        pm::TensorOptions options() const
        {
            return pm::TensorOptions().device(GetParam()).dtype(pm::kUInt16);
        }

        void SetUp() override
        {
            if (!pm::isAvailable(GetParam(), pm::kUInt16)) GTEST_SKIP() << "Backend unavailable";
        }

        pm::Tensor data(std::vector<std::uint16_t> values)
        {
            return pm::from_blob(values.data(), {static_cast<pm::Index>(values.size())},
                options().device(pm::kCPU)).to(GetParam(), pm::kUInt16, false, true);
        }

        void values(const pm::Tensor& input, const std::vector<std::uint16_t>& expected)
        {
            ASSERT_EQ(input.dtype(), pm::kUInt16);
            const auto host = input.cpu().contiguous();
            ASSERT_EQ(host.numel(), static_cast<pm::Index>(expected.size()));
            for (std::size_t i = 0; i < expected.size(); ++i)
                EXPECT_EQ(host.data_ptr<std::uint16_t>()[i], expected[i]) << i;
        }
    };

    TEST_P(TensorUInt16, StorageViewsCopiesAndWrappedArithmetic)
    {
        auto x = data({0, 1, 255, 256, 32768, 65535, 65534});
        values(x.add(1), {1, 2, 256, 257, 32769, 0, 65535});
        values(x.sub(1), {65535, 0, 254, 255, 32767, 65534, 65533});
        values(x.mul(65535), {0, 65535, 65281, 65280, 32768, 1, 2});
        values(x.neg(), {0, 65535, 65281, 65280, 32768, 1, 2});
        values(x.bitwise_right_shift(8), {0, 0, 0, 1, 128, 255, 255});
        values(x.bitwise_left_shift(8), {0, 256, 65280, 0, 0, 65280, 65024});
        values(x.bitwise_left_shift(16), {0, 0, 0, 0, 0, 0, 0});
        values(x.clamp(256, std::nullopt), {256, 256, 256, 256, 32768, 65535, 65534});
        values(x.clamp(std::nullopt, 32768), {0, 1, 255, 256, 32768, 32768, 32768});
        EXPECT_EQ(x.select(0, 5).item<std::uint16_t>(), 65535);
        EXPECT_EQ(x.eq(pm::Index(-1)).sum().item<pm::Index>(), 1);
        EXPECT_THROW(x.data_ptr<std::uint8_t>(), std::invalid_argument);
        auto copy = x.clone();
        x.slice(0, 1, 7, 2).fill_(pm::Index(-1));
        values(x, {0, 65535, 255, 65535, 32768, 65535, 65534});
        values(copy, {0, 1, 255, 256, 32768, 65535, 65534});
        values(pm::full({3}, 65536.75, options()), {0, 0, 0});
        EXPECT_EQ(pm::empty({0, 3}, options()).clone().numel(), 0);
    }

    TEST_P(TensorUInt16, PromotionSelectionAndIntegerMatmul)
    {
        const auto x = data({65535, 32768, 256, 65535, 0});
        EXPECT_EQ(x.add(pm::ones({1}, options().dtype(pm::kUInt8))).dtype(), pm::kUInt16);
        const auto signed_sum = x.add(pm::full({1}, -1, options().dtype(pm::kInt32)));
        EXPECT_EQ(signed_sum.dtype(), pm::kInt32);
        EXPECT_EQ(signed_sum.select(0, 0).item<std::int32_t>(), 65534);
        values(x.masked_select(x.gt(255)), {65535, 32768, 256, 65535});
        const auto [top, indices] = x.topk(3);
        values(top, {65535, 65535, 32768});
        const auto host_indices = indices.cpu();
        EXPECT_EQ(host_indices.data_ptr<pm::Index>()[0], 0);
        EXPECT_EQ(host_indices.data_ptr<pm::Index>()[1], 3);
        EXPECT_EQ(x.sum().dtype(), pm::kInt64);
        EXPECT_EQ(x.sum().item<pm::Index>(), 164094);
        values(x.sum(pm::kUInt16), {33022});
        const auto a = data({65535, 2, 32768, 3}).view({2, 2});
        const auto b = data({2, 1, 1, 2}).view({2, 2});
        values(a.matmul(b), {0, 3, 3, 32774});
        values(a.transpose(0, 1).contiguous(), {65535, 32768, 2, 3});
    }

    TEST_P(TensorUInt16, FloatingConversionWrapsAndRejectsInvalidValuesBeforeWriting)
    {
        for (const auto type : {pm::kFloat32, pm::kFloat64})
        {
            if (!pm::isAvailable(GetParam(), type)) continue;
            auto host = pm::empty({7}, options().device(pm::kCPU).dtype(type));
            const double input[]{-65537.75, -1.75, 0, 255.75, 256.75, 65535.75, 65536.75};
            for (int i = 0; i < 7; ++i)
            {
                if (type == pm::kFloat32) host.data_ptr<float>()[i] = static_cast<float>(input[i]);
                else host.data_ptr<double>()[i] = input[i];
            }
            values(host.to(GetParam()).to(pm::kUInt16), {65535, 65535, 0, 255, 256, 65535, 0});
            for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity(), 9223372036854775808.0})
            {
                if (type == pm::kFloat32) host.data_ptr<float>()[6] = static_cast<float>(bad);
                else host.data_ptr<double>()[6] = bad;
                auto target = pm::full({7}, 12345, options());
                EXPECT_THROW(target.copy_(host.to(GetParam())), std::out_of_range);
                values(target, std::vector<std::uint16_t>(7, 12345));
                EXPECT_THROW(target.fill_(bad), std::out_of_range);
                values(target, std::vector<std::uint16_t>(7, 12345));
            }
        }
    }

    TEST_P(TensorUInt16, PackedHalfwordsPreserveNeighborsDuringStridedWrites)
    {
        constexpr pm::Index COUNT = 16387;
        auto x = pm::full({COUNT}, 65535, options());
        auto odd = x.slice(0, 1, COUNT, 2);
        odd.fill_(256);
        odd.copy_(pm::full({}, 32768, options().dtype(pm::kInt64)));
        const auto host = x.cpu();
        for (pm::Index i = 0; i < COUNT; ++i)
            ASSERT_EQ(host.data_ptr<std::uint16_t>()[i], i % 2 ? 32768 : 65535) << i;
        EXPECT_EQ(x.sum().item<pm::Index>(), (COUNT / 2) * pm::Index(32768 + 65535) + 65535);
        auto target = pm::full({1, 3}, 65535, options());
        target.scatter_add_(1, pm::zeros({1, COUNT}, options().dtype(pm::kInt64)),
            pm::full({1, COUNT}, 65535, options()));
        values(target, {49148, 65535, 65535});
        const auto padded = pm::nn::functional::pad(data({256, 32768, 65535}).view({1, 1, 3}),
            pm::nn::functional::PadFuncOptions({1, 1}).mode(pm::kReplicate));
        values(padded, {256, 256, 32768, 65535, 65535});
    }

    INSTANTIATE_TEST_SUITE_P(Backends, TensorUInt16, ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan));
}
