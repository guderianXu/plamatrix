#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>

namespace
{
    namespace pm = plamatrix;
    namespace impl = pm::internal::tensor;

    bool disabled(const char* name)
    {
        const auto* value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    }

    class NativeFillTransfer : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::DeviceType device() const { return std::get<0>(GetParam()); }
        pm::ScalarType dtype() const { return std::get<1>(GetParam()); }
        pm::TensorOptions options() const { return pm::TensorOptions().device(device()).dtype(dtype()); }
        void SetUp() override
        {
            if (!pm::isAvailable(device(), dtype())) GTEST_SKIP();
        }
        pm::Tensor host(pm::Index count)
        {
            auto value = pm::empty({count}, options().device(pm::kCPU));
            for (pm::Index i = 0; i < count; ++i) put(value, i, i % 7);
            return value;
        }
        void put(pm::Tensor& value, pm::Index i, pm::Index x)
        {
            switch (dtype())
            {
            case pm::kFloat32: value.data_ptr<float>()[i] = static_cast<float>(x); break;
            case pm::kFloat64: value.data_ptr<double>()[i] = static_cast<double>(x); break;
            case pm::kInt64: value.data_ptr<pm::Index>()[i] = x; break;
            case pm::kInt32: value.data_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(x); break;
            case pm::kUInt8: value.data_ptr<std::uint8_t>()[i] = static_cast<std::uint8_t>(x); break;
            case pm::kUInt16: value.data_ptr<std::uint16_t>()[i] = static_cast<std::uint16_t>(x); break;
            case pm::kBool: value.data_ptr<bool>()[i] = x != 0; break;
            }
        }
        const void* pointer(const pm::Tensor& value)
        {
            switch (dtype())
            {
            case pm::kFloat32: return value.data_ptr<float>();
            case pm::kFloat64: return value.data_ptr<double>();
            case pm::kInt64: return value.data_ptr<pm::Index>();
            case pm::kInt32: return value.data_ptr<std::int32_t>();
            case pm::kUInt8: return value.data_ptr<std::uint8_t>();
            case pm::kUInt16: return value.data_ptr<std::uint16_t>();
            default: return value.data_ptr<bool>();
            }
        }
        void equal(const pm::Tensor& actual, const pm::Tensor& expected)
        {
            const auto a = actual.cpu().contiguous(), b = expected.contiguous();
            ASSERT_EQ(a.sizes(), b.sizes());
            if (a.numel()) EXPECT_EQ(std::memcmp(pointer(a), pointer(b),
                a.numel() * impl::scalarBytes(dtype())), 0);
        }
        std::uint64_t downloads(const pm::Tensor& value)
        {
            return impl::Access::storage(value).context->host_download_bytes;
        }
    };

    TEST_P(NativeFillTransfer, DenseAlignmentHeadsTailsAndScalarBits)
    {
        const auto scalar = (pm::Index(1) << 54) + 257;
        for (const pm::Index start : {0, 1, 3})
        for (const pm::Index count : {0, 1, 2, 3, 4, 15, 16, 17, 31, 33, 257})
        {
            auto expected = host(269);
            auto value = expected.to(device(), false, true);
            const auto before = downloads(value);
            value.narrow(0, start, count).fill_(scalar);
            if (device() != pm::kCPU && !disabled("PLAMATRIX_TENSOR_DISABLE_DEVICE_FILL"))
                EXPECT_EQ(downloads(value), before);
            for (pm::Index i = start; i < start + count; ++i) put(expected, i, scalar);
            equal(value, expected);
        }
        auto expected = host(105);
        auto value = expected.to(device(), false, true).reshape({3, 5, 7}).transpose(0, 2);
        value.fill_(pm::Index(-1));
        for (pm::Index i = 0; i < expected.numel(); ++i) put(expected, i, -1);
        equal(value.transpose(0, 2).reshape({105}), expected);
        for (const auto edge : {std::numeric_limits<pm::Index>::min(), std::numeric_limits<pm::Index>::max()})
        {
            expected = host(17);
            value = expected.to(device(), false, true);
            value.fill_(edge);
            for (pm::Index i = 0; i < expected.numel(); ++i) put(expected, i, edge);
            equal(value, expected);
        }
    }

    TEST_P(NativeFillTransfer, StridedOverlappingAndHighRankFillsPreserveUnselectedValues)
    {
        auto expected = host(77);
        auto value = expected.to(device(), false, true).reshape({7, 11});
        value.narrow(0, 1, 4).slice(1, 1, 10, 3).fill_(pm::Index(255));
        for (pm::Index r = 1; r < 5; ++r)
            for (pm::Index c = 1; c < 10; c += 3) put(expected, r * 11 + c, 255);
        equal(value.reshape({77}), expected);
        expected = host(36);
        value = expected.to(device(), false, true).reshape({4, 9});
        const auto before = downloads(value);
        value.slice(1, 0, 9, 2).unfold(0, 3, 1).fill_(pm::Index(0));
        if (device() != pm::kCPU && !disabled("PLAMATRIX_TENSOR_DISABLE_DEVICE_FILL"))
            EXPECT_EQ(downloads(value), before);
        for (pm::Index r = 0; r < 4; ++r)
            for (pm::Index c = 0; c < 9; c += 2) put(expected, r * 9 + c, 0);
        equal(value.reshape({36}), expected);
        expected = host(17);
        value = expected.to(device(), false, true);
        value.unfold(0, 5, 2).fill_(pm::Index(1));
        for (pm::Index i = 0; i < 17; ++i) put(expected, i, 1);
        equal(value, expected);
        expected = host(13);
        value = expected.to(device(), false, true);
        impl::Access::view(value, {5, 7}, {0, 2}, 0).fill_(pm::Index(19));
        for (pm::Index i = 0; i < 13; i += 2) put(expected, i, 19);
        equal(value, expected);
        expected = host(512);
        value = expected.to(device(), false, true).reshape({2, 2, 2, 2, 2, 2, 2, 2, 2});
        value.slice(-1, 0, 2, 2).fill_(pm::Index(17));
        for (pm::Index i = 0; i < 512; i += 2) put(expected, i, 17);
        equal(value.reshape({512}), expected);
    }

    TEST_P(NativeFillTransfer, FloatingSpecialValuesAndRejectedIntegerFillAreAtomic)
    {
        for (const double scalar : {-0.0, std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        {
            auto expected = host(33);
            auto value = expected.to(device(), false, true);
            if (dtype() == pm::kInt64 || dtype() == pm::kInt32 || dtype() == pm::kUInt8 || dtype() == pm::kUInt16)
            {
                if (scalar == 0) continue;
                EXPECT_THROW(value.fill_(scalar), std::out_of_range);
                equal(value, expected);
                auto empty = pm::empty({0}, options());
                EXPECT_THROW(empty.fill_(scalar), std::out_of_range);
            }
            else
            {
                value.fill_(scalar);
                for (pm::Index i = 0; i < expected.numel(); ++i)
                {
                    if (dtype() == pm::kFloat32) expected.data_ptr<float>()[i] = static_cast<float>(scalar);
                    else if (dtype() == pm::kFloat64) expected.data_ptr<double>()[i] = scalar;
                    else expected.data_ptr<bool>()[i] = scalar != 0;
                }
                equal(value, expected);
            }
        }
    }

    TEST_P(NativeFillTransfer, ViewDownloadsReadOnlyLogicalPayloadIncludingEmptyAndScalar)
    {
        const auto reference = host(1048576).reshape({1024, 1024});
        const auto value = reference.to(device(), false, true);
        for (const auto& view : std::array<pm::Tensor, 4>{value.narrow(0, 5, 1),
            value.narrow(0, 3, 3).slice(1, 1, 16, 3), value.select(0, 7).select(0, 5),
            value.narrow(0, 3, 0)})
        {
            const auto before = downloads(value);
            const auto result = view.cpu();
            if (device() != pm::kCPU)
            {
                const auto count = view.numel() && disabled("PLAMATRIX_TENSOR_DISABLE_VIEW_TRANSFER") ?
                    value.numel() : view.numel();
                EXPECT_EQ(downloads(value) - before, count * impl::scalarBytes(dtype()));
            }
            EXPECT_EQ(result.sizes(), view.sizes());
        }
        const auto before = downloads(value);
        EXPECT_EQ(value.select(0, 7).select(0, 5).item<double>(), dtype() == pm::kBool ? 1 : (7 * 1024 + 5) % 7);
        if (device() != pm::kCPU)
            EXPECT_EQ(downloads(value) - before, (disabled("PLAMATRIX_TENSOR_DISABLE_VIEW_TRANSFER") ?
                value.numel() : 1) * impl::scalarBytes(dtype()));
        equal(value.narrow(0, 3, 3).slice(1, 1, 16, 3), reference.narrow(0, 3, 3).slice(1, 1, 16, 3));
    }

    TEST_P(NativeFillTransfer, UploadToSmallGpuViewsDoesNotReadParent)
    {
        auto expected = host(77);
        auto value = expected.to(device(), false, true).reshape({7, 11});
        const auto source = host(12).reshape({4, 3});
        const auto before = downloads(value);
        value.narrow(0, 1, 4).slice(1, 1, 10, 3).copy_(source);
        if (device() != pm::kCPU && !disabled("PLAMATRIX_TENSOR_DISABLE_VIEW_TRANSFER"))
            EXPECT_EQ(downloads(value), before);
        for (pm::Index r = 1, i = 0; r < 5; ++r)
            for (pm::Index c = 1; c < 10; c += 3, ++i) put(expected, r * 11 + c, i % 7);
        equal(value.reshape({77}), expected);
    }

    INSTANTIATE_TEST_SUITE_P(Backends, NativeFillTransfer, ::testing::Combine(
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan),
        ::testing::Values(pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kBool, pm::kUInt8, pm::kUInt16, pm::kInt32)));
}
