#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <random>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>
#ifdef PLAMATRIX_WITH_VULKAN
#include <plamatrix/internal/vulkan/native.h>
#endif

namespace
{
    namespace pm = plamatrix;
    class TensorResidency : public ::testing::TestWithParam<pm::DeviceType>
    {
    protected:
        pm::DeviceType device() const { return GetParam(); }
        pm::TensorOptions options(pm::ScalarType type) const { return pm::TensorOptions().device(device()).dtype(type); }
        void SetUp() override
        {
            if (!pm::isAvailable(device(),pm::kInt64)) GTEST_SKIP() << "Backend unavailable";
#ifdef PLAMATRIX_WITH_VULKAN
            const auto* disabled = std::getenv("PLAMATRIX_VULKAN_DISABLE_SHADER_INT64");
            if (device() == pm::kVulkan && disabled && std::string(disabled) == "1")
            {
                auto context = pm::internal::tensor::contextFor(device(),pm::kInt64);
                EXPECT_FALSE(pm::internal::vulkan::NativeAccess::runtime(*context->execution).supportsShaderInt64());
            }
#endif
        }
        std::uint64_t downloads() const
        {
            const auto context = pm::internal::tensor::contextFor(device(),pm::kInt64);
            std::lock_guard<std::recursive_mutex> lock(context->mutex);
            return context->host_download_bytes;
        }
        void equal(const pm::Tensor& actual, const pm::Tensor& reference)
        {
            const auto a = actual.cpu().contiguous(), b = reference.cpu().contiguous();
            ASSERT_EQ(a.sizes(),b.sizes());
            ASSERT_EQ(a.dtype(),b.dtype());
            const auto size = a.dtype() == pm::kInt64 || a.dtype() == pm::kFloat64 ? 8 :
                a.dtype() == pm::kFloat32 || a.dtype() == pm::kInt32 ? 4 : a.dtype() == pm::kUInt16 ? 2 : 1;
            const auto pointer = [](const pm::Tensor& x) -> const void*
            {
                switch (x.dtype())
                {
                case pm::kFloat32: return x.data_ptr<float>();
                case pm::kFloat64: return x.data_ptr<double>();
                case pm::kInt64: return x.data_ptr<pm::Index>();
                case pm::kInt32: return x.data_ptr<std::int32_t>();
                case pm::kUInt16: return x.data_ptr<std::uint16_t>();
                case pm::kBool: return x.data_ptr<bool>();
                default: return x.data_ptr<std::uint8_t>();
                }
            };
            const auto* actual_bytes = static_cast<const unsigned char*>(pointer(a));
            const auto* expected_bytes = static_cast<const unsigned char*>(pointer(b));
            if (!a.numel() || std::memcmp(actual_bytes, expected_bytes, size * a.numel()) == 0)
                return;
            for (pm::Index i = 0; i < a.numel(); ++i)
            {
                ASSERT_EQ(std::memcmp(actual_bytes + i * size, expected_bytes + i * size, size), 0)
                    << "First differing element " << i << " of " << a.numel()
                    << ", dtype " << static_cast<int>(a.dtype());
            }
        }
    };
    TEST_P(TensorResidency, AllDtypePairsStayResidentAndMatchCpu)
    {
        const std::array<pm::ScalarType,7> types{pm::kFloat32,pm::kFloat64,pm::kInt64,pm::kBool,pm::kUInt8,pm::kUInt16,pm::kInt32};
        for (const auto source_type : types)
        {
            if (!pm::isAvailable(device(),source_type)) continue;
            const auto host = pm::arange(-255,255,pm::TensorOptions().device(pm::kCPU).dtype(source_type == pm::kBool ? pm::kInt32 : source_type))
                .to(source_type).reshape({3,170}).transpose(0,1).slice(0,1,165,3);
            const auto input = host.to(device());
            for (const auto target_type : types)
            {
                if (!pm::isAvailable(device(),target_type)) continue;
                SCOPED_TRACE(static_cast<int>(source_type)*10+static_cast<int>(target_type));
                const auto before = downloads();
                const auto converted = input.to(target_type);
                EXPECT_EQ(downloads(),before);
                equal(converted,host.to(target_type));
                auto target = pm::full({input.size(0),6},7,options(target_type));
                auto view = target.slice(1,1,6,2);
                const auto before_copy = downloads();
                view.copy_(input.select(1,0).reshape({input.size(0),1}));
                EXPECT_EQ(downloads(),before_copy);
                auto expected = pm::full(target.sizes(),7,options(target_type).device(pm::kCPU));
                expected.slice(1,1,6,2).copy_(host.select(1,0).reshape({host.size(0),1}));
                equal(target,expected);
            }
        }
    }
    TEST_P(TensorResidency, FloatCastValidationIsAtomicAndPreservesBooleanNanSemantics)
    {
        if (!pm::isAvailable(device(),pm::kFloat32)) GTEST_SKIP();
        const std::array<float,7> values{1.5f,-2.5f,0.f,-0.f,std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),9223372036854775808.f};
        auto host = pm::from_blob(const_cast<float*>(values.data()),{7},options(pm::kFloat32).device(pm::kCPU));
        auto input = host.to(device());
        for (const auto type : {pm::kInt64,pm::kInt32,pm::kUInt8,pm::kUInt16})
        {
            auto target = pm::full({7},42,options(type));
            const auto before = downloads();
            EXPECT_THROW(target.copy_(input),std::out_of_range);
            EXPECT_EQ(downloads(),before);
            equal(target,pm::full({7},42,options(type).device(pm::kCPU)));
        }
        const auto before = downloads();
        auto mask = input.to(pm::kBool);
        EXPECT_EQ(downloads(),before);
        equal(mask,host.to(pm::kBool));
    }
    TEST_P(TensorResidency, RemainderHandlesSignedLimitsAndEitherDivisorSign)
    {
        constexpr auto low = std::numeric_limits<pm::Index>::min();
        constexpr auto high = std::numeric_limits<pm::Index>::max();
        std::array<pm::Index, 8> a{low, low, low, low, high, 1, -1, 0};
        std::array<pm::Index, 8> b{3, -3, -1, low, low, low, 3, -3};
        const std::array<pm::Index, 8> expected{1, -2, 0, 0, -1, low + 1, 2, 0};
        const auto host = options(pm::kInt64).device(pm::kCPU);
        const auto x = pm::from_blob(a.data(), {8}, host).to(device());
        const auto y = pm::from_blob(b.data(), {8}, host).to(device());
        const auto actual = x.remainder(y).cpu();
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_EQ(actual.data_ptr<pm::Index>()[i], expected[i]) << i;
    }

    TEST_P(TensorResidency, WideIntegersArithmeticAndFloatRoundingRemainExact)
    {
        std::mt19937_64 random(173);
        std::vector<pm::Index> a(513),b(513);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            const auto bits = random();
            std::memcpy(&a[i],&bits,sizeof(bits));
            b[i] = static_cast<pm::Index>(random()%127)-63;
            if (!b[i]) b[i] = 1;
        }
        a[0] = std::numeric_limits<pm::Index>::min(); a[1] = std::numeric_limits<pm::Index>::max();
        a[2] = (pm::Index(1)<<62)+(pm::Index(1)<<38)+1;
        const auto ah = pm::from_blob(a.data(),{513},options(pm::kInt64).device(pm::kCPU));
        const auto bh = pm::from_blob(b.data(),{513},options(pm::kInt64).device(pm::kCPU));
        const auto x = ah.to(device()), y = bh.to(device());
        const auto before_remainder = downloads();
        const auto remainder = x.remainder(y);
        const auto count_bytes = downloads() - before_remainder;
        // The zero-divisor check reads only a count: mapped CUDA count or the copied Int64 fallback.
        if (device() == pm::kCUDA) EXPECT_TRUE(count_bytes == 0 || count_bytes == sizeof(pm::Index));
        else EXPECT_EQ(count_bytes, sizeof(pm::Index));
        {
            SCOPED_TRACE("remainder");
            equal(remainder,ah.remainder(bh));
        }
        const auto before = downloads();
        std::vector<pm::Tensor> results{x.add(y),x.sub(y),x.mul(y),x.neg(),x.abs(),
            x.bitwise_xor(y),x.bitwise_and(y),x.bitwise_left_shift(y),x.bitwise_right_shift(y),x.clamp(-100,100)};
        EXPECT_EQ(downloads(),before);
        const std::vector<pm::Tensor> refs{ah.add(bh),ah.sub(bh),ah.mul(bh),ah.neg(),ah.abs(),
            ah.bitwise_xor(bh),ah.bitwise_and(bh),ah.bitwise_left_shift(bh),ah.bitwise_right_shift(bh),ah.clamp(-100,100)};
        for (std::size_t i = 0; i < refs.size(); ++i) { SCOPED_TRACE(i); equal(results[i],refs[i]); }
        for (const auto type : {pm::kFloat32,pm::kFloat64})
        {
            if (!pm::isAvailable(device(),type)) continue;
            const auto prior = downloads();
            const auto real = x.to(type);
            EXPECT_EQ(downloads(),prior);
            SCOPED_TRACE("integer to floating point");
            equal(real,ah.to(type));
        }
        const auto prior = downloads();
        const auto reduced = x.reshape({3,171}).max(1);
        EXPECT_EQ(downloads(),prior);
        const auto expected = ah.reshape({3,171}).max(1);
        equal(std::get<0>(reduced),std::get<0>(expected));
        equal(std::get<1>(reduced),std::get<1>(expected));
    }
    TEST_P(TensorResidency, IntegralConversionBoundariesAndEmptyViews)
    {
        for (const auto type : {pm::kFloat32,pm::kFloat64})
        {
            if (!pm::isAvailable(device(),type)) continue;
            for (const auto target : {pm::kInt32,pm::kInt64,pm::kUInt8,pm::kUInt16})
            {
                const double limit = target == pm::kInt32 ? 2147483648.0 : 9223372036854775808.0;
                const double last = type == pm::kFloat32 ? static_cast<double>(std::nextafter(static_cast<float>(limit),0.f)) :
                    std::nextafter(limit,0.0);
                auto host = pm::empty({6},options(type).device(pm::kCPU));
                const std::array<double,6> values{-limit,last,-1.75,255.75,256.25,-0.0};
                for (std::size_t i = 0; i < values.size(); ++i)
                {
                    if (type == pm::kFloat32) host.data_ptr<float>()[i] = static_cast<float>(values[i]);
                    else host.data_ptr<double>()[i] = values[i];
                }
                const auto input = host.to(device());
                const auto prior = downloads();
                const auto output = input.to(target);
                const auto empty = input.slice(0,0,0).to(target);
                EXPECT_EQ(empty.numel(),0);
                EXPECT_EQ(empty.device(),input.device());
                EXPECT_EQ(downloads(),prior);
                equal(output,host.to(target));
            }
        }
    }
    TEST_P(TensorResidency, ScatterSubgroupsRetainFullInt64BitsAndModularOverflow)
    {
        constexpr pm::Index LENGTH = 1031, BINS = 128;
        std::vector<pm::Index> source(2 * LENGTH), indices(2 * LENGTH), expected(2 * BINS);
        std::vector<std::uint64_t> accumulated(2 * BINS, std::uint64_t(INT64_MAX));
        std::mt19937_64 random(0x51f7);
        for (pm::Index row = 0; row < 2; ++row)
            for (pm::Index j = 0; j < LENGTH; ++j)
            {
                const auto bits = random();
                const auto bin = row == 0 ? 0 : (j * 13 + j / 7) % BINS;
                std::memcpy(&source[row * LENGTH + j], &bits, sizeof(bits));
                indices[row * LENGTH + j] = bin;
                accumulated[row * BINS + bin] += bits;
            }
        std::memcpy(expected.data(), accumulated.data(), expected.size() * sizeof(pm::Index));
        const auto host_options = options(pm::kInt64).device(pm::kCPU);
        const auto src = pm::from_blob(source.data(), {2, LENGTH}, host_options).to(device());
        const auto ids = pm::from_blob(indices.data(), {2, LENGTH}, host_options).to(device());
        auto output = pm::full({2, BINS}, pm::Index(INT64_MAX), options(pm::kInt64));
        const auto before = downloads();
        output.scatter_add_(1, ids, src);
        EXPECT_LE(downloads() - before, 2 * sizeof(pm::Index)); // Only small status values may cross.
        equal(output, pm::from_blob(expected.data(), {2, BINS}, host_options));
    }

    INSTANTIATE_TEST_SUITE_P(Backends,TensorResidency,::testing::Values(pm::kCUDA,pm::kOpenCL,pm::kVulkan));
}
