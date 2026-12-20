#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>

namespace
{
    namespace pm = plamatrix;
    using pm::Index;
    using pm::internal::tensor::Access;

    class TensorBoundary : public ::testing::TestWithParam<pm::DeviceType>
    {
    protected:
        pm::TensorOptions options(pm::ScalarType type) const
        {
            return pm::TensorOptions().device(GetParam()).dtype(type);
        }
        void SetUp() override
        {
            if (!pm::isAvailable(GetParam(), pm::kInt64)) GTEST_SKIP() << "Backend unavailable";
        }
    };

    TEST_P(TensorBoundary, ScaleAfterPromotion)
    {
        const auto left = pm::full({2, 1}, 10, options(pm::kInt64));
        for (auto type : {pm::kUInt8, pm::kUInt16, pm::kInt32, pm::kInt64})
        {
            const Index value = type == pm::kUInt8 ? 200 : type == pm::kUInt16 ? 40000 : 1677721600;
            const auto right = pm::full({3, 2}, value, options(type)).transpose(0, 1).narrow(1, 1, 2);
            for (int scale : {-2, 0, 1, 2})
            {
                const auto plus = left.add(right, scale).cpu();
                const auto minus = left.sub(right, scale).cpu();
                ASSERT_EQ(plus.dtype(), pm::kInt64);
                ASSERT_EQ(minus.dtype(), pm::kInt64);
                ASSERT_EQ(plus.numel(), 4);
                ASSERT_EQ(minus.numel(), 4);
                for (int i = 0; i < 4; ++i)
                {
                    EXPECT_EQ(plus.data_ptr<Index>()[i], 10 + scale * value);
                    EXPECT_EQ(minus.data_ptr<Index>()[i], 10 - scale * value);
                }
            }
            EXPECT_THROW(left.add(right, 0.5), std::invalid_argument);
        }
        const auto byte = pm::full({}, 200, options(pm::kUInt8));
        EXPECT_EQ(byte.add(byte, 2).item<int>(), 88);
        if (pm::isAvailable(GetParam(), pm::kFloat32))
            EXPECT_EQ(pm::zeros({}, options(pm::kFloat32)).add(byte, 2).item<float>(), 400.f);
        if (pm::isAvailable(GetParam(), pm::kFloat64))
        {
            const auto x = pm::zeros({}, options(pm::kFloat64));
            const auto y = pm::full({}, Index(16777217), options(pm::kInt64));
            EXPECT_EQ(x.add(y, 0.5).item<double>(), 8388608.5);
            EXPECT_EQ(x.sub(y, 0.5).item<double>(), -8388608.5);
        }
    }

    TEST_P(TensorBoundary, FloatRemainder)
    {
        if (!pm::isAvailable(GetParam(), pm::kFloat32)) GTEST_SKIP();
        using Limits = std::numeric_limits<float>;
        const float inf = Limits::infinity(), tiny = Limits::denorm_min();
        std::vector<float> a, b;
        for (float x : {1e10f, 1e20f, -1e10f, 0.f, -0.f, 3.f, -3.f, std::nextafter(3.f, 0.f),
                        std::nextafter(3.f, inf), Limits::max(), Limits::min(), 7*tiny, inf, Limits::quiet_NaN()})
            for (float y : {3.f, -3.f, 0.f, -0.f, 3*tiny, -5*tiny, Limits::min(), inf, -inf, Limits::quiet_NaN()})
            {
                a.push_back(x);
                b.push_back(y);
            }
        // Sample the full exponent range, including adjacent values whose difference is subnormal.
        std::mt19937 rng(42);
        const auto finite = [&rng]()
        {
            std::uint32_t bits = rng();
            if ((bits & 0x7f800000u) == 0x7f800000u) bits ^= 0x00800000u;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        };
        for (int i = 0; i < 4096; ++i)
        {
            a.push_back(finite());
            b.push_back(finite());
        }
        for (int exponent = -126; exponent <= -98; ++exponent)
        {
            const float y = std::ldexp(1.f, exponent);
            a.push_back(-std::nextafter(y, 0.f));
            b.push_back(y);
        }
        const Index n = static_cast<Index>(a.size());
        const auto x = pm::from_blob(a.data(), {n}, pm::kFloat32).to(GetParam());
        const auto y = pm::from_blob(b.data(), {n}, pm::kFloat32).to(GetParam());
        const auto out = x.remainder(y).cpu();
        for (Index i = 0; i < n; ++i)
        {
            SCOPED_TRACE(::testing::Message() << a[i] << " % " << b[i]);
            float expected = std::fmod(a[i], b[i]);
            if (expected != 0 && (expected < 0) != (b[i] < 0)) expected += b[i];
            const float actual = out.data_ptr<float>()[i];
            if (std::isnan(expected)) EXPECT_TRUE(std::isnan(actual));
            else EXPECT_EQ(actual, expected);
            if (expected == 0) EXPECT_EQ(std::signbit(actual), std::signbit(expected));
        }
    }

    TEST_P(TensorBoundary, SignedZeroAndOrientation)
    {
        for (auto type : {pm::kFloat32, pm::kFloat64})
        {
            if (!pm::isAvailable(GetParam(), type)) continue;
            for (double value : {0., -0.})
            {
                const auto x = pm::full({}, value, options(type));
                const auto negative = x.neg();
                EXPECT_EQ(std::signbit(negative.item<double>()), !std::signbit(value));
                EXPECT_FALSE(std::signbit(x.abs().item<double>()));
                const auto angle = negative.atan2(-1.);
                EXPECT_NEAR(angle.item<double>(), std::atan2(-value, -1.), type == pm::kFloat32 ? 2e-7 : 1e-15);
                // Both ends of the angle interval wrap to the same orientation bin.
                const double pi = std::acos(-1.);
                const auto bin = ((angle + pi) * (18 / pi) + 0.5).floor().to(pm::kInt64).remainder(36);
                EXPECT_EQ(bin.item<Index>(), 0);
            }
        }
    }

    TEST_P(TensorBoundary, EmptyAndStridedViews)
    {
        const auto x = pm::arange(3, options(pm::kInt64));
        const auto empty = x.slice(0, 0, 3, 2).narrow(0, 2, 0);
        EXPECT_EQ(empty.numel(), 0);
        EXPECT_EQ(empty.data_ptr<Index>(), nullptr);
        EXPECT_EQ(empty.clone().numel(), 0);
        EXPECT_EQ(x.unfold(0, 0, 1).select(0, 3).data_ptr<Index>(), nullptr);
        EXPECT_EQ(x.unfold(0, 2, 1).select(0, 1).select(0, 1).item<Index>(), 2);
        const auto max = std::numeric_limits<Index>::max();
        const auto zero = pm::empty({0, max}, options(pm::kInt64));
        EXPECT_EQ(zero.select(1, max - 1).data_ptr<Index>(), nullptr);
        EXPECT_THROW(zero.unfold(1, 0, 1), std::overflow_error);
        const auto one = x.slice(0, 1, 3, max);
        EXPECT_EQ(one.select(0, 0).item<Index>(), 1);
        EXPECT_EQ(one.narrow(0, 1, 0).data_ptr<Index>(), nullptr);
        EXPECT_THROW(one.slice(0, 0, 1, 2), std::overflow_error);
        EXPECT_THROW(Access::view(x, {2}, {2}, 1), std::out_of_range);
        EXPECT_THROW(Access::view(x, {2}, {max}, 1), std::overflow_error);
        EXPECT_THROW(Access::view(x, {3}, {max}, 0), std::overflow_error);
        EXPECT_THROW(Access::view(x, {2}, {}, 0), std::invalid_argument);
        EXPECT_THROW(Access::view(x, {2}, {-1}, 0), std::invalid_argument);
        EXPECT_THROW(Access::view(x, {1}, {1}, -1), std::invalid_argument);
        EXPECT_EQ(Access::view(x, {4}, {0}, 2).sum().item<Index>(), 8);
    }

    INSTANTIATE_TEST_SUITE_P(Devices, TensorBoundary,
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan));

    template <typename T>
    void checkRound(pm::ScalarType type)
    {
        if (!pm::isAvailable(pm::kCPU, type)) return;
        const T inf = std::numeric_limits<T>::infinity();
        std::vector<T> input{0, -T(0), T(0.5), T(-0.5), T(1.5), T(-1.5), T(2.5), T(-2.5),
            std::nextafter(T(0.5), T(0)), std::nextafter(T(0.5), inf), inf, -inf, std::numeric_limits<T>::max()};
        const T expected[] = {0, -T(0), 0, -T(0), 2, -2, 2, -2, 0, 1, inf, -inf, std::numeric_limits<T>::max()};
        const auto period = input.size();
        // Cross the OpenMP threshold so the calling thread and worker threads both round values.
        input.resize(32768);
        for (std::size_t i = period; i < input.size(); ++i) input[i] = input[i % period];
        const auto x = pm::from_blob(input.data(), {static_cast<Index>(input.size())}, type);
        for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO})
        {
            struct Restore
            {
                int previous = std::fegetround();
                ~Restore() { std::fesetround(previous); }
            } restore;
            ASSERT_EQ(std::fesetround(mode), 0);
            const auto result = x.round();
            EXPECT_EQ(std::fegetround(), mode);
            for (std::size_t i = 0; i < input.size(); ++i)
            {
                const T actual = result.template data_ptr<T>()[i];
                ASSERT_EQ(actual, expected[i % period]) << mode << " " << i;
                ASSERT_EQ(std::signbit(actual), std::signbit(expected[i % period])) << mode << " " << i;
            }
        }
    }

    TEST(TensorBoundaryCpu, RoundTiesToEvenRegardlessOfCallerMode)
    {
        checkRound<float>(pm::kFloat32);
        checkRound<double>(pm::kFloat64);
    }
}
