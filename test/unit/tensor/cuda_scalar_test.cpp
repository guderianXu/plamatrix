#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <string>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>

namespace
{
    namespace pm = plamatrix;
    class TensorCudaScalar : public ::testing::TestWithParam<pm::ScalarType>
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(pm::kCUDA, GetParam())) GTEST_SKIP();
        }

        pm::TensorOptions options() const
        {
            return pm::TensorOptions().device(pm::kCPU).dtype(GetParam());
        }

        void equal(const pm::Tensor& actual, const pm::Tensor& expected)
        {
            const auto a = actual.cpu().contiguous(), b = expected.cpu().contiguous();
            ASSERT_EQ(a.sizes(), b.sizes());
            ASSERT_EQ(a.dtype(), b.dtype());
            if (a.numel() == 0) return;
            if (a.dtype() == pm::kFloat32 || a.dtype() == pm::kFloat64)
            {
                for (pm::Index i = 0; i < a.numel(); ++i)
                {
                    const double value = a.dtype() == pm::kFloat32 ? a.data_ptr<float>()[i] : a.data_ptr<double>()[i];
                    const double reference = b.dtype() == pm::kFloat32 ? b.data_ptr<float>()[i] : b.data_ptr<double>()[i];
                    if (std::isnan(reference)) EXPECT_TRUE(std::isnan(value));
                    else if (std::isinf(reference)) EXPECT_EQ(value, reference);
                    else
                    {
                        EXPECT_NEAR(value, reference, (a.dtype() == pm::kFloat32 ? 1e-6 : 1e-12) *
                            std::max(1.0, std::abs(reference)));
                        if (reference == 0) EXPECT_EQ(std::signbit(value), std::signbit(reference));
                    }
                }
            }
            else
                EXPECT_EQ(std::memcmp(pm::internal::tensor::Access::storage(a).pointer(),
                    pm::internal::tensor::Access::storage(b).pointer(),
                    a.numel() * pm::internal::tensor::scalarBytes(a.dtype())), 0);
        }
    };

    TEST_P(TensorCudaScalar, ScalarArithmeticClampPromotionAndOffsetMatchCpu)
    {
        const auto full = pm::arange(-517, 517, options().dtype(pm::kInt64)).to(GetParam());
        const auto host = full.narrow(0, 1, 1032).reshape({24, 43});
        const auto input = full.to(pm::kCUDA).narrow(0, 1, 1032).reshape({24, 43});
        using Operation = std::function<pm::Tensor(const pm::Tensor&)>;
        std::vector<std::pair<std::string, Operation>> operations{
            {"add", [](const auto& x) { return x.add(7); }},
            {"sub", [](const auto& x) { return x.sub(-3); }},
            {"mul", [](const auto& x) { return x.mul(3); }},
            {"bool scalar", [](const auto& x) { return x.add(true).mul(false); }},
            {"div", [](const auto& x) { return x.div(2); }},
            {"float promotion", [](const auto& x) { return x.mul(1.5); }},
            {"alpha", [](const auto& x) { return x.add(2, 3); }},
            {"remainder", [](const auto& x) { return x.remainder(2); }},
            {"clamp", [](const auto& x) { return x.clamp(-2, 5); }},
            {"clamp lower", [](const auto& x) { return x.clamp(2, std::nullopt); }},
            {"clamp upper", [](const auto& x) { return x.clamp(std::nullopt, 5); }},
            {"clamp reversed", [](const auto& x) { return x.clamp(8, 2); }},
            {"clamp promote", [](const auto& x) { return x.clamp(-1.25, 2.75); }}};
        if (GetParam() != pm::kFloat32 && GetParam() != pm::kFloat64)
        {
            operations.push_back({"xor", [](const auto& x) { return x.bitwise_xor(7); }});
            operations.push_back({"and", [](const auto& x) { return x.bitwise_and(3); }});
            operations.push_back({"left", [](const auto& x) { return x.bitwise_left_shift(2); }});
            operations.push_back({"right", [](const auto& x) { return x.bitwise_right_shift(1); }});
            operations.push_back({"invalid shift", [](const auto& x) { return x.bitwise_left_shift(-1); }});
        }
        else
            operations.push_back({"atan2", [](const auto& x) { return x.atan2(2.5); }});
        for (const auto& operation : operations)
        {
            SCOPED_TRACE(operation.first);
            equal(operation.second(input), operation.second(host));
            equal(operation.second(input.transpose(0, 1)), operation.second(host.transpose(0, 1)));
            equal(operation.second(input.narrow(0, 0, 0)), operation.second(host.narrow(0, 0, 0)));
        }
        EXPECT_THROW(input.clamp(std::nullopt, std::nullopt), std::invalid_argument);
        if (GetParam() == pm::kBool) EXPECT_THROW(input.sub(false), std::invalid_argument);
        if (GetParam() == pm::kFloat32 || GetParam() == pm::kFloat64)
            EXPECT_THROW(input.bitwise_and(1), std::invalid_argument);
        else EXPECT_THROW(input.add(2, 1.0), std::invalid_argument);
    }

    TEST_P(TensorCudaScalar, SpecialValuesAndFullWidthIntegerScalars)
    {
        if (GetParam() == pm::kFloat32 || GetParam() == pm::kFloat64)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double inf = std::numeric_limits<double>::infinity();
            auto host = pm::empty({6}, options());
            const double values[]{-inf, -0.0, 0.0, 1.0, inf, nan};
            for (int i = 0; i < 6; ++i)
                if (GetParam() == pm::kFloat32) host.data_ptr<float>()[i] = static_cast<float>(values[i]);
                else host.data_ptr<double>()[i] = values[i];
            const auto input = host.to(pm::kCUDA);
            for (const auto bounds : {std::pair<double, double>{-0.0, 0.0}, {nan, 1.0}, {-1.0, nan}, {3.0, -2.0}})
                equal(input.clamp(bounds.first, bounds.second), host.clamp(bounds.first, bounds.second));
            equal(input.mul(-0.0), host.mul(-0.0));
            equal(input.div(0.0), host.div(0.0));
            equal(input.remainder(2.5), host.remainder(2.5));
        }
        else if (GetParam() == pm::kInt64)
        {
            std::vector<pm::Index> values{INT64_MIN, INT64_MAX, (pm::Index(1) << 54) + 1,
                -(pm::Index(1) << 54) - 3, 0, -1};
            const auto host = pm::from_blob(values.data(), {6}, options());
            const auto input = host.to(pm::kCUDA);
            const pm::Index scalar = (pm::Index(1) << 54) + 3;
            equal(input.add(scalar), host.add(scalar));
            equal(input.sub(scalar), host.sub(scalar));
            equal(input.mul(scalar), host.mul(scalar));
            equal(input.bitwise_xor(scalar), host.bitwise_xor(scalar));
            equal(input.clamp(-scalar, scalar), host.clamp(-scalar, scalar));
        }
    }

    INSTANTIATE_TEST_SUITE_P(Dtypes, TensorCudaScalar, ::testing::Values(
        pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kInt32, pm::kUInt8, pm::kUInt16, pm::kBool));
}
