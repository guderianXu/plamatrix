#include <array>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/nn/functional.h>
#include <plamatrix/internal/tensor/storage.h>

namespace
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;
    class TensorCudaFrontends : public ::testing::TestWithParam<pm::ScalarType>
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
            EXPECT_EQ(std::memcmp(pm::internal::tensor::Access::storage(a).pointer(),
                pm::internal::tensor::Access::storage(b).pointer(),
                a.numel() * pm::internal::tensor::scalarBytes(a.dtype())), 0);
        }

        pm::Tensor values(std::vector<pm::Index> shape)
        {
            pm::Index count = 1;
            for (const auto size : shape) count *= size;
            auto result = pm::arange(count, options().dtype(pm::kInt64)).remainder(251).sub(125).to(GetParam());
            if (GetParam() == pm::kInt64) result = result.add((pm::Index(1) << 54) + 3);
            if (GetParam() == pm::kFloat32)
            {
                result.data_ptr<float>()[1] = std::numeric_limits<float>::quiet_NaN();
                result.data_ptr<float>()[2] = -0.0f;
                result.data_ptr<float>()[3] = std::numeric_limits<float>::infinity();
            }
            if (GetParam() == pm::kFloat64)
            {
                result.data_ptr<double>()[1] = std::numeric_limits<double>::quiet_NaN();
                result.data_ptr<double>()[2] = -0.0;
                result.data_ptr<double>()[3] = -std::numeric_limits<double>::infinity();
            }
            return result.reshape(shape);
        }
    };

    TEST_P(TensorCudaFrontends, ReplicatePaddingPreservesOffsetsCropsAndAllPayloadBits)
    {
        const auto full = values({3, 3, 5, 259});
        const auto host = full.narrow(0, 1, 2);
        const auto input = full.to(pm::kCUDA).narrow(0, 1, 2);
        for (const auto& pads : std::vector<std::vector<pm::Index>>{
            {2, 3, 1, 2}, {-2, 4, -1, 3}, {260, 1, 7, 0}, {-259, 260, 0, 0}, {0, 0, 0, 0}})
        {
            const auto config = F::PadFuncOptions(pads).mode(pm::kReplicate);
            equal(F::pad(input, config), F::pad(host, config));
            equal(F::pad(input.select(0, 0), config), F::pad(host.select(0, 0), config));
        }
        const auto config = F::PadFuncOptions({1, 2, 1, 2}).mode(pm::kReplicate);
        equal(F::pad(full.to(pm::kCUDA), config), F::pad(full, config));
        equal(F::pad(input.transpose(2, 3), config), F::pad(host.transpose(2, 3), config));
        const auto tiny = full.reshape({full.numel()}).narrow(0, 1, 1).reshape({1, 1, 1});
        equal(F::pad(tiny.to(pm::kCUDA), config), F::pad(tiny, config));
        EXPECT_THROW(F::pad(input, F::PadFuncOptions({0, 0, -6, 7}).mode(pm::kReplicate)), std::invalid_argument);
    }

    TEST_P(TensorCudaFrontends, EmptyWideShapesAndOtherSpatialRanksRetainGeneralSemantics)
    {
        const auto wide = pm::empty({0, 1, pm::Index(1) << 33, 1}, options());
        const auto config = F::PadFuncOptions({1, 2, 1, 2}).mode(pm::kReplicate);
        equal(F::pad(wide.to(pm::kCUDA), config), F::pad(wide, config));
        const auto host = values({2, 3, 4});
        const auto one = F::PadFuncOptions({1, 2}).mode(pm::kReplicate);
        const auto three = F::PadFuncOptions({1, 2, 1, 0, 1, 0}).mode(pm::kReplicate);
        equal(F::pad(host.to(pm::kCUDA), one), F::pad(host, one));
        equal(F::pad(host.reshape({1, 2, 3, 4}).to(pm::kCUDA), three),
            F::pad(host.reshape({1, 2, 3, 4}), three));
    }

    TEST_P(TensorCudaFrontends, ScalarPredicatesMatchCpuIncludingWrappingAndPromotion)
    {
        const auto full = values({1034});
        const auto host = full.narrow(0, 1, 1032).reshape({24, 43});
        const auto input = full.to(pm::kCUDA).narrow(0, 1, 1032).reshape({24, 43});
        for (const pm::Index value : {pm::Index(-1), pm::Index(0), pm::Index(255), pm::Index(257),
                                     (pm::Index(1) << 54) + 3, pm::Index(INT64_MAX)})
        {
#define PM_COMPARE_CHECK(Name) equal(input.Name(value), host.Name(value)); \
                equal(input.transpose(0, 1).Name(value), host.transpose(0, 1).Name(value));
            PM_COMPARE_CHECK(eq)
            PM_COMPARE_CHECK(ne)
            PM_COMPARE_CHECK(gt)
            PM_COMPARE_CHECK(ge)
            PM_COMPARE_CHECK(lt)
            PM_COMPARE_CHECK(le)
#undef PM_COMPARE_CHECK
        }
        for (const double value : {-0.0, .4, -1.75, 257.5, static_cast<double>((pm::Index(1) << 54) + 3),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::quiet_NaN()})
        {
#define PM_COMPARE_CHECK(Name) equal(input.Name(value), host.Name(value));
            PM_COMPARE_CHECK(eq)
            PM_COMPARE_CHECK(ne)
            PM_COMPARE_CHECK(gt)
            PM_COMPARE_CHECK(ge)
            PM_COMPARE_CHECK(lt)
            PM_COMPARE_CHECK(le)
#undef PM_COMPARE_CHECK
        }
        equal(input.narrow(0, 0, 0).gt(.4), host.narrow(0, 0, 0).gt(.4));
        equal(input.ne(0).logical_and(input.gt(.4)), host.ne(0).logical_and(host.gt(.4)));
        equal(input.nonzero(), host.nonzero());
    }

    INSTANTIATE_TEST_SUITE_P(Dtypes, TensorCudaFrontends, ::testing::Values(
        pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kInt32, pm::kUInt8, pm::kBool));
}
