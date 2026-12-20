#include <cmath>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/linalg.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    using I = pm::Index;
    using Shape = std::vector<I>;

    class TensorLinalgBatch : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::DeviceType device() const { return std::get<0>(GetParam()); }
        pm::ScalarType type() const { return std::get<1>(GetParam()); }
        pm::TensorOptions options() const { return pm::TensorOptions().device(device()).dtype(type()); }
        void SetUp() override
        {
            if (!pm::isAvailable(device(), type())) GTEST_SKIP();
        }

        pm::Tensor tensor(std::vector<double>& data, const Shape& shape) const
        {
            return pm::from_blob(data.data(), shape, pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat64))
                .to(device(), type(), false, true);
        }

        void checkSolve(I n, bool shared, bool right)
        {
            SCOPED_TRACE(::testing::Message() << n << " shared=" << shared << " right=" << right);
            constexpr I r = 3;
            // Cyclically permuted rows force partial pivoting. All inputs are exact in both dtypes.
            const I systems = shared ? 1 : 2;
            std::vector<double> a(systems * n * n), b(6 * n * r);
            for (I s = 0; s < systems; ++s)
                for (I i = 0; i < n; ++i)
                    for (I j = 0; j < n; ++j)
                        a[(s * n + i) * n + j] = (i + 1) % n == j ? 5 + s : ((3 * i + j + s) % 7 - 3) / 128.0;
            for (I i = 0; i < 6 * n * r; ++i) b[i] = ((i * 5 + i / 7) % 29 - 14) / 8.0;
            auto lhs = tensor(a, shared ? Shape{n, n} : Shape{2, 1, n, n});
            auto rhs = tensor(b, {2, 3, n, r});
            if (!shared) rhs = rhs.narrow(0, 1, 1);
            if (right) rhs = rhs.transpose(-2, -1);
            auto [x, info] = pm::linalg::solve_ex(lhs, rhs, !right, true);
            ASSERT_EQ(info.sizes(), (Shape{2, 3}));
            EXPECT_EQ(info.dtype(), pm::kInt32);
            EXPECT_EQ(info.ne(0).nonzero().size(0), 0);
            EXPECT_EQ(x.device(), lhs.device());
            EXPECT_EQ(x.dtype(), type());
            ASSERT_EQ(x.sizes(), (right ? Shape{2, 3, r, n} : Shape{2, 3, n, r}));
            if (right) x = x.transpose(-2, -1);
            const auto host = x.cpu().to(pm::kFloat64).contiguous();
            const auto* v = host.data_ptr<double>();
            for (I p = 0; p < 6; ++p)
                for (I i = 0; i < n; ++i)
                    for (I j = 0; j < r; ++j)
                    {
                        double sum = 0;
                        for (I k = 0; k < n; ++k)
                            sum += a[(shared ? 0 : p / 3 * n * n) + (right ? k * n + i : i * n + k)] *
                                   v[(p * n + k) * r + j];
                        const auto expected = b[((shared ? p : 3 + p % 3) * n + i) * r + j];
                        ASSERT_NEAR(sum, expected, type() == pm::kFloat32 ? 2e-5 : 1e-12);
                    }
            EXPECT_EQ((lhs - tensor(a, lhs.sizes())).abs().max().item<double>(), 0);
            auto original = tensor(b, {2, 3, n, r});
            if (!shared) original = original.narrow(0, 1, 1);
            EXPECT_EQ(((right ? rhs.transpose(-2, -1) : rhs) - original).abs().max().item<double>(), 0);
        }
    };

    TEST_P(TensorLinalgBatch, PivotedMultiRhsResidual)
    {
        for (I n : {3, 8, 9, 16, 32, 64, 65, 97})
            for (bool shared : {false, true})
                for (bool right : {false, true}) checkSolve(n, shared, right);
    }

    TEST_P(TensorLinalgBatch, SingularInfoVectorAndEmptyRhs)
    {
        for (I n : {3, 9, 32, 64, 65, 97})
        {
            SCOPED_TRACE(n);
            std::vector<double> a(3 * n * n, 0);
            for (I i = 0; i < 3 * n; ++i) a[i * n + i % n] = 2;
            a[0] = a.back() = 0;
            const auto lhs = tensor(a, {3, n, n});
            auto b = pm::ones({n}, options());
            for (const auto& rhs : {b, pm::empty({n, 0}, options())})
            {
                const auto [x, info] = pm::linalg::solve_ex(lhs, rhs);
                ASSERT_EQ(info.sizes(), Shape{3});
                const auto host = info.cpu();
                const auto* status = host.data_ptr<std::int32_t>();
                EXPECT_EQ(status[0], 1);
                EXPECT_EQ(status[1], 0);
                EXPECT_EQ(status[2], n);
                if (rhs.numel())
                {
                    ASSERT_EQ(x.sizes(), (Shape{3, n}));
                    EXPECT_EQ((x.narrow(0, 1, 1) - 0.5).abs().max().item<double>(), 0);
                }
                else EXPECT_EQ(x.numel(), 0);
                EXPECT_THROW(pm::linalg::solve_ex(lhs, rhs, true, true), std::runtime_error);
            }
            const auto [x, info] = pm::linalg::solve_ex(lhs.narrow(0, 2, 1), pm::ones({5, n, 2}, options()));
            EXPECT_EQ(info.ne(n).nonzero().size(0), 0);
            const auto [empty, empty_info] = pm::linalg::solve_ex(lhs.narrow(0, 0, 1), pm::empty({0, n, 2}, options()));
            EXPECT_EQ(empty.numel(), 0);
            EXPECT_EQ(empty_info.numel(), 0);
        }
    }

    TEST_P(TensorLinalgBatch, MatmulStridedBroadcastAndOffset)
    {
        constexpr I m = 13, k = 37, n = 17, batches = 23;
        for (int mode : {0, 1, 2})
        {
            const I na = mode == 1 ? 1 : batches, nb = mode == 2 ? 1 : batches;
            std::vector<double> a(na * k * (m + 1)), b(nb * n * k);
            for (I i = 0; i < I(a.size()); ++i) a[i] = (i % 13 - 6) / 4.0;
            for (I i = 0; i < I(b.size()); ++i) b[i] = (i % 11 - 5) / 8.0;
            const auto lhs = tensor(a, {na, k, m + 1}).narrow(2, 1, m).transpose(1, 2);
            const auto rhs = tensor(b, {nb, n, k}).transpose(1, 2);
            const auto out = lhs.matmul(rhs).cpu().to(pm::kFloat64).contiguous();
            ASSERT_EQ(out.sizes(), (Shape{batches, m, n}));
            for (I p = 0; p < batches; ++p)
                for (I i = 0; i < m; ++i)
                    for (I j = 0; j < n; ++j)
                    {
                        double sum = 0;
                        for (I t = 0; t < k; ++t)
                            sum += a[((p % na) * k + t) * (m + 1) + i + 1] * b[((p % nb) * n + j) * k + t];
                        ASSERT_EQ(out.data_ptr<double>()[(p * m + i) * n + j], sum);
                    }
        }
    }

    TEST(TensorLinalgBatchCuda, ChunkBoundaryKeepsPivotAndRhsOffsets)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        constexpr I count = 65537, n = 9;
        const auto opts = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kFloat32);
        auto a = pm::zeros({count, n, n}, opts);
        for (I i = 0; i < n; ++i) a.narrow(1, i, 1).narrow(2, (i + 1) % n, 1).fill_(2);
        a.narrow(0, count - 2, 1).fill_(0);
        auto b = pm::ones({count, n, 1}, opts);
        b.narrow(0, count - 1, 1).fill_(7);
        const auto [x, info] = pm::linalg::solve_ex(a, b);
        EXPECT_EQ(info.narrow(0, count - 2, 1).item<int>(), 1);
        EXPECT_EQ(info.ne(0).nonzero().size(0), 1);
        EXPECT_EQ((x.narrow(0, 0, count - 2) - 0.5).abs().max().item<double>(), 0);
        EXPECT_EQ((x.narrow(0, count - 1, 1) - 3.5).abs().max().item<double>(), 0);
    }

    TEST(TensorLinalgBatchCpu, MatmulFromOpenMpWorkers)
    {
        if (!pm::isAvailable(pm::kCPU, pm::kFloat32)) GTEST_SKIP();
        const auto opts = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (I n : {3, 9, 33})
        {
            const auto a = pm::full({1, n, n}, 0.5, opts);
            const auto b = pm::full({2048, n, 3}, 0.25, opts);
            double errors[2] = {};
#pragma omp parallel for num_threads(2)
            for (int i = 0; i < 2; ++i)
            {
                const auto output = a.matmul(b);
                errors[i] = (output - n / 8.0).abs().max().item<double>();
            }
            EXPECT_EQ(errors[0], 0);
            EXPECT_EQ(errors[1], 0);
        }
    }

    INSTANTIATE_TEST_SUITE_P(CpuCuda, TensorLinalgBatch, ::testing::Combine(
        ::testing::Values(pm::kCPU, pm::kCUDA), ::testing::Values(pm::kFloat32, pm::kFloat64)));
}
