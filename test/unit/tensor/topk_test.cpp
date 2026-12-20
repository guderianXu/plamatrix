#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <vector>

#include <plamatrix/nn.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;

    template <typename Scalar>
    constexpr pm::ScalarType scalarType()
    {
        return std::is_same_v<Scalar, float> ? pm::kFloat32 :
               std::is_same_v<Scalar, double> ? pm::kFloat64 : pm::kInt64;
    }

    template <typename Scalar>
    pm::Tensor tensorFrom(const std::vector<Scalar>& data, std::vector<pm::Index> shape, pm::DeviceType device)
    {
        return pm::from_blob(const_cast<Scalar*>(data.data()), std::move(shape),
            pm::TensorOptions().dtype(scalarType<Scalar>()).device(pm::kCPU)).clone().to(device);
    }

    template <typename Scalar>
    void checkTopk(const pm::Tensor& input, pm::Index k, pm::Index dim, bool largest, bool sorted = true)
    {
        const auto [values, indices] = pm::topk(input, k, dim, largest, sorted);
        EXPECT_EQ(values.device(), input.device());
        EXPECT_EQ(indices.device(), input.device());
        EXPECT_EQ(values.dtype(), input.dtype());
        EXPECT_EQ(indices.dtype(), pm::kInt64);
        if (dim < 0) dim += std::max<pm::Index>(input.dim(), 1);
        auto output_shape = input.sizes();
        if (input.dim() > 0) output_shape[static_cast<std::size_t>(dim)] = k;
        EXPECT_EQ(values.sizes(), output_shape);
        EXPECT_EQ(indices.sizes(), output_shape);
        const auto host = input.cpu().contiguous();
        const auto v = values.cpu().contiguous();
        const auto idx = indices.cpu().contiguous();
        if (input.dim() == 0)
        {
            EXPECT_EQ(v.item<Scalar>(), host.item<Scalar>());
            EXPECT_EQ(idx.item<pm::Index>(), 0);
            return;
        }
        const auto length = input.size(dim);
        pm::Index inner = 1, outer = 1;
        for (pm::Index i = dim + 1; i < input.dim(); ++i) inner *= input.size(i);
        for (pm::Index i = 0; i < dim; ++i) outer *= input.size(i);
        for (pm::Index lane = 0; lane < outer * inner; ++lane)
        {
            std::vector<pm::Index> order(static_cast<std::size_t>(length));
            std::iota(order.begin(), order.end(), pm::Index(0));
            const auto start = (lane / inner) * length * inner + lane % inner;
            std::sort(order.begin(), order.end(), [&](pm::Index a, pm::Index b)
            {
                const auto av = host.data_ptr<Scalar>()[start + a * inner];
                const auto bv = host.data_ptr<Scalar>()[start + b * inner];
                if constexpr (std::is_floating_point_v<Scalar>)
                {
                    const bool an = std::isnan(av), bn = std::isnan(bv);
                    if (an != bn) return largest ? an : bn;
                    if (an) return a < b;
                }
                if (av == bv) return a < b;
                return largest ? av > bv : av < bv;
            });
            for (pm::Index rank = 0; rank < k; ++rank)
            {
                const auto out = (lane / inner) * k * inner + rank * inner + lane % inner;
                if (!sorted)
                {
                    const auto id = idx.data_ptr<pm::Index>()[out];
                    auto first = order.begin() + rank;
                    const auto found = std::find(first, order.begin() + k, id);
                    ASSERT_NE(found, order.begin() + k);
                    std::iter_swap(first, found);
                }
                const auto expected_index = order[static_cast<std::size_t>(rank)];
                EXPECT_EQ(idx.data_ptr<pm::Index>()[out], expected_index);
                const auto expected = host.data_ptr<Scalar>()[start + expected_index * inner];
                if constexpr (std::is_floating_point_v<Scalar>)
                {
                    if (std::isnan(expected))
                    {
                        EXPECT_TRUE(std::isnan(v.data_ptr<Scalar>()[out]));
                        continue;
                    }
                }
                EXPECT_EQ(v.data_ptr<Scalar>()[out], expected);
            }
        }
    }

    class TopkBackend : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::DeviceType device() const { return std::get<0>(GetParam()); }
        pm::ScalarType dtype() const { return std::get<1>(GetParam()); }
        void SetUp() override
        {
            if (!pm::isAvailable(device(), dtype())) GTEST_SKIP() << "Backend/dtype unavailable";
        }

        template <typename Scalar>
        void runAxes()
        {
            std::vector<Scalar> data(30);
            for (int i = 0; i < 30; ++i) data[i] = static_cast<Scalar>((i * 7) % 23 - 11);
            const auto x = tensorFrom(data, {2, 3, 5}, device());
            for (pm::Index dim = 0; dim < 3; ++dim)
            {
                for (const auto k : {pm::Index(0), pm::Index(1), pm::Index(2), x.size(dim)})
                {
                    checkTopk<Scalar>(x, k, dim, true);
                    checkTopk<Scalar>(x, k, dim - 3, false, false);
                }
            }
            const auto [v, idx] = x.topk(2);
            EXPECT_EQ(v.size(-1), 2);
            EXPECT_EQ(idx.dtype(), pm::kLong);
            const auto t = x.permute({2, 0, 1});
            checkTopk<Scalar>(t, 2, -1, true);
            checkTopk<Scalar>(t, 3, 0, false);
            const auto unchanged = x.cpu().contiguous();
            for (int i = 0; i < 30; ++i) EXPECT_EQ(unchanged.template data_ptr<Scalar>()[i], data[i]);
        }

        template <typename Scalar>
        void runBoundaries()
        {
            for (const pm::Index length : {1, 2, 63, 64, 65, 127, 128, 129, 512, 1024, 1025})
            {
                std::vector<Scalar> data(static_cast<std::size_t>(67 * length));
                for (std::size_t i = 0; i < data.size(); ++i)
                    data[i] = static_cast<Scalar>(static_cast<int>((i * 37) % 257) - 128);
                const auto x = tensorFrom(data, {67, length}, device());
                checkTopk<Scalar>(x, std::min<pm::Index>(2, length), -1, true);
                checkTopk<Scalar>(x, std::min<pm::Index>(2, length), -1, false);
                if ((length == 512 || length == 1024 || length == 1025) &&
                    (device() == pm::kCPU || device() == pm::kCUDA))
                {
                    // Cover the local-neighbour tile and both sides of the merge boundary.
                    for (pm::Index k : {3, 10, 16, 17, 64, 512})
                        checkTopk<Scalar>(x, k, -1, false);
                    checkTopk<Scalar>(x, 10, -1, true, false);
                }
                if (length == 65)
                {
                    checkTopk<Scalar>(x, 3, -1, true);
                    checkTopk<Scalar>(x, 5, -1, false);
                    checkTopk<Scalar>(x, length, -1, true);
                }
            }
        }

        template <typename Scalar>
        void runSpecialValues()
        {
            std::vector<Scalar> data;
            if constexpr (std::is_floating_point_v<Scalar>)
            {
                data = {std::numeric_limits<Scalar>::quiet_NaN(), std::numeric_limits<Scalar>::infinity(),
                        Scalar(2), Scalar(2), -std::numeric_limits<Scalar>::infinity(),
                        Scalar(-0.0), Scalar(0), std::numeric_limits<Scalar>::quiet_NaN()};
            }
            else
            {
                constexpr pm::Index exact = (pm::Index(1) << 53) + 1;
                data = {std::numeric_limits<Scalar>::min(), std::numeric_limits<Scalar>::max(),
                        exact, exact + 1, -exact, -exact - 1, 0, 0};
            }
            const auto x = tensorFrom(data, {static_cast<pm::Index>(data.size())}, device());
            for (const auto k : {pm::Index(1), pm::Index(2), static_cast<pm::Index>(data.size())})
            {
                checkTopk<Scalar>(x, k, -1, true);
                checkTopk<Scalar>(x, k, -1, false);
            }
            std::vector<Scalar> all_equal(129, Scalar(3));
            checkTopk<Scalar>(tensorFrom(all_equal, {129}, device()), 2, -1, true);
        }
    };

    TEST_P(TopkBackend, AxesNoncontiguousAndGeneralK)
    {
        if (dtype() == pm::kFloat32) runAxes<float>();
        else if (dtype() == pm::kFloat64) runAxes<double>();
        else runAxes<pm::Index>();
    }

    TEST_P(TopkBackend, TopKCrossesWorkgroupAndTileBoundaries)
    {
        if (dtype() == pm::kFloat32) runBoundaries<float>();
        else if (dtype() == pm::kFloat64) runBoundaries<double>();
        else runBoundaries<pm::Index>();
    }

    TEST_P(TopkBackend, NanInfinityTiesAndExactInt64Values)
    {
        if (dtype() == pm::kFloat32) runSpecialValues<float>();
        else if (dtype() == pm::kFloat64) runSpecialValues<double>();
        else runSpecialValues<pm::Index>();
    }

    TEST_P(TopkBackend, OffsetSelections)
    {
        const auto source = tensorFrom<pm::Index>({120, 100, 10, 50, 20, 90, 90, 20}, {2, 4}, device()).to(dtype());
        const auto view = source.view({8}).narrow(0, 2, 4);
        ASSERT_TRUE(view.is_contiguous());
        const auto [values, indices] = view.topk(2);
        const auto host = values.to(pm::kInt64).cpu();
        const auto ids = indices.cpu();
        EXPECT_EQ(host.data_ptr<pm::Index>()[0], 90);
        EXPECT_EQ(host.data_ptr<pm::Index>()[1], 50);
        EXPECT_EQ(ids.data_ptr<pm::Index>()[0], 3);
        EXPECT_EQ(ids.data_ptr<pm::Index>()[1], 1);
        const auto nested = source.select(0, 1).narrow(0, 1, 3);
        for (const bool largest : {true, false})
        {
            if (dtype() == pm::kInt64) checkTopk<pm::Index>(nested, 3, 0, largest);
            if (dtype() == pm::kFloat32) checkTopk<float>(nested, 3, 0, largest);
            if (dtype() == pm::kFloat64) checkTopk<double>(nested, 3, 0, largest);
        }
    }

    TEST_P(TopkBackend, EmptyScalarAndInvalidArguments)
    {
        const auto options = pm::TensorOptions().dtype(dtype()).device(device());
        const auto x = pm::ones({2, 3}, options);
        EXPECT_THROW(x.topk(-1), std::invalid_argument);
        EXPECT_THROW(x.topk(4), std::invalid_argument);
        EXPECT_THROW(x.topk(1, 2), std::out_of_range);
        EXPECT_THROW(x.topk(1, -3), std::out_of_range);
        EXPECT_THROW(pm::topk(pm::Tensor(), 1), std::logic_error);
        auto [v, idx] = pm::empty({2, 0, 3}, options).topk(0, 1);
        EXPECT_EQ(v.numel(), 0);
        EXPECT_EQ(idx.numel(), 0);
        EXPECT_EQ(idx.dtype(), pm::kInt64);
        const auto [z, zi] = pm::empty({0, 5}, options).topk(2);
        EXPECT_EQ(z.sizes(), (std::vector<pm::Index>{0, 2}));
        const auto scalar = pm::full({}, 5, options);
        for (const auto k : {0, 1})
        {
            const auto [sv, si] = scalar.topk(k, 0);
            EXPECT_EQ(sv.dim(), 0);
            EXPECT_EQ(sv.item<pm::Index>(), 5);
            EXPECT_EQ(si.item<pm::Index>(), 0);
        }
        EXPECT_THROW(scalar.topk(2), std::invalid_argument);
    }

    TEST(TensorInt64, ValuesRemainExactThroughStorageViewsFillCopyAndTopk)
    {
        const auto options = pm::TensorOptions().dtype(pm::kInt64).device(pm::kCPU);
        constexpr pm::Index large = (pm::Index(1) << 60) + 3;
        auto x = pm::full({2, 3}, large, options);
        EXPECT_EQ(x.data_ptr<pm::Index>()[5], large);
        auto clone = x.transpose(0, 1).clone();
        EXPECT_EQ(clone.dtype(), pm::kLong);
        EXPECT_EQ(clone.contiguous().data_ptr<pm::Index>()[5], large);
        clone.fill_(large + 1);
        EXPECT_EQ(x.data_ptr<pm::Index>()[0], large);
        EXPECT_EQ(clone.cpu().data_ptr<pm::Index>()[0], large + 1);
        auto scalar = pm::full({}, large, options);
        EXPECT_EQ(scalar.item<pm::Index>(), large);
        x.copy_(scalar);
        const auto [values, indices] = x.topk(2);
        const auto [iv, ii] = indices.topk(1);
        EXPECT_EQ(iv.data_ptr<pm::Index>()[0], 1);
        EXPECT_EQ(ii.data_ptr<pm::Index>()[0], 1);
        EXPECT_THROW(pm::randn({2}, options), std::invalid_argument);
        EXPECT_THROW(x.data_ptr<float>(), std::invalid_argument);
        EXPECT_THROW(x.fill_(std::numeric_limits<double>::infinity()), std::out_of_range);
        EXPECT_THROW(x.fill_(9223372036854775808.0), std::out_of_range);
        EXPECT_EQ(x.data_ptr<pm::Index>()[0], large);
        EXPECT_THROW(pm::nn::Conv2d(pm::nn::Conv2dOptions(1, 1, 1).dtype(pm::kInt64)), std::invalid_argument);
#if defined(PLAMATRIX_USE_FLOAT) || defined(PLAMATRIX_USE_DOUBLE)
#ifdef PLAMATRIX_USE_DOUBLE
        constexpr auto floating = pm::kFloat64;
#else
        constexpr auto floating = pm::kFloat32;
#endif
        const auto source = pm::full({3}, 2.75, options.dtype(floating));
        const auto converted = source.to(pm::kInt64);
        EXPECT_EQ(converted.data_ptr<pm::Index>()[2], 2);
        const auto converted_scalar = pm::full({}, 2.75, options.dtype(floating)).to(pm::kInt64).to(floating);
        EXPECT_DOUBLE_EQ(converted_scalar.item<double>(), 2.0);
        const auto nan = pm::full({3}, std::numeric_limits<double>::quiet_NaN(), options.dtype(floating));
        EXPECT_THROW(x.copy_(nan), std::out_of_range);
        EXPECT_EQ(x.data_ptr<pm::Index>()[0], large);
#endif
        const auto automatic = pm::zeros({2}, pm::TensorOptions(pm::kInt64));
        EXPECT_EQ(automatic.device(), pm::defaultDevice(pm::kInt64));
    }

    INSTANTIATE_TEST_SUITE_P(Devices, TopkBackend, ::testing::Combine(
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan),
        ::testing::Values(pm::kFloat32, pm::kFloat64, pm::kInt64)));
}
