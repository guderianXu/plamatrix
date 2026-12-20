#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <tuple>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    class ParallelOps : public ::testing::TestWithParam<std::tuple<pm::DeviceType, pm::ScalarType>>
    {
    protected:
        pm::DeviceType backend() const { return std::get<0>(GetParam()); }
        pm::ScalarType dtype() const { return std::get<1>(GetParam()); }
        bool floating() const { return dtype() == pm::kFloat32 || dtype() == pm::kFloat64; }
        pm::TensorOptions options() const { return pm::TensorOptions().device(pm::kCPU).dtype(dtype()); }
        void SetUp() override
        {
            if (!pm::isAvailable(backend(), dtype())) GTEST_SKIP() << "Backend/dtype unavailable";
        }
        pm::Tensor upload(const std::vector<pm::Index>& shape, const std::vector<double>& values)
        {
            auto host = pm::empty(shape, options());
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                switch (dtype())
                {
                case pm::kFloat32: host.data_ptr<float>()[i] = static_cast<float>(values[i]); break;
                case pm::kFloat64: host.data_ptr<double>()[i] = values[i]; break;
                case pm::kInt64: host.data_ptr<pm::Index>()[i] = static_cast<pm::Index>(values[i]); break;
                case pm::kInt32: host.data_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(values[i]); break;
                case pm::kUInt8: host.data_ptr<std::uint8_t>()[i] = static_cast<std::uint8_t>(values[i]); break;
                case pm::kUInt16: host.data_ptr<std::uint16_t>()[i] = static_cast<std::uint16_t>(values[i]); break;
                case pm::kBool: host.data_ptr<bool>()[i] = values[i] != 0; break;
                }
            }
            return host.to(backend());
        }
        std::vector<double> download(const pm::Tensor& x)
        {
            const auto host = x.cpu().contiguous();
            std::vector<double> values(static_cast<std::size_t>(host.numel()));
            for (pm::Index i = 0; i < host.numel(); ++i)
            {
                switch (host.dtype())
                {
                case pm::kFloat32: values[i] = host.data_ptr<float>()[i]; break;
                case pm::kFloat64: values[i] = host.data_ptr<double>()[i]; break;
                case pm::kInt64: values[i] = static_cast<double>(host.data_ptr<pm::Index>()[i]); break;
                case pm::kInt32: values[i] = host.data_ptr<std::int32_t>()[i]; break;
                case pm::kUInt8: values[i] = host.data_ptr<std::uint8_t>()[i]; break;
                case pm::kUInt16: values[i] = host.data_ptr<std::uint16_t>()[i]; break;
                case pm::kBool: values[i] = host.data_ptr<bool>()[i]; break;
                }
            }
            return values;
        }
    };

    TEST_P(ParallelOps, ReductionAcrossBlocksPreservesFirstTieAndNan)
    {
        constexpr pm::Index LENGTH = 16387;
        std::vector<double> data(3 * LENGTH, 1);
        data[255] = data[8192] = floating() ? std::numeric_limits<double>::quiet_NaN() : 7;
        data[LENGTH + 256] = data[LENGTH + 8193] = 7;
        data[2 * LENGTH + 257] = data[2 * LENGTH + 8194] = 0;
        if (dtype() == pm::kBool)
            for (auto& value : data) value = value != 0;
        const auto x = upload({3, LENGTH}, data);
        const auto [max_values, max_indices] = x.max(1);
        const auto [min_values, min_indices] = x.min(1);
        const auto maxima = download(max_values), minima = download(min_values), sums = download(x.sum(1));
        const auto max_i = max_indices.cpu(), min_i = min_indices.cpu();
        for (pm::Index row = 0; row < 3; ++row)
        {
            double hi = data[row * LENGTH], lo = hi, sum = 0;
            pm::Index hi_i = 0, lo_i = 0;
            for (pm::Index j = 0; j < LENGTH; ++j)
            {
                const auto value = data[row * LENGTH + j];
                sum += value;
                if ((!std::isnan(hi) && std::isnan(value)) || value > hi) { hi = value; hi_i = j; }
                if ((!std::isnan(lo) && std::isnan(value)) || value < lo) { lo = value; lo_i = j; }
            }
            EXPECT_EQ(max_i.data_ptr<pm::Index>()[row], hi_i);
            EXPECT_EQ(min_i.data_ptr<pm::Index>()[row], lo_i);
            if (std::isnan(hi)) EXPECT_TRUE(std::isnan(maxima[row])); else EXPECT_EQ(maxima[row], hi);
            if (std::isnan(lo)) EXPECT_TRUE(std::isnan(minima[row])); else EXPECT_EQ(minima[row], lo);
            if (std::isnan(sum)) EXPECT_TRUE(std::isnan(sums[row])); else EXPECT_EQ(sums[row], sum);
        }
        const auto flat = x.view({-1});
        if (floating())
        {
            EXPECT_TRUE(std::isnan(flat.max().item<double>()));
            EXPECT_TRUE(std::isnan(flat.min().item<double>()));
            EXPECT_TRUE(std::isnan(flat.sum().item<double>()));
        }
        else EXPECT_EQ(flat.sum().item<pm::Index>(), sums[0] + sums[1] + sums[2]);
        EXPECT_EQ(pm::empty({3, 0}, options().device(backend())).sum(1).sum().item<pm::Index>(), 0);
    }

    TEST_P(ParallelOps, ReductionUsesInputOffsetAndMaterializesTransposedAxes)
    {
        std::vector<double> data(7 * 8201);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = dtype() == pm::kBool ? i % 2 : i % 13;
        const auto x = upload({7, 8201}, data).narrow(0, 1, 5);
        const auto rows = download(x.sum(1));
        const auto columns = download(x.transpose(0, 1).sum(0));
        EXPECT_EQ(rows, columns);
        for (std::size_t row = 0; row < rows.size(); ++row)
        {
            double expected = 0;
            for (std::size_t j = 0; j < 8201; ++j) expected += data[(row + 1) * 8201 + j];
            EXPECT_EQ(rows[row], expected);
        }
    }

    TEST_P(ParallelOps, ExplicitIntegralSumKeepsModularArithmetic)
    {
        if (floating()) GTEST_SKIP();
        constexpr pm::Index COUNT = 8193;
        auto host = pm::empty({COUNT}, options());
        for (pm::Index i = 0; i < COUNT; ++i)
        {
            if (dtype() == pm::kInt64) host.data_ptr<pm::Index>()[i] = std::numeric_limits<pm::Index>::max();
            else if (dtype() == pm::kInt32) host.data_ptr<std::int32_t>()[i] = INT32_MAX;
            else if (dtype() == pm::kUInt8) host.data_ptr<std::uint8_t>()[i] = 255;
            else if (dtype() == pm::kUInt16) host.data_ptr<std::uint16_t>()[i] = 65535;
            else host.data_ptr<bool>()[i] = true;
        }
        const auto x = host.to(backend());
        const auto sum = x.sum(dtype());
        if (dtype() == pm::kInt64)
            EXPECT_EQ(sum.item<pm::Index>(), static_cast<pm::Index>(std::uint64_t(INT64_MAX) * COUNT));
        else if (dtype() == pm::kInt32)
            EXPECT_EQ(sum.item<std::int32_t>(), static_cast<std::int32_t>(std::uint32_t(INT32_MAX) * COUNT));
        else if (dtype() == pm::kUInt8) EXPECT_EQ(sum.item<unsigned>(), (255u * COUNT) % 256);
        else if (dtype() == pm::kUInt16) EXPECT_EQ(sum.item<unsigned>(), (65535u * COUNT) % 65536);
        else EXPECT_TRUE(sum.item<bool>());
    }

    TEST_P(ParallelOps, DenseElementwiseHandlesOffsetScalarAndStridedFallback)
    {
        std::vector<double> data(4 * 8193);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = dtype() == pm::kBool ? i % 2 : i % 7;
        const auto x = upload({4, 8193}, data).narrow(0, 1, 2);
        const auto dense = download(x.add(x).mul(x));
        const auto strided = download(x.transpose(0, 1).add(x.transpose(0, 1)).mul(x.transpose(0, 1)).transpose(0, 1));
        EXPECT_EQ(dense, strided);
        for (std::size_t i = 0; i < dense.size(); ++i)
        {
            const auto value = data[8193 + i];
            EXPECT_EQ(dense[i], dtype() == pm::kBool ? value : 2 * value * value);
        }
        const auto scalar = pm::full({}, 2, options().device(backend()));
        const auto left = download(scalar.add(x)), right = download(x.add(scalar));
        EXPECT_EQ(left, right);
        for (std::size_t i = 0; i < left.size(); ++i)
            EXPECT_EQ(left[i], dtype() == pm::kBool ? 1 : data[8193 + i] + 2);
        const auto selected = download(pm::where(x.gt(0), x, scalar));
        for (std::size_t i = 0; i < selected.size(); ++i)
            EXPECT_EQ(selected[i], data[8193 + i] != 0 ? data[8193 + i] : dtype() == pm::kBool ? 1 : 2);
        EXPECT_EQ(x.isfinite().sum().item<pm::Index>(), x.numel());
    }

    TEST_P(ParallelOps, BatchedMatmulSupportsAffinePartialBroadcastAndPackedViews)
    {
        if (!floating()) GTEST_SKIP();
        for (const bool partial : {false, true})
        {
            const auto a_shape = partial ? std::vector<pm::Index>{2, 1, 7, 3, 4} : std::vector<pm::Index>{513, 3, 4};
            const auto b_shape = partial ? std::vector<pm::Index>{1, 5, 7, 4, 2} : std::vector<pm::Index>{4, 2};
            const auto a_count = partial ? 2 * 7 * 12 : 513 * 12, b_count = partial ? 5 * 7 * 8 : 8;
            std::vector<double> a_data(a_count), b_data(b_count);
            for (int i = 0; i < a_count; ++i) a_data[i] = (i % 17 - 8) * 0.125;
            for (int i = 0; i < b_count; ++i) b_data[i] = (i % 11 - 5) * 0.25;
            const auto a = upload(a_shape, a_data), b = upload(b_shape, b_data);
            const auto result = download(a.matmul(b));
            const auto batches = partial ? 2 * 5 * 7 : 513;
            for (int batch = 0; batch < batches; ++batch)
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 2; ++col)
                    {
                        const auto ai = partial ? ((batch / 35) * 7 + batch % 7) * 12 : batch * 12;
                        const auto bi = partial ? (batch % 35) * 8 : 0;
                        double expected = 0;
                        for (int k = 0; k < 4; ++k) expected += a_data[ai + row * 4 + k] * b_data[bi + k * 2 + col];
                        EXPECT_EQ(result[batch * 6 + row * 2 + col], expected);
                    }
            const auto reverse = download(b.transpose(-1, -2).matmul(a.transpose(-1, -2)).transpose(-1, -2));
            EXPECT_EQ(reverse, result);
        }
    }

    TEST_P(ParallelOps, ScatterPreservesSourceOrderWithStridesAndPartialOuterDimensions)
    {
        std::vector<double> source(3 * 7 * 10);
        for (std::size_t i = 0; i < source.size(); ++i) source[i] = dtype() == pm::kBool ? i % 2 : i % 5;
        const auto src = upload({3, 7, 10}, source).transpose(1, 2);
        auto dest = pm::full({4, 3, 7}, 1, options().device(backend())).transpose(0, 1);
        std::vector<pm::Index> ids(2 * 9 * 5);
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 3 + 1) % 4;
        const auto index = pm::from_blob(ids.data(), {2, 9, 5},
            pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(backend());
        dest.scatter_add_(1, index, src);
        std::vector<double> expected(3 * 4 * 7, 1);
        for (int a = 0; a < 2; ++a)
            for (int j = 0; j < 9; ++j)
                for (int b = 0; b < 5; ++b)
                {
                    auto& value = expected[(a * 4 + ids[(a * 9 + j) * 5 + b]) * 7 + b];
                    value = dtype() == pm::kBool ? 1 : value + source[(a * 7 + b) * 10 + j];
                }
        EXPECT_EQ(download(dest), expected);
        if (floating())
        {
            const auto values = upload({1, 3}, {1e20, 1, -1e20});
            auto zeros = pm::zeros({1, 1}, options().device(backend()));
            zeros.scatter_add_(1, pm::zeros({1, 3}, index.options()), values);
            EXPECT_EQ(zeros.item<double>(), 0); // A parallel atomic scatter could change this result.
        }
    }

    TEST_P(ParallelOps, ScatterSubgroupsPreserveOrderAcrossTilesAndLargeBinFallback)
    {
        constexpr pm::Index LENGTH = 1031;
        for (const pm::Index bins : {pm::Index(1), pm::Index(36), pm::Index(128), pm::Index(257)})
        {
            SCOPED_TRACE(::testing::Message() << "bins=" << bins);
            std::vector<double> source(3 * LENGTH), expected(3 * bins, 1);
            std::vector<pm::Index> ids(3 * LENGTH);
            for (pm::Index row = 0; row < 3; ++row)
                for (pm::Index j = 0; j < LENGTH; ++j)
                {
                    const auto bin = row == 0 ? 0 : row == 1 ? j % bins : (j * 13 + j / 7) % bins;
                    ids[row * LENGTH + j] = bin;
                    const double value = floating() ? (j % 3 == 0 ? 1e20 : j % 3 == 1 ? 1 : -1e20) :
                        dtype() == pm::kBool ? j % 2 : j % 5;
                    source[row * LENGTH + j] = value;
                    auto& sum = expected[row * bins + bin];
                    if (dtype() == pm::kBool) sum = 1;
                    else if (dtype() == pm::kUInt8) sum = std::fmod(sum + value, 256);
                    else if (dtype() == pm::kUInt16) sum = std::fmod(sum + value, 65536);
                    else if (dtype() == pm::kFloat32)
                        sum = static_cast<float>(static_cast<float>(sum) + static_cast<float>(value));
                    else sum += value;
                }
            const auto src = upload({3, LENGTH}, source);
            const auto index = pm::from_blob(ids.data(), {3, LENGTH},
                pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(backend());
            auto result = pm::ones({3, bins}, options().device(backend()));
            result.scatter_add_(1, index, src);
            EXPECT_EQ(download(result), expected);
        }
    }

    TEST_P(ParallelOps, ScatterAliasedSourceAndOffsetDestinationReadOriginalValues)
    {
        std::vector<double> values(5 * 7);
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = dtype() == pm::kBool ? i % 2 : i % 5;
        auto backing = upload({5, 7}, values);
        auto target = backing.narrow(0, 1, 3).transpose(0, 1);
        const auto original = download(target);
        std::vector<pm::Index> ids(target.numel());
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 3 + i / 7) % 7;
        const auto index = pm::from_blob(ids.data(), target.sizes(),
            pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(backend());
        auto expected = original;
        for (pm::Index row = 0; row < 7; ++row)
            for (pm::Index col = 0; col < 3; ++col)
            {
                const auto i = row * 3 + col;
                auto& value = expected[ids[i] * 3 + col];
                value = dtype() == pm::kBool ? value != 0 || original[i] != 0 : value + original[i];
            }
        target.scatter_add_(0, index, target);
        EXPECT_EQ(download(target), expected);
        const auto after = download(backing);
        for (pm::Index i = 0; i < 7; ++i)
        {
            EXPECT_EQ(after[i], values[i]);
            EXPECT_EQ(after[28 + i], values[28 + i]);
        }
        if (dtype() == pm::kInt64)
        {
            auto aliased_index = upload({2, 3}, {0, 1, 2, 2, 0, 1});
            const auto source = upload({2, 3}, {1, 2, 3, 4, 5, 6});
            aliased_index.scatter_add_(1, aliased_index, source);
            EXPECT_EQ(download(aliased_index), (std::vector<double>{1, 3, 5, 7, 6, 5}));
        }
    }

    TEST_P(ParallelOps, CudaScatterRejectsLateGridStrideIndexWithoutCommittingAnyGroup)
    {
        if (backend() != pm::kCUDA) GTEST_SKIP();
        constexpr pm::Index ROWS = 4 * 4096 + 5;
        auto backing = pm::zeros({3, ROWS + 2}, options().device(backend()));
        auto target = backing.narrow(1, 1, ROWS).transpose(0, 1);
        const auto src = pm::ones({ROWS, 5}, options().device(backend()));
        std::vector<pm::Index> ids(ROWS * 10, 1);
        const auto index_options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
        for (const auto invalid : {pm::Index(-1), std::numeric_limits<pm::Index>::max()})
        {
            ids[ids.size() - 2] = invalid;
            const auto index = pm::from_blob(ids.data(), {ROWS, 10}, index_options).to(backend()).slice(1, 0, 10, 2);
            EXPECT_THROW(target.scatter_add_(1, index, src), std::out_of_range);
            const auto unchanged = download(backing);
            EXPECT_EQ(unchanged, std::vector<double>(unchanged.size(), 0));
        }
        ids[ids.size() - 2] = 1;
        const auto valid = pm::from_blob(ids.data(), {ROWS, 10}, index_options).to(backend()).slice(1, 0, 10, 2);
        target.scatter_add_(1, valid, src);
        const auto result = download(target);
        for (pm::Index row = 0; row < ROWS; ++row)
        {
            EXPECT_EQ(result[row * 3], 0);
            EXPECT_EQ(result[row * 3 + 1], dtype() == pm::kBool ? 1 : 5);
            EXPECT_EQ(result[row * 3 + 2], 0);
        }
    }

    TEST_P(ParallelOps, DenseGatherAndIndexSelectUseAllAxesAndRetainViewOffsets)
    {
        std::vector<double> data(4 * 5 * 7);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = dtype() == pm::kBool ? i % 2 : i % 197;
        const auto x = upload({4, 5, 7}, data).narrow(0, 1, 2);
        const auto index_options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
        for (pm::Index axis = 0; axis < 3; ++axis)
        {
            auto shape = x.sizes();
            shape[axis] = 9;
            std::vector<pm::Index> ids(shape[0] * shape[1] * shape[2]);
            std::vector<double> expected(ids.size());
            for (pm::Index i = 0; i < static_cast<pm::Index>(ids.size()); ++i)
            {
                ids[i] = (i * 7 + i / 3) % x.size(axis);
                pm::Index coordinates[3]{i / (shape[1] * shape[2]), (i / shape[2]) % shape[1], i % shape[2]};
                coordinates[axis] = ids[i];
                expected[i] = data[((coordinates[0] + 1) * 5 + coordinates[1]) * 7 + coordinates[2]];
            }
            // Leading narrow is contiguous and retains a nonzero index storage offset.
            const auto host = pm::from_blob(ids.data(), shape, index_options);
            auto backing = pm::zeros({3 * static_cast<pm::Index>(ids.size())}, index_options.device(backend()));
            auto index = backing.narrow(0, ids.size(), ids.size()).view(shape);
            index.copy_(host);
            EXPECT_EQ(download(x.gather(axis, index)), expected);

            std::vector<pm::Index> select_ids{99, 0, 99, x.size(axis) - 1, 99, 0, 99};
            const auto select_index = pm::from_blob(select_ids.data(), {7}, index_options).to(backend()).slice(0, 1, 6, 2);
            shape[axis] = 3;
            expected.resize(shape[0] * shape[1] * shape[2]);
            for (pm::Index i = 0; i < static_cast<pm::Index>(expected.size()); ++i)
            {
                pm::Index c[3]{i / (shape[1] * shape[2]), (i / shape[2]) % shape[1], i % shape[2]};
                c[axis] = select_ids[1 + 2 * c[axis]];
                expected[i] = data[((c[0] + 1) * 5 + c[1]) * 7 + c[2]];
            }
            EXPECT_EQ(download(x.index_select(axis, select_index)), expected);
            // Scalar selection and non-contiguous/clipped gather retain the generic semantics.
            const auto scalar = pm::full({}, pm::Index(0), index_options.device(backend()));
            EXPECT_EQ(download(x.index_select(axis, scalar)), download(x.narrow(axis, 0, 1)));
            const auto clipped = index.narrow((axis + 1) % 3, 0, 1);
            const auto clipped_ids = clipped.cpu().contiguous();
            const auto clipped_shape = clipped.sizes();
            expected.resize(clipped.numel());
            for (pm::Index i = 0; i < clipped.numel(); ++i)
            {
                pm::Index c[3]{i / (clipped_shape[1] * clipped_shape[2]),
                    (i / clipped_shape[2]) % clipped_shape[1], i % clipped_shape[2]};
                c[axis] = clipped_ids.data_ptr<pm::Index>()[i];
                expected[i] = data[((c[0] + 1) * 5 + c[1]) * 7 + c[2]];
            }
            EXPECT_EQ(download(x.gather(axis, clipped)), expected);
        }
    }

    TEST_P(ParallelOps, DenseGatherSplitsLongRowsAcrossTilesWithoutChangingValues)
    {
        constexpr pm::Index WIDTH = 32771;
        std::vector<double> values(2 * 257);
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = dtype() == pm::kBool ? i % 2 : i % 127;
        const auto x = upload({2, 257}, values);
        std::vector<pm::Index> ids(2 * WIDTH);
        std::vector<double> expected(ids.size());
        for (pm::Index i = 0; i < 2 * WIDTH; ++i)
        {
            ids[i] = (i * 13 + i / 17) % 257;
            expected[i] = values[(i / WIDTH) * 257 + ids[i]];
        }
        const auto index = pm::from_blob(ids.data(), {2, WIDTH},
            pm::TensorOptions().dtype(pm::kInt64).device(pm::kCPU)).to(backend());
        EXPECT_EQ(download(x.gather(1, index)), expected);
        const auto selected = x.select(0, 1).index_select(0, index.select(0, 0));
        expected.resize(WIDTH);
        for (pm::Index i = 0; i < WIDTH; ++i) expected[i] = values[257 + ids[i]];
        EXPECT_EQ(download(selected), expected);
    }

    TEST_P(ParallelOps, IndexValidationRejectsLateInvalidWideAndStridedEntriesBeforeWrite)
    {
        constexpr pm::Index LENGTH = 8193;
        auto target = pm::ones({1, 3}, options().device(backend()));
        const auto src = pm::ones({1, LENGTH}, options().device(backend()));
        const auto before = download(target);
        for (const auto invalid : {std::numeric_limits<pm::Index>::min(), pm::Index(-1), pm::Index(3),
                                   std::numeric_limits<pm::Index>::max()})
        {
            std::vector<pm::Index> ids(2 * LENGTH, 1);
            ids[2 * (LENGTH - 1)] = invalid;
            const auto base = pm::from_blob(ids.data(), {1, 2 * LENGTH},
                pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64)).to(backend());
            const auto index = base.slice(1, 0, std::nullopt, 2);
            EXPECT_THROW(target.gather(1, index), std::out_of_range);
            const auto dense_index = index.contiguous();
            EXPECT_THROW(target.gather(1, dense_index), std::out_of_range);
            EXPECT_THROW(target.index_select(1, dense_index.view({-1})), std::out_of_range);
            EXPECT_THROW(target.scatter_add_(1, index, src), std::out_of_range);
            EXPECT_EQ(download(target), before);
        }
        const auto index = pm::full({1, LENGTH}, pm::Index(2),
            pm::TensorOptions().device(backend()).dtype(pm::kInt64));
        EXPECT_EQ(target.gather(1, index).numel(), LENGTH); // Failed checks cannot poison the next call.
    }

    INSTANTIATE_TEST_SUITE_P(Backends, ParallelOps, ::testing::Combine(
        ::testing::Values(pm::kCPU, pm::kCUDA, pm::kOpenCL, pm::kVulkan),
        ::testing::Values(pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kInt32, pm::kUInt8, pm::kUInt16, pm::kBool)));
}
