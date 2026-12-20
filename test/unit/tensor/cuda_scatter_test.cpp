#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include <plamatrix/tensor.h>
#ifdef PLAMATRIX_WITH_CUDA
#include <plamatrix/internal/tensor/storage.h>
#endif

namespace
{
    namespace pm = plamatrix;

    class TensorCudaScatter : public ::testing::TestWithParam<pm::ScalarType>
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(pm::kCUDA, GetParam())) GTEST_SKIP() << "CUDA/dtype unavailable";
        }

        pm::TensorOptions options() const
        {
            return pm::TensorOptions().dtype(GetParam()).device(pm::kCUDA);
        }

        pm::Tensor indices(const std::vector<pm::Index>& values, std::vector<pm::Index> shape) const
        {
            return pm::from_blob(const_cast<pm::Index*>(values.data()), std::move(shape),
                pm::TensorOptions().dtype(pm::kInt64).device(pm::kCPU)).to(pm::kCUDA);
        }

        std::vector<pm::Index> download(const pm::Tensor& tensor) const
        {
            const auto host = tensor.cpu().to(pm::kInt64).contiguous();
            const auto* data = host.data_ptr<pm::Index>();
            return {data, data + host.numel()};
        }
    };

    TEST_P(TensorCudaScatter, DenseRowsRespectOffsetsAndSourceRowPitch)
    {
        constexpr pm::Index ROWS = 7, BINS = 36;
        for (const pm::Index length : {pm::Index(35), pm::Index(65), pm::Index(257), pm::Index(1023)})
        {
            SCOPED_TRACE(::testing::Message() << "length=" << length);
            const auto source_columns = 2 * length + 1;
            std::vector<pm::Index> source_values((ROWS + 2) * source_columns, 99), ids((ROWS + 2) * length);
            for (pm::Index row = 0; row < ROWS + 2; ++row)
                for (pm::Index j = 0; j < length; ++j)
                {
                    source_values[row * source_columns + j] = (row + j) % 4;
                    ids[row * length + j] = (j * 7 + row) % BINS;
                }
            const auto source = indices(source_values, {ROWS + 2, source_columns}).to(GetParam()).narrow(0, 1, ROWS);
            const auto index = indices(ids, {ROWS + 2, length}).narrow(0, 1, ROWS);
            auto backing = pm::full({ROWS + 2, BINS}, 7, options());
            auto target = backing.narrow(0, 1, ROWS);
            target.fill_(1);
            const auto original_source = download(source), original_index = download(index);
            std::vector<pm::Index> expected(ROWS * BINS, 1);
            for (pm::Index row = 0; row < ROWS; ++row)
                for (pm::Index j = 0; j < length; ++j)
                {
                    auto& value = expected[row * BINS + ids[(row + 1) * length + j]];
                    value = GetParam() == pm::kBool ? 1 : value + source_values[(row + 1) * source_columns + j];
                }
            EXPECT_EQ(&target.scatter_add_(1, index, source), &target);
            EXPECT_EQ(download(target), expected);
            EXPECT_EQ(download(source), original_source);
            EXPECT_EQ(download(index), original_index);
            const auto all = download(backing);
            for (pm::Index j = 0; j < BINS; ++j)
            {
                EXPECT_EQ(all[j], GetParam() == pm::kBool ? 1 : 7);
                EXPECT_EQ(all[(ROWS + 1) * BINS + j], GetParam() == pm::kBool ? 1 : 7);
            }
        }
    }

    TEST_P(TensorCudaScatter, SortedBinsPreserveSourceOrderPaddingAndLargestKey)
    {
        constexpr pm::Index ROWS = 33;
        const bool floating = GetParam() == pm::kFloat32 || GetParam() == pm::kFloat64;
        for (const pm::Index length : {pm::Index(63), pm::Index(64), pm::Index(65), pm::Index(255),
                                      pm::Index(256), pm::Index(257), pm::Index(511), pm::Index(512), pm::Index(513),
                                      pm::Index(1023), pm::Index(1024)})
            for (const pm::Index bins : {pm::Index(16), pm::Index(36), pm::Index(64), pm::Index(65), pm::Index(128), pm::Index(256)})
            {
                SCOPED_TRACE(::testing::Message() << "length=" << length << ", bins=" << bins);
                const auto source_row = length + 7;
                std::vector<pm::Index> source_values(ROWS * source_row, 99), ids(ROWS * length);
                const pm::Index initial = GetParam() == pm::kBool ? 0 : 1;
                std::vector<pm::Index> integer_expected(ROWS * bins, initial);
                std::vector<double> float_expected(ROWS * bins, 1);
                for (pm::Index row = 0; row < ROWS; ++row)
                    for (pm::Index j = 0; j < length; ++j)
                    {
                        const auto bin = row == 0 ? 0 : row == 1 ? j % bins : row == 2 ?
                            (j * 17 + j / 7) % bins : bins - 1;
                        const auto position = row * length + j;
                        const auto large = pm::Index(1) << (floating ? 60 : 50);
                        const auto value = floating || GetParam() == pm::kInt64 ?
                            (j % 3 == 0 ? large : j % 3 == 1 ? 1 : -large) :
                            GetParam() == pm::kUInt16 ? (j % 7) * 8191 : j % 7;
                        source_values[row * source_row + j] = value;
                        ids[position] = bin;
                        auto& integer_sum = integer_expected[row * bins + bin];
                        auto& float_sum = float_expected[row * bins + bin];
                        if (GetParam() == pm::kFloat32)
                            float_sum = static_cast<float>(static_cast<float>(float_sum) + static_cast<float>(value));
                        else if (GetParam() == pm::kFloat64) float_sum += static_cast<double>(value);
                        else if (GetParam() == pm::kBool) integer_sum = integer_sum != 0 || value != 0;
                        else if (GetParam() == pm::kUInt8) integer_sum = (integer_sum + value) % 256;
                        else if (GetParam() == pm::kUInt16) integer_sum = (integer_sum + value) % 65536;
                        else integer_sum += value;
                    }
                auto target = pm::full({ROWS, bins}, initial, options());
                const auto source = indices(source_values, {ROWS, source_row}).to(GetParam());
                target.scatter_add_(1, indices(ids, {ROWS, length}), source);
                if (floating)
                {
                    const auto host = target.cpu().contiguous();
                    for (pm::Index i = 0; i < target.numel(); ++i)
                        EXPECT_EQ(GetParam() == pm::kFloat32 ? host.data_ptr<float>()[i] :
                            host.data_ptr<double>()[i], float_expected[i]);
                }
                else EXPECT_EQ(download(target), integer_expected);
            }
    }

    TEST_P(TensorCudaScatter, SortedBinsRetainNanAndInfinityValues)
    {
        if (GetParam() != pm::kFloat32 && GetParam() != pm::kFloat64) GTEST_SKIP();
        for (const pm::Index length : {pm::Index(65), pm::Index(257), pm::Index(1024)})
        {
            SCOPED_TRACE(::testing::Message() << "length=" << length);
            const auto load = [&](auto zero)
            {
                using T = decltype(zero);
                // Padding values must never participate, including a partial final bitmap word.
                std::vector<T> data(length + 7, std::numeric_limits<T>::quiet_NaN());
                for (pm::Index i = 0; i < length; ++i) data[i] = T(1);
                data[0] = data[1] = std::numeric_limits<T>::infinity();
                data[36] = data[2] = -std::numeric_limits<T>::infinity();
                data[3] = std::numeric_limits<T>::quiet_NaN();
                return pm::from_blob(data.data(), {1, length + 7}, options().device(pm::kCPU)).to(pm::kCUDA);
            };
            const auto source = GetParam() == pm::kFloat32 ? load(0.0f) : load(0.0);
            std::vector<pm::Index> ids(length);
            for (pm::Index i = 0; i < length; ++i) ids[i] = i % 36;
            auto target = pm::ones({1, 36}, options());
            target.scatter_add_(1, indices(ids, {1, length}), source);
            const auto host = target.cpu();
            const auto value = [&](pm::Index i) -> double
            {
                return GetParam() == pm::kFloat32 ? host.data_ptr<float>()[i] : host.data_ptr<double>()[i];
            };
            EXPECT_TRUE(std::isnan(value(0)));
            EXPECT_EQ(value(1), std::numeric_limits<double>::infinity());
            EXPECT_EQ(value(2), -std::numeric_limits<double>::infinity());
            EXPECT_TRUE(std::isnan(value(3)));
            for (pm::Index bin = 4; bin < 36; ++bin)
                EXPECT_EQ(value(bin), 2 + (length - 1 - bin) / 36);
        }
    }

    TEST_P(TensorCudaScatter, DenseIndexGridStrideTailPreventsEveryDestinationWrite)
    {
        constexpr pm::Index ROWS = 4 * 4096 + 5, LENGTH = 67;
        std::vector<pm::Index> ids(ROWS * LENGTH, 1);
        const auto source = pm::ones({ROWS, LENGTH}, options());
        for (const bool strided : {false, true})
        {
            auto backing = pm::zeros(strided ? std::vector<pm::Index>{3, ROWS + 2} :
                std::vector<pm::Index>{ROWS + 2, 3}, options());
            auto target = strided ? backing.narrow(1, 1, ROWS).transpose(0, 1) : backing.narrow(0, 1, ROWS);
            for (const auto invalid : {pm::Index(-1), pm::Index(3), (pm::Index(1) << 40) + 1,
                                       std::numeric_limits<pm::Index>::max()})
            {
                ids.back() = invalid;
                const auto index = indices(ids, {ROWS, LENGTH});
                EXPECT_THROW(target.scatter_add_(1, index, source), std::out_of_range);
                const auto unchanged = download(backing);
                EXPECT_EQ(unchanged, std::vector<pm::Index>(unchanged.size(), 0));
            }
            ids.back() = 1;
            target.scatter_add_(1, indices(ids, {ROWS, LENGTH}), source);
            const auto result = download(target);
            for (pm::Index row = 0; row < ROWS; ++row)
            {
                EXPECT_EQ(result[row * 3], 0);
                EXPECT_EQ(result[row * 3 + 1], GetParam() == pm::kBool ? 1 : LENGTH);
                EXPECT_EQ(result[row * 3 + 2], 0);
            }
        }
    }

    TEST_P(TensorCudaScatter, DenseHistogramGridStrideTailIsCheckedBeforeAnyWrite)
    {
        constexpr pm::Index ROWS = 65535 + 3, LENGTH = 256, BINS = 16;
        const pm::Index initial = GetParam() == pm::kBool ? 0 : 7;
        std::vector<pm::Index> ids(ROWS * LENGTH, 1);
        auto index = indices(ids, {ROWS, LENGTH});
        auto last_index = index.narrow(0, ROWS - 1, 1).narrow(1, LENGTH - 1, 1);
        const auto source = pm::ones({ROWS, LENGTH}, options());
        auto backing = pm::full({ROWS + 2, BINS}, initial, options());
        auto target = backing.narrow(0, 1, ROWS);
        std::vector<pm::Index> expected((ROWS + 2) * BINS, initial);
        for (const auto invalid : {pm::Index(-1), BINS, (pm::Index(1) << 40) + 1})
        {
            SCOPED_TRACE(::testing::Message() << "invalid=" << invalid);
            last_index.fill_(invalid);
            EXPECT_THROW(target.scatter_add_(1, index, source), std::out_of_range);
            EXPECT_EQ(download(backing), expected);
        }
        last_index.fill_(1);
        target.scatter_add_(1, index, source);
        for (pm::Index row = 0; row < ROWS; ++row)
            expected[(row + 1) * BINS + 1] = GetParam() == pm::kBool ? 1 :
                GetParam() == pm::kUInt8 ? (initial + LENGTH) % 256 : initial + LENGTH;
        EXPECT_EQ(download(backing), expected);
    }

    TEST_P(TensorCudaScatter, InvalidStatusDoesNotLeakAcrossScatterGatherAndCast)
    {
        constexpr pm::Index ROWS = 3, LENGTH = 256, BINS = 16;
        std::vector<pm::Index> ids(ROWS * LENGTH);
        for (pm::Index i = 0; i < ROWS * LENGTH; ++i) ids[i] = i % BINS;
        const auto valid_index = indices(ids, {ROWS, LENGTH});
        auto invalid_index = valid_index.clone();
        invalid_index.select(0, ROWS - 1).select(0, LENGTH - 1).fill_(BINS);
        const auto source = pm::ones({ROWS, LENGTH}, options());
        auto target = pm::full({ROWS, BINS}, 5, options());
        const auto unchanged = download(target);
        const auto verify_valid_scatter = [&]
        {
            target.zero_();
            target.scatter_add_(1, valid_index, source);
            EXPECT_EQ(download(target), std::vector<pm::Index>(ROWS * BINS,
                GetParam() == pm::kBool ? 1 : LENGTH / BINS));
        };
        EXPECT_THROW(target.scatter_add_(1, invalid_index, source), std::out_of_range);
        EXPECT_EQ(download(target), unchanged);
        EXPECT_THROW(target.gather(1, invalid_index), std::out_of_range);
        verify_valid_scatter();
        const auto selected = target.gather(1, valid_index);
        EXPECT_EQ(download(selected), std::vector<pm::Index>(ROWS * LENGTH,
            GetParam() == pm::kBool ? 1 : LENGTH / BINS));

        const auto other_type = GetParam() == pm::kInt64 ? pm::kInt32 : pm::kInt64;
        auto other_target = pm::ones({ROWS, BINS}, options().dtype(other_type));
        const auto other_source = pm::ones({ROWS, LENGTH}, options().dtype(other_type));
        EXPECT_THROW(other_target.scatter_add_(1, invalid_index, other_source), std::out_of_range);
        EXPECT_EQ(download(other_target), std::vector<pm::Index>(ROWS * BINS, 1));
        verify_valid_scatter();
        other_target.scatter_add_(1, valid_index, other_source);
        EXPECT_EQ(download(other_target), std::vector<pm::Index>(ROWS * BINS, 1 + LENGTH / BINS));

        auto aliased = pm::ones({ROWS, BINS}, options());
        std::vector<pm::Index> alias_ids(ROWS * BINS, 1);
        auto alias_index = indices(alias_ids, {ROWS, BINS});
        alias_index.select(0, ROWS - 1).select(0, BINS - 1).fill_(BINS);
        EXPECT_THROW(aliased.scatter_add_(1, alias_index, aliased), std::out_of_range);
        EXPECT_EQ(download(aliased), std::vector<pm::Index>(ROWS * BINS, 1));
        verify_valid_scatter();
        alias_index.select(0, ROWS - 1).select(0, BINS - 1).fill_(1);
        aliased.scatter_add_(1, alias_index, aliased);
        std::vector<pm::Index> alias_expected(ROWS * BINS, 1);
        for (pm::Index row = 0; row < ROWS; ++row)
            alias_expected[row * BINS + 1] = GetParam() == pm::kBool ? 1 : 1 + BINS;
        EXPECT_EQ(download(aliased), alias_expected);
        verify_valid_scatter();

        const auto floating = pm::isAvailable(pm::kCUDA, pm::kFloat32) ? pm::kFloat32 : pm::kFloat64;
        if (pm::isAvailable(pm::kCUDA, floating))
        {
            const auto valid_float = pm::full({257}, 1.75, options().dtype(floating));
            auto invalid_float = valid_float.clone();
            invalid_float.select(0, 256).fill_(std::numeric_limits<double>::infinity());
            auto integer = pm::full({257}, 42, options().dtype(pm::kInt64));
            EXPECT_THROW(integer.copy_(invalid_float), std::out_of_range);
            EXPECT_EQ(download(integer), std::vector<pm::Index>(257, 42));
            verify_valid_scatter();
            EXPECT_THROW(invalid_float.to(pm::kInt64), std::out_of_range);
            verify_valid_scatter();
            EXPECT_THROW(target.scatter_add_(1, invalid_index, source), std::out_of_range);
            EXPECT_EQ(download(target), std::vector<pm::Index>(ROWS * BINS,
                GetParam() == pm::kBool ? 1 : LENGTH / BINS));
            EXPECT_EQ(download(valid_float.to(pm::kInt64)), std::vector<pm::Index>(257, 1));
            integer.copy_(valid_float);
            EXPECT_EQ(download(integer), std::vector<pm::Index>(257, 1));
            verify_valid_scatter();
        }
    }

    TEST_P(TensorCudaScatter, FailureEpochWrapClearsAnOldMatchingDeviceToken)
    {
#ifdef PLAMATRIX_WITH_CUDA
        for (const auto* flag : {"PLAMATRIX_TENSOR_DISABLE_SCATTER_EPOCH",
                                "PLAMATRIX_TENSOR_DISABLE_DIRECT_SCATTER",
                                "PLAMATRIX_TENSOR_DISABLE_FUSED_SCATTER"})
        {
            const auto* value = std::getenv(flag);
            if (value && std::string(value) == "1") GTEST_SKIP() << "Direct epoch path disabled";
        }
        constexpr pm::Index LENGTH = 256, BINS = 16;
        std::vector<pm::Index> ids(LENGTH);
        for (pm::Index i = 0; i < LENGTH; ++i) ids[i] = i % BINS;
        auto index = indices(ids, {1, LENGTH});
        const auto source = pm::ones({1, LENGTH}, options());
        auto target = pm::zeros({1, BINS}, options());
        const auto context = pm::internal::tensor::Access::storage(target).context;
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        // First leave failure token 2 on the device, then make the next call reuse 2 after wrap.
        context->scatter_status_epoch = std::numeric_limits<int>::max();
        index.select(0, 0).select(0, LENGTH - 1).fill_(BINS);
        EXPECT_THROW(target.scatter_add_(1, index, source), std::out_of_range);
        ASSERT_EQ(context->scatter_status_epoch, 2);
        EXPECT_EQ(download(target), std::vector<pm::Index>(BINS, 0));
        context->scatter_status_epoch = std::numeric_limits<int>::max();
        index.select(0, 0).select(0, LENGTH - 1).fill_((LENGTH - 1) % BINS);
        target.scatter_add_(1, index, source);
        EXPECT_EQ(context->scatter_status_epoch, 2);
        EXPECT_EQ(download(target), std::vector<pm::Index>(BINS,
            GetParam() == pm::kBool ? 1 : LENGTH / BINS));
#else
        GTEST_SKIP() << "CUDA build required";
#endif
    }

    INSTANTIATE_TEST_SUITE_P(Dtypes, TensorCudaScatter, ::testing::Values(
        pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kInt32, pm::kUInt8, pm::kUInt16, pm::kBool));
}
