#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/internal/tensor/storage.h>

namespace
{
    namespace pm = plamatrix;
    class TensorCudaCast : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        }

        pm::TensorOptions options(pm::ScalarType type, pm::DeviceType device = pm::kCPU) const
        {
            return pm::TensorOptions().dtype(type).device(device);
        }

        void equal(const pm::Tensor& actual, const pm::Tensor& expected)
        {
            const auto a = actual.cpu().contiguous();
            const auto b = expected.cpu().contiguous();
            ASSERT_EQ(a.sizes(), b.sizes());
            ASSERT_EQ(a.dtype(), b.dtype());
            const auto bytes = a.numel() * pm::internal::tensor::scalarBytes(a.dtype());
            // Both CPU results are contiguous owned snapshots, so this compares all payload bits.
            EXPECT_EQ(std::memcmp(pm::internal::tensor::Access::storage(a).pointer(),
                                  pm::internal::tensor::Access::storage(b).pointer(), bytes), 0);
        }
    };

    TEST_F(TensorCudaCast, AllPairsPreserveDensePermutationsAndOffsets)
    {
        const std::array<pm::ScalarType, 7> types{
            pm::kFloat32, pm::kFloat64, pm::kInt64, pm::kInt32, pm::kUInt8, pm::kUInt16, pm::kBool};
        for (const auto source_type : types)
        {
            if (!pm::isAvailable(pm::kCUDA, source_type)) continue;
            const auto full_host = pm::arange(-520, 520, options(pm::kInt64)).to(source_type).reshape({40, 26});
            const auto host = full_host.narrow(0, 1, 38);
            const auto input = full_host.to(pm::kCUDA).narrow(0, 1, 38);
            for (const auto target_type : types)
            {
                if (!pm::isAvailable(pm::kCUDA, target_type)) continue;
                SCOPED_TRACE(static_cast<int>(source_type) * 10 + static_cast<int>(target_type));
                for (const bool transposed : {false, true})
                {
                    auto backing = pm::full({40, 26}, 7, options(target_type, pm::kCUDA));
                    auto destination = backing.narrow(0, 1, 38);
                    auto expected = pm::full({40, 26}, 7, options(target_type));
                    if (transposed) destination.transpose(0, 1).copy_(input.transpose(0, 1));
                    else destination.copy_(input);
                    expected.narrow(0, 1, 38).copy_(host);
                    equal(backing, expected);
                    const auto converted = input.transpose(0, 1).to(target_type);
                    EXPECT_EQ(converted.strides(), input.transpose(0, 1).strides());
                    equal(converted, host.transpose(0, 1).to(target_type));
                }
            }
        }
    }

    TEST_F(TensorCudaCast, InvalidGridStrideTailLeavesEveryTargetElementUnchanged)
    {
        // More elements than the 4096-block status window, with a partial final iteration.
        constexpr pm::Index COUNT = 4096 * 256 + 257;
        for (const auto source_type : {pm::kFloat32, pm::kFloat64})
        {
            if (!pm::isAvailable(pm::kCUDA, source_type)) continue;
            for (const auto target_type : {pm::kInt64, pm::kInt32, pm::kUInt8, pm::kUInt16})
            {
                SCOPED_TRACE(static_cast<int>(source_type) * 10 + static_cast<int>(target_type));
                auto host = pm::full({COUNT}, 1.75, options(source_type));
                const double limit = target_type == pm::kInt32 ? 2147483648.0 : 9223372036854775808.0;
                for (const double bad : {limit, -std::numeric_limits<double>::infinity(),
                                         std::numeric_limits<double>::quiet_NaN()})
                {
                    if (source_type == pm::kFloat32) host.data_ptr<float>()[COUNT - 1] = static_cast<float>(bad);
                    else host.data_ptr<double>()[COUNT - 1] = bad;
                    const auto input = host.to(pm::kCUDA);
                    for (const pm::Index step : {1, 2})
                    {
                        const auto size = COUNT * step + 2;
                        auto backing = pm::full({size}, 42, options(target_type, pm::kCUDA));
                        auto destination = backing.slice(0, 1, size - 1, step);
                        EXPECT_THROW(destination.copy_(input), std::out_of_range);
                        equal(backing, pm::full({size}, 42, options(target_type)));
                        // Reusing the same context after failure must reset the cached status.
                        destination.copy_(pm::full({}, 3.75, options(source_type, pm::kCUDA)));
                        auto expected = pm::full({size}, 42, options(target_type));
                        expected.slice(0, 1, size - 1, step).fill_(3);
                        equal(backing, expected);
                    }
                }
            }
        }
    }

    TEST_F(TensorCudaCast, FreshConversionRejectsInvalidLanesAndResetsStatusForStridedInputs)
    {
        // Exercise both the capped grid-stride loop and nonzero-offset, non-dense input addressing.
        constexpr pm::Index COUNT = 4096 * 256 + 257;
        for (const auto source_type : {pm::kFloat32, pm::kFloat64})
        {
            if (!pm::isAvailable(pm::kCUDA, source_type)) continue;
            for (const auto target_type : {pm::kInt64, pm::kInt32, pm::kUInt8, pm::kUInt16})
            {
                SCOPED_TRACE(static_cast<int>(source_type) * 10 + static_cast<int>(target_type));
                const double limit = target_type == pm::kInt32 ? 2147483648.0 : 9223372036854775808.0;
                for (const pm::Index step : {1, 2})
                {
                    auto host = pm::full({COUNT * step + 2}, 1.75, options(source_type));
                    auto view = host.slice(0, 1, COUNT * step + 1, step);
                    for (const pm::Index position : {pm::Index(0), COUNT / 2, COUNT - 1})
                    {
                        for (const double bad : {limit, -std::numeric_limits<double>::infinity(),
                                                 std::numeric_limits<double>::quiet_NaN()})
                        {
                            if (source_type == pm::kFloat32)
                                view.data_ptr<float>()[position * step] = static_cast<float>(bad);
                            else view.data_ptr<double>()[position * step] = bad;
                            const auto device = host.to(pm::kCUDA);
                            const auto input = device.slice(0, 1, COUNT * step + 1, step);
                            auto& context = *pm::internal::tensor::Access::storage(input).context;
                            const auto before = context.host_download_bytes;
                            EXPECT_THROW(input.to(target_type), std::out_of_range);
                            EXPECT_EQ(context.host_download_bytes, before);
                            equal(device, host); // Conversion never writes the original input.
                            if (source_type == pm::kFloat32) view.data_ptr<float>()[position * step] = 1.75f;
                            else view.data_ptr<double>()[position * step] = 1.75;
                        }
                    }
                    const auto device = host.to(pm::kCUDA);
                    const auto result = device.slice(0, 1, COUNT * step + 1, step).to(target_type);
                    equal(result, pm::full({COUNT}, 1, options(target_type)));
                    // Lower inclusive/upper exclusive boundaries still use the checked cast contract.
                    auto bounds = pm::empty({2}, options(source_type));
                    if (source_type == pm::kFloat32)
                    {
                        bounds.data_ptr<float>()[0] = static_cast<float>(-limit);
                        bounds.data_ptr<float>()[1] = std::nextafter(static_cast<float>(limit), 0.0f);
                    }
                    else
                    {
                        bounds.data_ptr<double>()[0] = -limit;
                        bounds.data_ptr<double>()[1] = std::nextafter(limit, 0.0);
                    }
                    equal(bounds.to(pm::kCUDA).to(target_type), bounds.to(target_type));
                }
            }
        }
    }
}
