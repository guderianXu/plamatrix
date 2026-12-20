#include <array>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/nn/functional.h>
#include <plamatrix/tensor.h>

namespace
{
    namespace pm = plamatrix;
    namespace F = pm::nn::functional;

    class TensorCudaPooling : public ::testing::TestWithParam<pm::ScalarType>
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

        pm::Tensor values(const std::vector<pm::Index>& shape)
        {
            auto host = pm::empty(shape, options());
            for (pm::Index i = 0; i < host.numel(); ++i)
            {
                const auto value = static_cast<int>((i * 37 + i / 17) % 997) - 500;
                if (GetParam() == pm::kFloat32) host.data_ptr<float>()[i] = static_cast<float>(value);
                else host.data_ptr<double>()[i] = value;
            }
            return host;
        }

        void equal(const pm::Tensor& actual, const pm::Tensor& expected)
        {
            ASSERT_EQ(actual.sizes(), expected.sizes());
            ASSERT_EQ(actual.dtype(), expected.dtype());
            const auto a = actual.cpu().contiguous(), b = expected.cpu().contiguous();
            if (a.numel() == 0) return;
            if (GetParam() == pm::kFloat32)
                ASSERT_EQ(std::memcmp(a.data_ptr<float>(), b.data_ptr<float>(), a.numel() * sizeof(float)), 0);
            else
                ASSERT_EQ(std::memcmp(a.data_ptr<double>(), b.data_ptr<double>(), a.numel() * sizeof(double)), 0);
        }

        void check(const pm::Tensor& host, const F::MaxPool2dFuncOptions& opts)
        {
            const auto gpu = host.to(pm::kCUDA);
            equal(F::max_pool2d(gpu, opts), F::max_pool2d(host, opts));
        }
    };

    TEST_P(TensorCudaPooling, RectangularTilesCoverPaddingPlanesCeilAndPartialBlocks)
    {
        for (const auto size : std::vector<std::array<pm::Index, 2>>{
            {1, 1}, {1, 65}, {65, 1}, {2, 2}, {3, 3}, {5, 7}, {7, 31}, {8, 32}, {9, 33},
            {31, 63}, {33, 65}, {129, 257}, {1024, 1024}})
        {
            const auto host = values({2, 3, size[0], size[1]});
            for (const int top : {0, 1})
            for (const int left : {0, 1})
            {
                if ((!top && size[0] < 3) || (!left && size[1] < 3)) continue;
                for (const bool ceil : {false, true})
                {
                    const auto opts = F::MaxPool2dFuncOptions(3).stride(1).padding({top, left}).ceil_mode(ceil);
                    check(host, opts);
                    if (size[0] < 1024) check(host.select(0, 1), opts);
                }
            }
        }
    }

    TEST_P(TensorCudaPooling, DenseOffsetsAndStridedInputsMatchCpuBitwise)
    {
        const auto host = values({3, 2, 9, 35});
        const auto gpu = host.to(pm::kCUDA);
        const auto opts = F::MaxPool2dFuncOptions(3).stride(1).padding(1);
        equal(F::max_pool2d(gpu.narrow(0, 1, 2), opts), F::max_pool2d(host.narrow(0, 1, 2), opts));
        equal(F::max_pool2d(gpu.select(0, 1), opts), F::max_pool2d(host.select(0, 1), opts));
        equal(F::max_pool2d(gpu.transpose(-1, -2), opts), F::max_pool2d(host.transpose(-1, -2), opts));
        equal(F::max_pool2d(gpu.slice(-1, 1, 34, 2), opts), F::max_pool2d(host.slice(-1, 1, 34, 2), opts));
        const auto empty = pm::empty({0, 2, pm::Index(1) << 33, 5}, options());
        equal(F::max_pool2d(empty.to(pm::kCUDA), opts), F::max_pool2d(empty, opts));
    }

    TEST_P(TensorCudaPooling, GridStridesCoverWideTallAndManyPlaneInputs)
    {
        const auto opts = F::MaxPool2dFuncOptions(3).stride(1).padding(1);
        check(values({65537, 1, 3, 3}), opts);
        check(values({1, 1, 1, pm::Index(65535) * 32 + 1}), opts);
        check(values({1, 1, pm::Index(65535) * 8 + 1, 1}), opts);
    }

    TEST_P(TensorCudaPooling, NaNPayloadInfinityAndSignedZeroKeepWindowVisitOrder)
    {
        auto host = pm::zeros({2, 3, 9, 35}, options());
        const auto inject = [](auto* pointer, auto nan_bits)
        {
            using T = std::remove_pointer_t<decltype(pointer)>;
            pointer[0] = -T(0);
            pointer[35] = -std::numeric_limits<T>::infinity();
            pointer[36] = std::numeric_limits<T>::infinity();
            std::memcpy(pointer + 31, &nan_bits, sizeof(T));
            ++nan_bits;
            std::memcpy(pointer + 33, &nan_bits, sizeof(T));
            ++nan_bits;
            std::memcpy(pointer + 35 * 8 + 34, &nan_bits, sizeof(T));
        };
        if (GetParam() == pm::kFloat32) inject(host.data_ptr<float>(), std::uint32_t(0x7fc00123));
        else inject(host.data_ptr<double>(), std::uint64_t(0x7ff8000000000123));
        check(host, F::MaxPool2dFuncOptions(3).stride(1).padding(1));
        check(host, F::MaxPool2dFuncOptions(3).stride(1).padding(0));
        auto zeros = pm::zeros({1, 1, 3, 3}, options());
        if (GetParam() == pm::kFloat32) zeros.data_ptr<float>()[0] = -0.0f;
        else zeros.data_ptr<double>()[0] = -0.0;
        check(zeros, F::MaxPool2dFuncOptions(3).stride(1).padding(1));
        check(pm::full({1, 1, 9, 35}, -std::numeric_limits<double>::infinity(), options()),
            F::MaxPool2dFuncOptions(3).stride(1).padding(1));
    }

    TEST_P(TensorCudaPooling, GeneralPoolingAndExtremaRetainFallbackBehavior)
    {
        const auto host = values({2, 2, 13, 35});
        check(host, F::MaxPool2dFuncOptions(3).stride(2).padding(1).ceil_mode(true));
        check(host, F::MaxPool2dFuncOptions(3).stride(1).padding(1).dilation(2));
        check(host, F::MaxPool2dFuncOptions(5).stride(1).padding(2));
        const auto volume = values({2, 2, 3, 9, 35});
        const auto opts = F::MaxPool3dFuncOptions(3).stride(1).padding(1);
        equal(F::max_pool3d(volume.to(pm::kCUDA), opts), F::max_pool3d(volume, opts));
        // An extrema mask must still follow the strict neighbor/finite-value contract.
        const auto extrema = pm::local_extrema2d(host.to(pm::kCUDA)).to(GetParam());
        equal(extrema, pm::local_extrema2d(host).to(GetParam()));
    }

    INSTANTIATE_TEST_SUITE_P(Dtypes, TensorCudaPooling, ::testing::Values(pm::kFloat32, pm::kFloat64));
}
