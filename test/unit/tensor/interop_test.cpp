#include <type_traits>

#include <gtest/gtest.h>

#include <plamatrix/tensor.h>
#include <plamatrix/linalg.h>
#include <plamatrix/nn/functional.h>
#include <plamatrix/plamatrix.h>
#include <plamatrix/backend/v1/device.h>
#include <plamatrix/backend/v1/schur.h>

namespace
{
    namespace pm = plamatrix;
    static_assert(!std::is_same_v<pm::Device, pm::backend::v1::Device>);

    // Distinct batch values catch swapped strides and accidental reuse of the first matrix.
    TEST(TensorInterop, BroadcastMatmulAgreesWithColumnMajorMatrix)
    {
#ifdef PLAMATRIX_USE_DOUBLE
        using Scalar = double;
        constexpr auto dtype = pm::kFloat64;
#else
        using Scalar = float;
        constexpr auto dtype = pm::kFloat32;
#endif
        const auto host = pm::TensorOptions().dtype(dtype).device(pm::kCPU);
        const auto matrices = pm::arange(12, host).reshape({2, 2, 3});
        const auto weights = pm::arange(1, 4, 1, host).reshape({3, 1});
        pm::Matrix<Scalar, 3, 1> vector;
        for (pm::Index i = 0; i < 3; ++i)
        {
            vector(i, 0) = static_cast<Scalar>(i + 1);
        }
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (device == pm::kCUDA && !pm::isAvailable(device, dtype))
            {
                continue;
            }
            const auto product = matrices.to(device).matmul(weights.to(device));
            ASSERT_EQ(product.device().type(), device);
            ASSERT_EQ(product.sizes(), (std::vector<pm::Index>{2, 2, 1}));
            const auto result = product.cpu().contiguous();
            for (pm::Index batch = 0; batch < 2; ++batch)
            {
                pm::Matrix<Scalar, 2, 3> matrix;
                for (pm::Index row = 0; row < 2; ++row)
                {
                    for (pm::Index col = 0; col < 3; ++col)
                    {
                        matrix(row, col) = static_cast<Scalar>(6 * batch + 3 * row + col);
                    }
                }
                const pm::Matrix<Scalar, 2, 1> expected = matrix * vector;
                for (pm::Index row = 0; row < 2; ++row)
                {
                    EXPECT_EQ(result.data_ptr<Scalar>()[2 * batch + row], expected(row, 0));
                }
            }
        }
    }
    TEST(TensorInterop, ReadOnlyOverlappingWindowsAsEitherOperand)
    {
        for (auto dtype : {pm::kFloat32, pm::kFloat64})
        {
            for (auto device : {pm::kCPU, pm::kCUDA})
            {
                if (!pm::isAvailable(device, dtype)) continue;
                const auto options = pm::TensorOptions().dtype(dtype).device(device);
                const auto windows = pm::arange(6, options).unfold(0, 4, 1).view({3, 2, 2});
                const auto column = pm::ones({2, 1}, options);
                const auto left = windows.matmul(column).to(pm::kInt64).cpu();
                const auto right = column.transpose(0, 1).matmul(windows).to(pm::kInt64).cpu();
                const auto both = windows.matmul(windows).to(pm::kInt64).cpu();
                for (pm::Index i = 0; i < 3; ++i)
                {
                    EXPECT_EQ(left.data_ptr<pm::Index>()[2*i], 2*i + 1);
                    EXPECT_EQ(left.data_ptr<pm::Index>()[2*i+1], 2*i + 5);
                    EXPECT_EQ(right.data_ptr<pm::Index>()[2*i], 2*i + 2);
                    EXPECT_EQ(right.data_ptr<pm::Index>()[2*i+1], 2*i + 4);
                    EXPECT_EQ(both.data_ptr<pm::Index>()[4*i], i*i + (i+1)*(i+2));
                }
            }
        }
    }
}
