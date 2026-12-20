#include <cmath>
#include <limits>
#include <cstdlib>
#include <stdexcept>

#include <gtest/gtest.h>

#include <plamatrix/internal/ops/decomposition.h>
#include <plamatrix/internal/ops/gemm.h>
#include <plamatrix/internal/dense/dense_ops.h>

namespace plamatrix::internal
{

namespace
{

/// Compute A = U * diag(S) * Vt to verify SVD reconstruction.
/// @param U   m×m orthogonal matrix
/// @param S   min(m,n) × 1 column vector of singular values
/// @param Vt  n×n orthogonal matrix
/// @return  m×n matrix (reconstruction of original)
template <typename Scalar>
DenseStorage<Scalar, Device::CPU> reconstructFromSvd(const DenseStorage<Scalar, Device::CPU>& U,
                                                     const DenseStorage<Scalar, Device::CPU>& S,
                                                     const DenseStorage<Scalar, Device::CPU>& Vt)
{
    // Compute U * diag(S): each column of U is scaled by S[row, 0]
    Index m = U.rows();
    Index n = S.rows();   // min(m, n)
    DenseStorage<Scalar, Device::CPU> US(m, n);
    for (Index j = 0; j < n; ++j)
    {
        Scalar sj = S(j, 0);
        for (Index i = 0; i < m; ++i)
        {
            US(i, j) = U(i, j) * sj;
        }
    }

    // Multiply US * Vt: result is m × (Vt.cols()) = m × n_orig
    Index n_orig = Vt.cols();
    DenseStorage<Scalar, Device::CPU> result(m, n_orig);
    for (Index j = 0; j < n_orig; ++j)
    {
        for (Index i = 0; i < m; ++i)
        {
            Scalar sum = Scalar(0);
            for (Index k = 0; k < n; ++k)
            {
                sum += US(i, k) * Vt(k, j);
            }
            result(i, j) = sum;
        }
    }
    return result;
}

/// Check orthogonality: U^T * U ≈ I
template <typename Scalar>
bool isOrthogonal(const DenseStorage<Scalar, Device::CPU>& U, Scalar tolerance)
{
    Index n = U.cols();
    for (Index j = 0; j < n; ++j)
    {
        for (Index i = 0; i < n; ++i)
        {
            Scalar dot = Scalar(0);
            for (Index k = 0; k < U.rows(); ++k)
            {
                dot += U(k, i) * U(k, j);
            }
            Scalar expected = (i == j) ? Scalar(1) : Scalar(0);
            if (std::abs(dot - expected) > tolerance)
            {
                return false;
            }
        }
    }
    return true;
}

} // anonymous namespace

// SVD: decompose_3x3_Cpu — verify reconstruction and orthogonality
TEST(SVD, decompose_3x3_Cpu)
{
    // Known 3x3 matrix:
    // A = [ 4  1  2 ]
    //     [ 2  3  1 ]
    //     [ 1  2  4 ]
    DenseStorage<double, Device::CPU> A(3, 3);
    A.setValue(0, 0, 4.0);
    A.setValue(1, 0, 2.0);
    A.setValue(2, 0, 1.0);
    A.setValue(0, 1, 1.0);
    A.setValue(1, 1, 3.0);
    A.setValue(2, 1, 2.0);
    A.setValue(0, 2, 2.0);
    A.setValue(1, 2, 1.0);
    A.setValue(2, 2, 4.0);

    auto [U, S, Vt] = svd(A);

    // Check dimensions
    EXPECT_EQ(U.rows(), 3);
    EXPECT_EQ(U.cols(), 3);
    EXPECT_EQ(S.rows(), 3);
    EXPECT_EQ(S.cols(), 1);
    EXPECT_EQ(Vt.rows(), 3);
    EXPECT_EQ(Vt.cols(), 3);

    // Check singular values are sorted descending
    EXPECT_GE(S(0, 0), S(1, 0));
    EXPECT_GE(S(1, 0), S(2, 0));

    // Check singular values are positive
    EXPECT_GT(S(0, 0), 0.0);
    EXPECT_GT(S(1, 0), 0.0);
    EXPECT_GT(S(2, 0), 0.0);

    // Check orthogonality of U: U^T * U ≈ I
    EXPECT_TRUE(isOrthogonal(U, 1e-9));

    // Check orthogonality of Vt: Vt * Vt^T ≈ I
    EXPECT_TRUE(isOrthogonal(Vt, 1e-9));

    // Check reconstruction: U * diag(S) * Vt ≈ A
    auto A_recon = reconstructFromSvd(U, S, Vt);

    const double tol = 1e-9;
    for (Index j = 0; j < 3; ++j)
    {
        for (Index i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(A(i, j), A_recon(i, j), tol)
                << "Mismatch at (" << i << ", " << j << ")";
        }
    }
}

TEST(SVD, decompose_1x1_Cpu_Reconstructs)
{
    DenseStorage<double, Device::CPU> A(1, 1);
    A.setValue(0, 0, -2.5);

    auto [U, S, Vt] = svd(A);

    EXPECT_EQ(U.rows(), 1);
    EXPECT_EQ(U.cols(), 1);
    EXPECT_EQ(S.rows(), 1);
    EXPECT_EQ(S.cols(), 1);
    EXPECT_EQ(Vt.rows(), 1);
    EXPECT_EQ(Vt.cols(), 1);
    EXPECT_NEAR(S(0, 0), 2.5, 1e-12);
    EXPECT_TRUE(isOrthogonal(U, 1e-12));
    EXPECT_TRUE(isOrthogonal(Vt, 1e-12));

    auto A_recon = reconstructFromSvd(U, S, Vt);
    EXPECT_NEAR(A(0, 0), A_recon(0, 0), 1e-12);
}

TEST(SVD, decompose_TallRectangularCpu_ReturnsFullShapesAndReconstructs)
{
    DenseStorage<double, Device::CPU> A(4, 2);
    A.setValue(0, 0, 1.0);
    A.setValue(1, 0, 2.0);
    A.setValue(2, 0, 3.0);
    A.setValue(3, 0, 4.0);
    A.setValue(0, 1, -1.0);
    A.setValue(1, 1, 0.5);
    A.setValue(2, 1, 2.0);
    A.setValue(3, 1, -0.5);

    auto [U, S, Vt] = svd(A);

    EXPECT_EQ(U.rows(), 4);
    EXPECT_EQ(U.cols(), 4);
    EXPECT_EQ(S.rows(), 2);
    EXPECT_EQ(S.cols(), 1);
    EXPECT_EQ(Vt.rows(), 2);
    EXPECT_EQ(Vt.cols(), 2);
    EXPECT_TRUE(isOrthogonal(U, 1e-9));
    EXPECT_TRUE(isOrthogonal(Vt, 1e-9));

    auto A_recon = reconstructFromSvd(U, S, Vt);
    for (Index j = 0; j < A.cols(); ++j)
    {
        for (Index i = 0; i < A.rows(); ++i)
        {
            EXPECT_NEAR(A(i, j), A_recon(i, j), 1e-9)
                << "Tall SVD mismatch at (" << i << ", " << j << ")";
        }
    }
}

TEST(SVD, decompose_ZeroSizedCpu_Throws)
{
    DenseStorage<double, Device::CPU> no_rows(0, 3);
    DenseStorage<double, Device::CPU> no_cols(3, 0);

    EXPECT_THROW(svd(no_rows), std::runtime_error);
    EXPECT_THROW(svd(no_cols), std::runtime_error);
}

TEST(SVD, decompose_LargeRoundRobinCpu_ReconstructsDeterministically)
{
    constexpr Index rows = 80;
    constexpr Index columns = 64;
    DenseStorage<double, Device::CPU> matrix(rows, columns);
    for (Index column = 0; column < columns; ++column)
    {
        for (Index row = 0; row < rows; ++row)
        {
            matrix(row, column) = std::sin(0.13 * static_cast<double>(row + 1) *
                                           static_cast<double>(column + 1)) +
                                  (row == column ? 2.0 : 0.0);
        }
    }

    const auto [u, singular_values, vt] = svd(matrix);
    const auto reconstructed = reconstructFromSvd(u, singular_values, vt);
    EXPECT_TRUE(isOrthogonal(u, 2e-9));
    EXPECT_TRUE(isOrthogonal(vt, 2e-9));
    for (Index column = 0; column < columns; ++column)
    {
        for (Index row = 0; row < rows; ++row)
        {
            EXPECT_NEAR(matrix(row, column), reconstructed(row, column), 2e-8);
        }
    }
}

TEST(SVD, decompose_ZeroMatrixCpu_ReturnsFiniteOrthonormalFactors)
{
    DenseStorage<double, Device::CPU> A(3, 3);

    auto [U, S, Vt] = svd(A);

    EXPECT_EQ(U.rows(), 3);
    EXPECT_EQ(U.cols(), 3);
    EXPECT_EQ(S.rows(), 3);
    EXPECT_EQ(S.cols(), 1);
    EXPECT_EQ(Vt.rows(), 3);
    EXPECT_EQ(Vt.cols(), 3);

    for (Index i = 0; i < S.rows(); ++i)
    {
        EXPECT_TRUE(std::isfinite(S(i, 0)));
        EXPECT_NEAR(S(i, 0), 0.0, 1e-12);
    }
    for (Index j = 0; j < U.cols(); ++j)
    {
        for (Index i = 0; i < U.rows(); ++i)
        {
            EXPECT_TRUE(std::isfinite(U(i, j)));
        }
    }
    for (Index j = 0; j < Vt.cols(); ++j)
    {
        for (Index i = 0; i < Vt.rows(); ++i)
        {
            EXPECT_TRUE(std::isfinite(Vt(i, j)));
        }
    }

    EXPECT_TRUE(isOrthogonal(U, 1e-12));
    EXPECT_TRUE(isOrthogonal(Vt, 1e-12));

    auto A_recon = reconstructFromSvd(U, S, Vt);
    for (Index j = 0; j < A.cols(); ++j)
    {
        for (Index i = 0; i < A.rows(); ++i)
        {
            EXPECT_NEAR(A_recon(i, j), 0.0, 1e-12);
        }
    }
}

TEST(SVD, decompose_WideRectangularCpu_ReturnsFullShapesAndReconstructs)
{
    DenseStorage<double, Device::CPU> A(2, 4);
    A.setValue(0, 0, 1.0);
    A.setValue(1, 0, -2.0);
    A.setValue(0, 1, 0.5);
    A.setValue(1, 1, 3.0);
    A.setValue(0, 2, -1.5);
    A.setValue(1, 2, 2.5);
    A.setValue(0, 3, 4.0);
    A.setValue(1, 3, -0.25);

    auto [U, S, Vt] = svd(A);

    EXPECT_EQ(U.rows(), 2);
    EXPECT_EQ(U.cols(), 2);
    EXPECT_EQ(S.rows(), 2);
    EXPECT_EQ(S.cols(), 1);
    EXPECT_EQ(Vt.rows(), 4);
    EXPECT_EQ(Vt.cols(), 4);
    EXPECT_TRUE(isOrthogonal(U, 1e-9));
    EXPECT_TRUE(isOrthogonal(Vt, 1e-9));

    auto A_recon = reconstructFromSvd(U, S, Vt);
    for (Index j = 0; j < A.cols(); ++j)
    {
        for (Index i = 0; i < A.rows(); ++i)
        {
            EXPECT_NEAR(A(i, j), A_recon(i, j), 1e-9)
                << "Wide SVD mismatch at (" << i << ", " << j << ")";
        }
    }
}

// SVD: decompose_3x3_Gpu — same matrix on GPU via cuSOLVER
#ifdef PLAMATRIX_WITH_CUDA
TEST(SVD, decompose_3x3_Gpu)
{
    DenseStorage<double, Device::CPU> A_cpu(3, 3);
    A_cpu.setValue(0, 0, 4.0);
    A_cpu.setValue(1, 0, 2.0);
    A_cpu.setValue(2, 0, 1.0);
    A_cpu.setValue(0, 1, 1.0);
    A_cpu.setValue(1, 1, 3.0);
    A_cpu.setValue(2, 1, 2.0);
    A_cpu.setValue(0, 2, 2.0);
    A_cpu.setValue(1, 2, 1.0);
    A_cpu.setValue(2, 2, 4.0);

    auto A_gpu = A_cpu.toGpu();
    auto [U_gpu, S_gpu, Vt_gpu] = svd(A_gpu);

    auto U = U_gpu.toCpu();
    auto S = S_gpu.toCpu();
    auto Vt = Vt_gpu.toCpu();

    // Check dimensions
    EXPECT_EQ(U.rows(), 3);
    EXPECT_EQ(U.cols(), 3);
    EXPECT_EQ(S.rows(), 3);
    EXPECT_EQ(S.cols(), 1);
    EXPECT_EQ(Vt.rows(), 3);
    EXPECT_EQ(Vt.cols(), 3);

    // Check singular values are sorted descending
    EXPECT_GE(S(0, 0), S(1, 0));
    EXPECT_GE(S(1, 0), S(2, 0));

    // Check singular values are positive
    EXPECT_GT(S(0, 0), 0.0);
    EXPECT_GT(S(1, 0), 0.0);
    EXPECT_GT(S(2, 0), 0.0);

    // Check orthogonality of U
    EXPECT_TRUE(isOrthogonal(U, 1e-6));

    // Check orthogonality of Vt
    EXPECT_TRUE(isOrthogonal(Vt, 1e-6));

    // Check reconstruction: U * diag(S) * Vt ≈ A
    auto A_recon = reconstructFromSvd(U, S, Vt);

    const double tol = 1e-6;
    for (Index j = 0; j < 3; ++j)
    {
        for (Index i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(A_cpu(i, j), A_recon(i, j), tol)
                << "Mismatch at (" << i << ", " << j << ")";
        }
    }
}

TEST(SVD, decompose_WideRectangularGpu_ReturnsFullShapesAndReconstructs)
{
    DenseStorage<double, Device::CPU> A_cpu(2, 4);
    const double values[] = {1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 4.0, 1.5};
    for (Index column = 0; column < 4; ++column)
    {
        for (Index row = 0; row < 2; ++row)
        {
            A_cpu(row, column) = values[column * 2 + row];
        }
    }

    auto [U_gpu, S_gpu, Vt_gpu] = svd(A_cpu.toGpu());
    auto U = U_gpu.toCpu();
    auto S = S_gpu.toCpu();
    auto Vt = Vt_gpu.toCpu();
    EXPECT_EQ(U.rows(), 2);
    EXPECT_EQ(U.cols(), 2);
    EXPECT_EQ(S.rows(), 2);
    EXPECT_EQ(Vt.rows(), 4);
    EXPECT_EQ(Vt.cols(), 4);

    auto reconstructed = reconstructFromSvd(U, S, Vt);
    for (Index column = 0; column < 4; ++column)
    {
        for (Index row = 0; row < 2; ++row)
        {
            EXPECT_NEAR(A_cpu(row, column), reconstructed(row, column), 1e-5);
        }
    }
}
#endif

// QR: decompose_3x2_Cpu — verify Q orthogonal, R upper triangular, A ≈ Q * R
TEST(QR, decompose_3x2_Cpu)
{
    // 3x2 matrix: A = [1 4; 2 5; 3 6] (column-major)
    DenseStorage<double, Device::CPU> A(3, 2);
    A.setValue(0, 0, 1.0);
    A.setValue(1, 0, 2.0);
    A.setValue(2, 0, 3.0);
    A.setValue(0, 1, 4.0);
    A.setValue(1, 1, 5.0);
    A.setValue(2, 1, 6.0);

    auto [Q, R] = qr(A);

    // Q should be 3x3 (square, orthogonal)
    EXPECT_EQ(Q.rows(), 3);
    EXPECT_EQ(Q.cols(), 3);
    // R should be 3x2 (upper triangular)
    EXPECT_EQ(R.rows(), 3);
    EXPECT_EQ(R.cols(), 2);

    // Check Q is orthogonal: Q^T * Q ≈ I
    EXPECT_TRUE(isOrthogonal(Q, 1e-9));

    // Check R is upper triangular
    for (Index j = 0; j < 2; ++j)
    {
        for (Index i = j + 1; i < 3; ++i)
        {
            EXPECT_NEAR(R(i, j), 0.0, 1e-9)
                << "R not upper triangular at (" << i << ", " << j << ")";
        }
    }

    // Check A ≈ Q * R (3x3 * 3x2 = 3x2)
    const double tol = 1e-9;
    for (Index j = 0; j < 2; ++j)
    {
        for (Index i = 0; i < 3; ++i)
        {
            double qr_sum = 0.0;
            for (Index k = 0; k < 3; ++k)
            {
                qr_sum += Q(i, k) * R(k, j);
            }
            EXPECT_NEAR(A(i, j), qr_sum, tol)
                << "QR mismatch at (" << i << ", " << j << ")";
        }
    }
}

TEST(QR, decompose_ZeroSizedCpu_Throws)
{
    DenseStorage<double, Device::CPU> no_rows(0, 3);
    DenseStorage<double, Device::CPU> no_cols(3, 0);

    EXPECT_THROW(qr(no_rows), std::runtime_error);
    EXPECT_THROW(qr(no_cols), std::runtime_error);
}

TEST(QR, decompose_LargeHouseholderCpu_Reconstructs)
{
    constexpr Index rows = 96;
    constexpr Index columns = 40;
    DenseStorage<double, Device::CPU> matrix(rows, columns);
    for (Index column = 0; column < columns; ++column)
    {
        for (Index row = 0; row < rows; ++row)
        {
            matrix(row, column) = std::cos(0.07 * static_cast<double>(row + 1) *
                                           static_cast<double>(column + 2));
        }
    }
    const auto [q, r] = qr(matrix);
    EXPECT_TRUE(isOrthogonal(q, 2e-10));
    const auto reconstructed = gemm(q, r);
    for (Index column = 0; column < columns; ++column)
    {
        for (Index row = 0; row < rows; ++row)
        {
            EXPECT_NEAR(matrix(row, column), reconstructed(row, column), 2e-10);
        }
    }
}

// QR: decompose_3x2_Gpu — same matrix on GPU via cuSOLVER
#ifdef PLAMATRIX_WITH_CUDA
TEST(QR, decompose_3x2_Gpu)
{
    DenseStorage<double, Device::CPU> A_cpu(3, 2);
    A_cpu.setValue(0, 0, 1.0);
    A_cpu.setValue(1, 0, 2.0);
    A_cpu.setValue(2, 0, 3.0);
    A_cpu.setValue(0, 1, 4.0);
    A_cpu.setValue(1, 1, 5.0);
    A_cpu.setValue(2, 1, 6.0);

    auto A_gpu = A_cpu.toGpu();
    auto [Q_gpu, R_gpu] = qr(A_gpu);

    auto Q = Q_gpu.toCpu();
    auto R = R_gpu.toCpu();

    // Q should be 3x3, R should be 3x2
    EXPECT_EQ(Q.rows(), 3);
    EXPECT_EQ(Q.cols(), 3);
    EXPECT_EQ(R.rows(), 3);
    EXPECT_EQ(R.cols(), 2);

    // Check Q is orthogonal
    EXPECT_TRUE(isOrthogonal(Q, 1e-6));

    // Check R is upper triangular
    for (Index j = 0; j < 2; ++j)
    {
        for (Index i = j + 1; i < 3; ++i)
        {
            EXPECT_NEAR(R(i, j), 0.0, 1e-6)
                << "R not upper triangular at (" << i << ", " << j << ")";
        }
    }

    // Check A ≈ Q * R
    const double tol = 1e-6;
    for (Index j = 0; j < 2; ++j)
    {
        for (Index i = 0; i < 3; ++i)
        {
            double qr_sum = 0.0;
            for (Index k = 0; k < 3; ++k)
            {
                qr_sum += Q(i, k) * R(k, j);
            }
            EXPECT_NEAR(A_cpu(i, j), qr_sum, tol)
                << "QR mismatch at (" << i << ", " << j << ")";
        }
    }
}
#endif

// Eigh: symmetric_2x2_Cpu — verify eigenvalues
TEST(Eigh, symmetric_2x2_Cpu)
{
    // Symmetric 2x2 matrix: A = [2 1; 1 2], eigenvalues = 3, 1
    DenseStorage<double, Device::CPU> A(2, 2);
    A.setValue(0, 0, 2.0);
    A.setValue(1, 0, 1.0);
    A.setValue(0, 1, 1.0);
    A.setValue(1, 1, 2.0);

    auto eigvals = eigh(A);

    // Should return a column vector of eigenvalues
    EXPECT_EQ(eigvals.rows(), 2);
    EXPECT_EQ(eigvals.cols(), 1);

    // Eigenvalues should be sorted descending
    EXPECT_GE(eigvals(0, 0), eigvals(1, 0));

    // Check values: λ₁ = 3, λ₂ = 1
    EXPECT_NEAR(eigvals(0, 0), 3.0, 1e-9);
    EXPECT_NEAR(eigvals(1, 0), 1.0, 1e-9);
}

TEST(Eigh, zeroSizedCpu_Throws)
{
    DenseStorage<double, Device::CPU> A(0, 0);

    EXPECT_THROW(eigh(A), std::runtime_error);
}

TEST(Eigh, nonSquareCpu_Throws)
{
    DenseStorage<double, Device::CPU> A(2, 3);

    EXPECT_THROW(eigh(A), std::runtime_error);
}

TEST(Eigh, symmetricTridiagonalLargeMatchesClosedFormSpectrum)
{
    constexpr Index dimension = 64;
    DenseStorage<double, Device::CPU> matrix(dimension, dimension);
    for (Index index = 0; index < dimension; ++index)
    {
        matrix(index, index) = 2.0;
        if (index + 1 < dimension)
        {
            matrix(index, index + 1) = 1.0;
            matrix(index + 1, index) = 1.0;
        }
    }
    const auto eigenvalues = eigh(matrix);
    const double pi = std::acos(-1.0);
    for (Index index = 0; index < dimension; ++index)
    {
        const double expected = 2.0 + 2.0 * std::cos(
            static_cast<double>(index + 1) * pi / static_cast<double>(dimension + 1));
        EXPECT_NEAR(eigenvalues(index, 0), expected, 2e-11);
    }
}

// Eigh: symmetric_2x2_Gpu — same matrix on GPU via cuSOLVER
#ifdef PLAMATRIX_WITH_CUDA
TEST(Eigh, symmetric_2x2_Gpu)
{
    DenseStorage<double, Device::CPU> A_cpu(2, 2);
    A_cpu.setValue(0, 0, 2.0);
    A_cpu.setValue(1, 0, 1.0);
    A_cpu.setValue(0, 1, 1.0);
    A_cpu.setValue(1, 1, 2.0);

    auto A_gpu = A_cpu.toGpu();
    auto eigvals_gpu = eigh(A_gpu);
    auto eigvals = eigvals_gpu.toCpu();

    // Should return a column vector of eigenvalues
    EXPECT_EQ(eigvals.rows(), 2);
    EXPECT_EQ(eigvals.cols(), 1);

    // Eigenvalues should be sorted descending
    EXPECT_GE(eigvals(0, 0), eigvals(1, 0));

    // Check values: λ₁ = 3, λ₂ = 1
    EXPECT_NEAR(eigvals(0, 0), 3.0, 1e-6);
    EXPECT_NEAR(eigvals(1, 0), 1.0, 1e-6);
}

template <typename T>
void checkCudaQr()
{
    for (const auto& shape : {std::pair<int, int>{37, 9}, {9, 37}, {17, 17}, {1, 7}, {7, 1}})
    {
        const auto [m, n] = shape;
        SCOPED_TRACE(::testing::Message() << m << "x" << n);
        DenseStorage<T, Device::CPU> a(m, n);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                a(i, j) = T(((7 * i + 3 * j) % 19 - 9) / 16.0 + (i == j ? 2.0 : 0.0));
        if (m == n)
            for (int i = 0; i < m; ++i) a(i, n - 1) = a(i, 0);
        const auto input = a.toGpu();
        const auto [qg, rg] = qr(input);
        const auto q = qg.toCpu(), r = rg.toCpu(), copy = input.toCpu();
        ASSERT_EQ(q.rows(), m);
        ASSERT_EQ(q.cols(), m);
        ASSERT_EQ(r.rows(), m);
        ASSERT_EQ(r.cols(), n);
        double norm = 0, residual = 0, orthogonal = 0;
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                EXPECT_EQ(copy(i, j), a(i, j));
                if (i > j) EXPECT_EQ(r(i, j), 0);
                double error = -a(i, j);
                for (int k = 0; k < m; ++k) error += double(q(i, k)) * r(k, j);
                norm += double(a(i, j)) * a(i, j);
                residual += error * error;
            }
            for (int j = 0; j < m; ++j)
            {
                double error = i == j ? -1.0 : 0.0;
                for (int k = 0; k < m; ++k) error += double(q(k, i)) * q(k, j);
                orthogonal += error * error;
            }
        }
        const double tolerance = 64 * std::numeric_limits<T>::epsilon();
        EXPECT_LT(std::sqrt(residual / norm), tolerance);
        EXPECT_LT(std::sqrt(orthogonal / m), tolerance);
    }
}

template <typename T>
void checkCudaSpectrum()
{
    for (int n : {1, 17, 32})
    {
        // Repeated 2x2 blocks with eigenvalues -3, 1 and an optional unpaired zero.
        DenseStorage<T, Device::CPU> a(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                a(i, j) = i / 2 != j / 2 ? 0 : i != j ? 2 : (i ^ 1) >= n ? 0 : -1;
        const auto input = a.toGpu();
        const auto spectrum = eigh(input).toCpu();
        const auto [vg, dg] = eighDecomposition(input);
        const auto v = vg.toCpu(), d = dg.toCpu(), copy = input.toCpu();
        ASSERT_EQ(spectrum.rows(), n);
        ASSERT_EQ(spectrum.cols(), 1);
        const double tolerance = 64 * std::numeric_limits<T>::epsilon();
        for (int j = 0; j < n; ++j)
        {
            const double expected = j < n / 2 ? 1 : j >= n - n / 2 ? -3 : 0;
            EXPECT_NEAR(spectrum(j, 0), expected, tolerance);
            EXPECT_NEAR(d(n - j - 1, 0), expected, tolerance);
            for (int i = 0; i < n; ++i)
            {
                EXPECT_EQ(copy(i, j), a(i, j));
                double value = 0;
                for (int k = 0; k < n; ++k) value += double(a(i, k)) * v(k, j);
                EXPECT_NEAR(value, double(d(j, 0)) * v(i, j), tolerance);
            }
        }
    }
}

TEST(QR, FullRectangularAndRankDeficientGpu)
{
#ifdef PLAMATRIX_USE_FLOAT
    checkCudaQr<float>();
#endif
#ifdef PLAMATRIX_USE_DOUBLE
    checkCudaQr<double>();
#endif
}

TEST(Eigh, RepeatedSpectrumAndEigenpairResidualGpu)
{
#ifdef PLAMATRIX_USE_FLOAT
    checkCudaSpectrum<float>();
#endif
#ifdef PLAMATRIX_USE_DOUBLE
    checkCudaSpectrum<double>();
#endif
}
#endif

} // namespace plamatrix::internal
