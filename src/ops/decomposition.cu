#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <type_traits>

#include <cublas_v2.h>
#include <cusolverDn.h>

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/core/cuda_buffer.h"
#include "plamatrix/internal/ops/decomposition.h"

namespace plamatrix::internal
{

namespace
{

/// Lazily initialized cuSOLVER handle
cusolverDnHandle_t getCusolverHandle()
{
    static thread_local cusolverDnHandle_t handle = nullptr;
    static thread_local int handle_device = -1;
    int current_device = 0;
    PLAMATRIX_CHECK_CUDA(cudaGetDevice(&current_device));
    if (handle != nullptr && handle_device != current_device)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDestroy(handle));
        handle = nullptr;
    }
    if (handle == nullptr)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnCreate(&handle));
        handle_device = current_device;
    }
    return handle;
}

int checkedCusolverInt(Index value, const char* name)
{
    if (value < 0 || value > static_cast<Index>(std::numeric_limits<int>::max()))
    {
        std::ostringstream oss;
        oss << name << " is outside cuSOLVER int range: " << value;
        throw std::runtime_error(oss.str());
    }
    return static_cast<int>(value);
}

template <typename Scalar>
std::tuple<DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>>
svdGpuImpl(const DenseStorage<Scalar, Device::GPU>& A)
{
    Index m = A.rows();
    Index n = A.cols();

    if (m == 0 || n == 0)
    {
        throw std::runtime_error("SVD: input matrix has zero dimensions");
    }
    if (m < n)
    {
        // Legacy gesvd requires a tall matrix.  Decompose A^T and swap the
        // orthogonal factors so the public result still represents A.
        auto transposed = A.transpose();
        auto [u_transposed, singular_values, vt_transposed] = svdGpuImpl(transposed);
        auto u = vt_transposed.transpose();
        auto vt = u_transposed.transpose();
        return std::make_tuple(std::move(u), std::move(singular_values), std::move(vt));
    }

    cusolverDnHandle_t handle = getCusolverHandle();

    signed char jobu  = 'A';  // All m columns of U
    signed char jobvt = 'A';  // All n rows of Vt

    int m_int    = checkedCusolverInt(m, "SVD m");
    int n_int    = checkedCusolverInt(n, "SVD n");
    int lda      = m_int;
    int ldu      = m_int;
    int ldvt     = n_int;
    int min_mn   = (m_int < n_int) ? m_int : n_int;  // std::min with plain ints

    // Copy A to device (gesvd overwrites A)
    DenseStorage<Scalar, Device::GPU> A_copy(m, n);
    PLAMATRIX_CHECK_CUDA(
        cudaMemcpy(A_copy.data(), A.data(),
                   static_cast<std::size_t>(m * n) * sizeof(Scalar),
                   cudaMemcpyDeviceToDevice));

    // Output matrices on GPU
    DenseStorage<Scalar, Device::GPU> U_gpu(m, m);
    DenseStorage<Scalar, Device::GPU> S_gpu(min_mn, 1);
    DenseStorage<Scalar, Device::GPU> Vt_gpu(n, n);

    // Query workspace size
    int lwork = 0;
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnSgesvd_bufferSize(handle, m_int, n_int, &lwork));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnDgesvd_bufferSize(handle, m_int, n_int, &lwork));
    }

    // Allocate workspace, rwork, and dev_info on GPU
    int rwork_size = (min_mn > 1) ? (min_mn - 1) : 1;
    detail::CudaBuffer work_buffer(static_cast<std::size_t>(lwork) * sizeof(Scalar));
    detail::CudaBuffer rwork_buffer(static_cast<std::size_t>(rwork_size) * sizeof(Scalar));
    detail::CudaBuffer info_buffer(sizeof(int));
    Scalar* d_work = work_buffer.as<Scalar>();
    Scalar* d_rwork = rwork_buffer.as<Scalar>();
    int* d_dev_info = info_buffer.as<int>();

    // Call gesvd
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnSgesvd(handle, jobu, jobvt,
                             m_int, n_int,
                             A_copy.data(), lda,
                             S_gpu.data(),
                             U_gpu.data(), ldu,
                             Vt_gpu.data(), ldvt,
                             d_work, lwork,
                             d_rwork,
                             d_dev_info));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnDgesvd(handle, jobu, jobvt,
                             m_int, n_int,
                             A_copy.data(), lda,
                             S_gpu.data(),
                             U_gpu.data(), ldu,
                             Vt_gpu.data(), ldvt,
                             d_work, lwork,
                             d_rwork,
                             d_dev_info));
    }

    // Check dev_info
    int host_dev_info = 0;
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(&host_dev_info, d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));


    if (host_dev_info < 0)
    {
        std::ostringstream oss;
        oss << "SVD: invalid argument at parameter " << -host_dev_info;
        throw std::runtime_error(oss.str());
    }
    if (host_dev_info > 0)
    {
        std::ostringstream oss;
        oss << "SVD: gesvd did not converge, " << host_dev_info << " superdiagonals did not converge";
        throw std::runtime_error(oss.str());
    }

    return {std::move(U_gpu), std::move(S_gpu), std::move(Vt_gpu)};
}

} // anonymous namespace

template <typename Scalar>
std::tuple<DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>>
svd(const DenseStorage<Scalar, Device::GPU>& A)
{
    return svdGpuImpl(A);
}

// Explicit template instantiations
#ifdef PLAMATRIX_USE_FLOAT
template std::tuple<DenseStorage<float, Device::GPU>, DenseStorage<float, Device::GPU>, DenseStorage<float, Device::GPU>>
svd(const DenseStorage<float, Device::GPU>&);
#endif

#ifdef PLAMATRIX_USE_DOUBLE
template std::tuple<DenseStorage<double, Device::GPU>, DenseStorage<double, Device::GPU>, DenseStorage<double, Device::GPU>>
svd(const DenseStorage<double, Device::GPU>&);
#endif

namespace
{

// geqrf stores Householder vectors below R's diagonal. Move them to the
// full Q workspace before clearing those same entries in R. Columns beyond
// min(m,n) of a wide R are entirely above the diagonal and stay untouched.
template <typename Scalar>
__global__ void splitQr(Scalar* factors, Scalar* q, Index rows, Index columns)
{
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * rows;
         i += static_cast<Index>(gridDim.x) * blockDim.x)
    {
        const Index row = i % rows, column = i / rows;
        if (column < columns)
        {
            q[i] = factors[i];
            if (row > column) factors[i] = Scalar(0);
        }
        else q[i] = row == column ? Scalar(1) : Scalar(0);
    }
}

template <typename Scalar>
__global__ void reverseEigenvalues(Scalar* values, Index n)
{
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < n / 2;
         i += static_cast<Index>(gridDim.x) * blockDim.x)
    {
        const Scalar value = values[i];
        values[i] = values[n - 1 - i];
        values[n - 1 - i] = value;
    }
}

unsigned decompositionBlocks(Index count)
{
    return static_cast<unsigned>(std::min<Index>((count - 1) / 256 + 1, 65535));
}

void checkQrStatus(int* status, const char* operation)
{
    int info = 0;
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(&info, status, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0)
    {
        std::ostringstream message;
        message << "QR: " << operation << " returned info=" << info;
        throw std::runtime_error(message.str());
    }
}

template <typename Scalar>
std::tuple<DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>>
qrGpuImpl(const DenseStorage<Scalar, Device::GPU>& A)
{
    const Index m = A.rows(), n = A.cols();
    if (!m || !n) throw std::runtime_error("QR: input matrix has zero dimensions");
    const int rows = checkedCusolverInt(m, "QR m"), cols = checkedCusolverInt(n, "QR n");
    const int k = std::min(rows, cols);
    const auto handle = getCusolverHandle();
    auto r = DenseStorage<Scalar, Device::GPU>::uninitialized(m, n);
    auto q = DenseStorage<Scalar, Device::GPU>::uninitialized(m, m);
    detail::CudaBuffer tau_buffer(static_cast<std::size_t>(k) * sizeof(Scalar));
    detail::CudaBuffer status_buffer(sizeof(int));
    auto* tau = tau_buffer.as<Scalar>();
    auto* status = status_buffer.as<int>();
    int factor_size = 0, generate_size = 0;
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSgeqrf_bufferSize(handle, rows, cols, r.data(), rows, &factor_size));
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSorgqr_bufferSize(handle, rows, rows, k, q.data(), rows,
                                                            tau, &generate_size));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDgeqrf_bufferSize(handle, rows, cols, r.data(), rows, &factor_size));
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDorgqr_bufferSize(handle, rows, rows, k, q.data(), rows,
                                                            tau, &generate_size));
    }
    if (factor_size < 0 || generate_size < 0) throw std::overflow_error("QR: invalid workspace size");
    const int size = std::max(factor_size, generate_size);
    detail::CudaBuffer workspace(static_cast<std::size_t>(size) * sizeof(Scalar));
    auto* work = workspace.as<Scalar>();
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(r.data(), A.data(), static_cast<std::size_t>(m * n) * sizeof(Scalar),
                                   cudaMemcpyDeviceToDevice));
    if constexpr (std::is_same_v<Scalar, float>)
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSgeqrf(handle, rows, cols, r.data(), rows, tau, work, size, status));
    else
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDgeqrf(handle, rows, cols, r.data(), rows, tau, work, size, status));
    checkQrStatus(status, "geqrf");

    splitQr<<<decompositionBlocks(m * m), 256>>>(r.data(), q.data(), m, n);
    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
    if constexpr (std::is_same_v<Scalar, float>)
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSorgqr(handle, rows, rows, k, q.data(), rows, tau, work, size, status));
    else
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDorgqr(handle, rows, rows, k, q.data(), rows, tau, work, size, status));
    checkQrStatus(status, "orgqr");
    return {std::move(q), std::move(r)};
}

template <typename Scalar>
DenseStorage<Scalar, Device::GPU> eighGpuImpl(const DenseStorage<Scalar, Device::GPU>& A)
{
    Index n = A.rows();

    if (n == 0)
    {
        throw std::runtime_error("Eigh: input matrix has zero dimensions");
    }

    if (A.cols() != n)
    {
        throw std::runtime_error("Eigh: input matrix must be square");
    }

    cusolverDnHandle_t handle = getCusolverHandle();

    int n_int = checkedCusolverInt(n, "Eigh n");
    int lda   = n_int;

    // We only need eigenvalues, not eigenvectors
    cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_NOVECTOR;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;

    // Allocate eigenvalue array on GPU
    auto eigvals_gpu = DenseStorage<Scalar, Device::GPU>::uninitialized(n, 1);

    // Copy A to GPU work matrix (syevd overwrites A)
    auto A_work = DenseStorage<Scalar, Device::GPU>::uninitialized(n, n);
    PLAMATRIX_CHECK_CUDA(
        cudaMemcpy(A_work.data(), A.data(),
                   static_cast<std::size_t>(n * n) * sizeof(Scalar),
                   cudaMemcpyDeviceToDevice));

    // Query workspace size
    int lwork = 0;
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnSsyevd_bufferSize(handle, jobz, uplo, n_int,
                                        A_work.data(), lda,
                                        eigvals_gpu.data(), &lwork));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnDsyevd_bufferSize(handle, jobz, uplo, n_int,
                                        A_work.data(), lda,
                                        eigvals_gpu.data(), &lwork));
    }

    if (lwork < 0) throw std::overflow_error("Eigh: invalid workspace size");
    detail::CudaBuffer workspace(static_cast<std::size_t>(lwork) * sizeof(Scalar));
    detail::CudaBuffer status(sizeof(int));
    auto* d_work = workspace.as<Scalar>();
    auto* d_dev_info = status.as<int>();

    // Call syevd
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnSsyevd(handle, jobz, uplo, n_int,
                             A_work.data(), lda,
                             eigvals_gpu.data(),
                             d_work, lwork, d_dev_info));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(
            cusolverDnDsyevd(handle, jobz, uplo, n_int,
                             A_work.data(), lda,
                             eigvals_gpu.data(),
                             d_work, lwork, d_dev_info));
    }

    // Check dev_info
    int host_dev_info = 0;
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(&host_dev_info, d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));

    if (host_dev_info < 0)
    {
        std::ostringstream oss;
        oss << "Eigh: invalid argument at parameter " << -host_dev_info;
        throw std::runtime_error(oss.str());
    }
    if (host_dev_info > 0)
    {
        std::ostringstream oss;
        oss << "Eigh: syevd did not converge, " << host_dev_info << " off-diagonals";
        throw std::runtime_error(oss.str());
    }

    // Only the values-only API promises descending order. The paired
    // decomposition below retains cuSOLVER's original eigenvector ordering.
    if (n > 1)
    {
        reverseEigenvalues<<<decompositionBlocks(n / 2), 256>>>(eigvals_gpu.data(), n);
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(nullptr));
    }

    return eigvals_gpu;
}

template <typename Scalar>
std::tuple<DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>>
eighDecompositionGpuImpl(const DenseStorage<Scalar, Device::GPU>& input)
{
    const Index n = input.rows();
    if (n == 0 || input.cols() != n)
    {
        throw std::runtime_error("Eigh: input matrix must be non-empty and square");
    }
    const int dimension = checkedCusolverInt(n, "Eigh n");
    auto vectors = DenseStorage<Scalar, Device::GPU>::uninitialized(n, n);
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(vectors.data(),
                                   input.data(),
                                   static_cast<std::size_t>(n * n) * sizeof(Scalar),
                                   cudaMemcpyDeviceToDevice));
    auto values = DenseStorage<Scalar, Device::GPU>::uninitialized(n, 1);
    cusolverDnHandle_t handle = getCusolverHandle();
    const auto mode = CUSOLVER_EIG_MODE_VECTOR;
    const auto triangle = CUBLAS_FILL_MODE_LOWER;
    int workspace_size = 0;
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSsyevd_bufferSize(handle,
                                                             mode,
                                                             triangle,
                                                             dimension,
                                                             vectors.data(),
                                                             dimension,
                                                             values.data(),
                                                             &workspace_size));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(handle,
                                                             mode,
                                                             triangle,
                                                             dimension,
                                                             vectors.data(),
                                                             dimension,
                                                             values.data(),
                                                             &workspace_size));
    }
    detail::CudaBuffer workspace(static_cast<std::size_t>(workspace_size) * sizeof(Scalar));
    detail::CudaBuffer status(sizeof(int));
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSsyevd(handle,
                                                  mode,
                                                  triangle,
                                                  dimension,
                                                  vectors.data(),
                                                  dimension,
                                                  values.data(),
                                                  workspace.as<Scalar>(),
                                                  workspace_size,
                                                  status.as<int>()));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDsyevd(handle,
                                                  mode,
                                                  triangle,
                                                  dimension,
                                                  vectors.data(),
                                                  dimension,
                                                  values.data(),
                                                  workspace.as<Scalar>(),
                                                  workspace_size,
                                                  status.as<int>()));
    }
    int host_status = 0;
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(&host_status, status.as<int>(), sizeof(int), cudaMemcpyDeviceToHost));
    if (host_status != 0)
    {
        throw std::runtime_error(host_status < 0 ? "Eigh: cuSOLVER rejected an argument"
                                                : "Eigh: cuSOLVER failed to converge");
    }
    return {std::move(vectors), std::move(values)};
}

template <typename Scalar>
DenseStorage<Scalar, Device::GPU> choleskyGpuImpl(const DenseStorage<Scalar, Device::GPU>& input)
{
    const Index n = input.rows();
    if (n == 0 || input.cols() != n)
    {
        throw std::runtime_error("Cholesky: input matrix must be non-empty and square");
    }
    const int dimension = checkedCusolverInt(n, "Cholesky n");
    auto factor = DenseStorage<Scalar, Device::GPU>::uninitialized(n, n);
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(factor.data(),
                                   input.data(),
                                   static_cast<std::size_t>(n * n) * sizeof(Scalar),
                                   cudaMemcpyDeviceToDevice));
    cusolverDnHandle_t handle = getCusolverHandle();
    int workspace_size = 0;
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSpotrf_bufferSize(handle,
                                                             CUBLAS_FILL_MODE_LOWER,
                                                             dimension,
                                                             factor.data(),
                                                             dimension,
                                                             &workspace_size));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDpotrf_bufferSize(handle,
                                                             CUBLAS_FILL_MODE_LOWER,
                                                             dimension,
                                                             factor.data(),
                                                             dimension,
                                                             &workspace_size));
    }
    detail::CudaBuffer workspace(static_cast<std::size_t>(workspace_size) * sizeof(Scalar));
    detail::CudaBuffer status(sizeof(int));
    if constexpr (std::is_same_v<Scalar, float>)
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnSpotrf(handle,
                                                  CUBLAS_FILL_MODE_LOWER,
                                                  dimension,
                                                  factor.data(),
                                                  dimension,
                                                  workspace.as<Scalar>(),
                                                  workspace_size,
                                                  status.as<int>()));
    }
    else
    {
        PLAMATRIX_CHECK_CUSOLVER(cusolverDnDpotrf(handle,
                                                  CUBLAS_FILL_MODE_LOWER,
                                                  dimension,
                                                  factor.data(),
                                                  dimension,
                                                  workspace.as<Scalar>(),
                                                  workspace_size,
                                                  status.as<int>()));
    }
    int host_status = 0;
    PLAMATRIX_CHECK_CUDA(cudaMemcpy(&host_status, status.as<int>(), sizeof(int), cudaMemcpyDeviceToHost));
    if (host_status != 0)
    {
        throw std::runtime_error(host_status < 0 ? "Cholesky: cuSOLVER rejected an argument"
                                                : "Cholesky: matrix is not positive definite");
    }
    return factor;
}

} // anonymous namespace

template <typename Scalar>
std::tuple<DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>>
qr(const DenseStorage<Scalar, Device::GPU>& A)
{
    return qrGpuImpl(A);
}

template <typename Scalar>
DenseStorage<Scalar, Device::GPU> eigh(const DenseStorage<Scalar, Device::GPU>& A)
{
    return eighGpuImpl(A);
}

template <typename Scalar>
std::tuple<DenseStorage<Scalar, Device::GPU>, DenseStorage<Scalar, Device::GPU>>
eighDecomposition(const DenseStorage<Scalar, Device::GPU>& input)
{
    return eighDecompositionGpuImpl(input);
}

template <typename Scalar>
DenseStorage<Scalar, Device::GPU> cholesky(const DenseStorage<Scalar, Device::GPU>& input)
{
    return choleskyGpuImpl(input);
}

// Explicit template instantiations for qr
#ifdef PLAMATRIX_USE_FLOAT
template std::tuple<DenseStorage<float, Device::GPU>, DenseStorage<float, Device::GPU>>
qr(const DenseStorage<float, Device::GPU>&);
#endif

#ifdef PLAMATRIX_USE_DOUBLE
template std::tuple<DenseStorage<double, Device::GPU>, DenseStorage<double, Device::GPU>>
qr(const DenseStorage<double, Device::GPU>&);
#endif

// Explicit template instantiations for eigh
#ifdef PLAMATRIX_USE_FLOAT
template DenseStorage<float, Device::GPU> eigh(const DenseStorage<float, Device::GPU>&);
template std::tuple<DenseStorage<float, Device::GPU>, DenseStorage<float, Device::GPU>>
eighDecomposition(const DenseStorage<float, Device::GPU>&);
template DenseStorage<float, Device::GPU> cholesky(const DenseStorage<float, Device::GPU>&);
#endif

#ifdef PLAMATRIX_USE_DOUBLE
template DenseStorage<double, Device::GPU> eigh(const DenseStorage<double, Device::GPU>&);
template std::tuple<DenseStorage<double, Device::GPU>, DenseStorage<double, Device::GPU>>
eighDecomposition(const DenseStorage<double, Device::GPU>&);
template DenseStorage<double, Device::GPU> cholesky(const DenseStorage<double, Device::GPU>&);
#endif

} // namespace plamatrix::internal
