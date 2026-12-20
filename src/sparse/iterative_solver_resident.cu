#include "plamatrix/internal/sparse/iterative_solver.h"

#include <cmath>
#include <limits>
#include <exception>
#include <type_traits>
#include "plamatrix/internal/cuda/handles.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"

#include "plamatrix/internal/core/allocator.h"
#include "plamatrix/internal/core/error_check.h"

namespace plamatrix::internal
{

namespace
{

constexpr int kResidentBlockSize = 256;

template <typename Scalar>
__global__ void residentSpmv(Index rows,
                             const Index* row_offsets,
                             const Index* columns,
                             const Scalar* values,
                             const Scalar* x,
                             Scalar* y)
{
    const Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows)
    {
        return;
    }
    Scalar sum = Scalar(0);
    for (Index position = row_offsets[row]; position < row_offsets[row + 1]; ++position)
    {
        sum += values[position] * x[columns[position]];
    }
    y[row] = sum;
}

template <typename Scalar>
__global__ void residentResidual(Index size, const Scalar* rhs, const Scalar* ax, Scalar* residual)
{
    const Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size)
    {
        residual[index] = rhs[index] - ax[index];
    }
}

constexpr int kCheckInterval = 8;

enum class Stop : int { Running, Converged, InvalidResidual, InvalidRho, InvalidCurvature };

template <typename Scalar> struct PcgState
{
    Scalar dot, alpha, beta;
    double rho;
    double history[kCheckInterval];
    int iterations;
    Stop stop;
};

template <typename Scalar>
__global__ void residentUpdate(Index size, const PcgState<Scalar>* state, const Scalar* direction,
                               const Scalar* matrix_direction, Scalar* solution, Scalar* residual)
{
    const Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size && state->stop == Stop::Running)
    {
        solution[index] += state->alpha * direction[index];
        residual[index] -= state->alpha * matrix_direction[index];
    }
}

template <typename Scalar>
__global__ void extractDiagonal(Index rows, const Index* offsets, const Index* columns,
                                 const Scalar* values, Scalar* diagonal)
{
    const Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    Scalar sum = 0;
    for (Index i = offsets[row]; i < offsets[row + 1]; ++i)
        if (columns[i] == row) sum += values[i];
    diagonal[row] = sum;
}

template <typename Scalar>
__global__ void residentJacobi(Index size, const Scalar* diagonal, const Scalar* residual, Scalar* transformed)
{
    const Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) transformed[i] = diagonal[i] != Scalar(0) ? residual[i] / diagonal[i] : Scalar(0);
}

template <typename Scalar>
__global__ void setRho(PcgState<Scalar>* state, bool initial)
{
    if (state->stop != Stop::Running) return;
    const double rho = state->dot;
    if (!isfinite(rho) || rho <= 0.0)
    {
        state->stop = Stop::InvalidRho;
        return;
    }
    state->beta = initial ? Scalar(0) : static_cast<Scalar>(rho / state->rho);
    if (!isfinite(state->beta)) state->stop = Stop::InvalidRho;
    state->rho = rho;
}

template <typename Scalar>
__global__ void setAlpha(PcgState<Scalar>* state)
{
    if (state->stop != Stop::Running) return;
    const double denominator = state->dot;
    if (!isfinite(denominator) || denominator <= 0.0)
    {
        state->stop = Stop::InvalidCurvature;
        return;
    }
    state->alpha = static_cast<Scalar>(state->rho / denominator);
    if (!isfinite(state->alpha)) state->stop = Stop::InvalidCurvature;
}

template <typename Scalar>
__global__ void recordStep(PcgState<Scalar>* state, int slot, double tolerance)
{
    if (state->stop != Stop::Running) return;
    const double norm = sqrt(static_cast<double>(state->dot));
    state->history[slot] = norm;
    ++state->iterations;
    if (!isfinite(norm)) state->stop = Stop::InvalidResidual;
    else if (norm <= tolerance) state->stop = Stop::Converged;
}

template <typename Scalar>
__global__ void residentDirection(Index size, const PcgState<Scalar>* state,
                                  const Scalar* transformed, Scalar* direction)
{
    const Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size && state->stop == Stop::Running)
        direction[i] = transformed[i] + state->beta * direction[i];
}

template <typename Scalar> class DeviceBuffer
{
public:
    explicit DeviceBuffer(std::size_t count)
        : _count(count)
        , _data(GpuAllocator<Scalar>::allocate(count))
    {
    }

    ~DeviceBuffer() noexcept
    {
        GpuAllocator<Scalar>::deallocateNoThrow(_data, _count);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    Scalar* data() noexcept { return _data; }

private:
    std::size_t _count;
    Scalar* _data;
};

inline int residentGrid(Index size)
{
    return static_cast<int>((size + kResidentBlockSize - 1) / kResidentBlockSize);
}

template <typename Scalar>
IterativeSolverReport solveResidentPcgCuda(const ResidentCsrMatrix<Scalar>& matrix,
                                            const ResidentVector<Scalar>& rhs,
                                            ResidentVector<Scalar>& solution,
                                            const SolveOptions& options,
                                            ExecutionContext& context)
{
    matrix.validateContext(context);
    rhs.validateContext(context);
    solution.validateContext(context);
    if (context.backend() != Backend::Cuda)
    {
        throw Error(ErrorCode::InvalidState, "CUDA resident PCG requires a CUDA context", context.backend());
    }
    if (matrix.rows() != matrix.cols() || rhs.size() != matrix.rows() || solution.size() != matrix.cols())
    {
        throw Error(ErrorCode::InvalidArgument,
                    "Resident PCG requires a square CSR matrix and matching vectors",
                    context.backend());
    }
    if (options.maxIterations < 0 || !std::isfinite(options.relativeTolerance) ||
        options.relativeTolerance < 0.0 || options.relativeTolerance > 1.0 ||
        !std::isfinite(options.absoluteTolerance) || options.absoluteTolerance < 0.0)
    {
        throw Error(ErrorCode::InvalidArgument, "Resident PCG options are invalid", context.backend());
    }
    if (matrix.rows() > static_cast<Index>(std::numeric_limits<int>::max()))
    {
        throw Error(ErrorCode::InvalidArgument, "Resident PCG size exceeds cuBLAS integer range", context.backend());
    }

    try
    {
        const Index size = matrix.rows();
        IterativeSolverReport report;
        if (size == 0)
        {
            report.converged = true;
            report.diagnostics.deterministic = options.deterministic;
            return report;
        }

        cuda::DeviceGuard guard(static_cast<int>(context.device().index));
        const auto stream = cuda::NativeAccess::stream(context);
        cuda::Handles lease(cuda::BlasMode::Device);
        const auto handle = lease.blas(stream);
        const auto n = static_cast<int>(size);
        const int grid = residentGrid(size);
        DeviceBuffer<Scalar> residual(size), direction(size), matrix_direction(size);
        DeviceBuffer<Scalar> diagonal(options.useJacobiPreconditioner ? size : 0);
        DeviceBuffer<Scalar> transformed(options.useJacobiPreconditioner ? size : 0);
        DeviceBuffer<PcgState<Scalar>> control(1);
        auto* state = control.data();
        PcgState<Scalar> host{};
        // On failure the allocator must not recycle work buffers still used by this stream.
        struct Drain
        {
            cudaStream_t stream;
            int exceptions = std::uncaught_exceptions();
            ~Drain() noexcept
            {
                if (std::uncaught_exceptions() > exceptions) static_cast<void>(cudaStreamSynchronize(stream));
            }
        } drain{stream};

        const auto dot = [&](const Scalar* left, const Scalar* right)
        {
            if constexpr (std::is_same_v<Scalar, float>)
                PLAMATRIX_CHECK_CUBLAS(cublasSdot(handle, n, left, 1, right, 1, &state->dot));
            else
                PLAMATRIX_CHECK_CUBLAS(cublasDdot(handle, n, left, 1, right, 1, &state->dot));
        };
        const auto multiply = [&](const Scalar* x)
        {
            residentSpmv<<<grid, kResidentBlockSize, 0, stream>>>(
                size, matrix.rowOffsets(), matrix.colIndices(), matrix.values(), x, matrix_direction.data());
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        };
        const auto readState = [&]
        {
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(&host, state, sizeof(host), cudaMemcpyDeviceToHost, stream));
            PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(stream));
            ++report.diagnostics.commandSubmissions;
        };
        report.diagnostics.deterministic = options.deterministic;
        PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(state, 0, sizeof(host), stream));
        multiply(solution.data());
        residentResidual<<<grid, kResidentBlockSize, 0, stream>>>(
            size, rhs.data(), matrix_direction.data(), residual.data());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        dot(residual.data(), residual.data());
        readState();
        report.initialResidual = std::sqrt(static_cast<double>(host.dot));
        if (!std::isfinite(report.initialResidual))
            throw Error(ErrorCode::NumericalFailure, "Resident PCG has a nonfinite initial residual", context.backend());
        report.finalResidual = report.initialResidual;
        if (options.recordResidualHistory) report.residualHistory.push_back(report.initialResidual);
        const double tolerance = std::max(options.absoluteTolerance, options.relativeTolerance * report.initialResidual);
        if (report.initialResidual <= tolerance)
        {
            report.converged = true;
            return report;
        }

        // Without Jacobi, the previous residual dot product is already rho.
        const auto* z = options.useJacobiPreconditioner ? transformed.data() : residual.data();
        while (report.iterations < options.maxIterations)
        {
            if (options.cancellation && options.cancellation->isCancellationRequested())
                throw Error(ErrorCode::InvalidState, "Resident PCG was cancelled", context.backend());
            // A one-step first batch avoids speculative work for diagonal systems.
            const int interval = options.cancellation || !report.iterations ? 1 : kCheckInterval;
            const int count = std::min(interval, options.maxIterations - report.iterations);
            for (int slot = 0; slot < count; ++slot)
            {
                const bool first = report.iterations == 0 && slot == 0;
                if (options.useJacobiPreconditioner)
                {
                    if (first)
                    {
                        extractDiagonal<<<grid, kResidentBlockSize, 0, stream>>>(
                            size, matrix.rowOffsets(), matrix.colIndices(), matrix.values(), diagonal.data());
                        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                    }
                    residentJacobi<<<grid, kResidentBlockSize, 0, stream>>>(
                        size, diagonal.data(), residual.data(), transformed.data());
                    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                    dot(residual.data(), z);
                }
                setRho<<<1, 1, 0, stream>>>(state, first);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                if (first)
                    PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(direction.data(), z, size * sizeof(Scalar),
                                                        cudaMemcpyDeviceToDevice, stream));
                else
                {
                    residentDirection<<<grid, kResidentBlockSize, 0, stream>>>(size, state, z, direction.data());
                    PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                }
                multiply(direction.data());
                dot(direction.data(), matrix_direction.data());
                setAlpha<<<1, 1, 0, stream>>>(state);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                residentUpdate<<<grid, kResidentBlockSize, 0, stream>>>(
                    size, state, direction.data(), matrix_direction.data(), solution.data(), residual.data());
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                dot(residual.data(), residual.data());
                recordStep<<<1, 1, 0, stream>>>(state, slot, tolerance);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
            readState();
            if (host.stop == Stop::InvalidRho)
                throw Error(ErrorCode::NumericalFailure, "Resident PCG preconditioned residual is not positive", context.backend());
            if (host.stop == Stop::InvalidCurvature)
                throw Error(ErrorCode::NumericalFailure, "Resident PCG matrix is not numerically SPD", context.backend());
            if (host.stop == Stop::InvalidResidual)
                throw Error(ErrorCode::NumericalFailure, "Resident PCG residual is not finite", context.backend());
            const int completed = host.iterations - report.iterations;
            if (options.recordResidualHistory)
                report.residualHistory.insert(report.residualHistory.end(), host.history, host.history + completed);
            report.iterations = host.iterations;
            report.finalResidual = host.history[completed - 1];
            if (host.stop == Stop::Converged)
            {
                report.converged = true;
                break;
            }
        }
        if (!report.converged && options.requireConvergence)
        {
            throw Error(ErrorCode::NumericalFailure, "Resident PCG did not converge", context.backend());
        }
        return report;
    }
    catch (const Error&)
    {
        throw;
    }
    catch (const std::exception& error)
    {
        throw Error(ErrorCode::BackendFailure, error.what(), context.backend());
    }
}

} // namespace

namespace resident_solver_detail
{

template <typename Scalar>
IterativeSolverReport pcgCudaResident(const ResidentCsrMatrix<Scalar>& matrix,
                                      const ResidentVector<Scalar>& rhs,
                                      ResidentVector<Scalar>& solution,
                                      const SolveOptions& options,
                                      ExecutionContext& context)
{
    return solveResidentPcgCuda(matrix, rhs, solution, options, context);
}

#ifdef PLAMATRIX_USE_FLOAT
template IterativeSolverReport pcgCudaResident<float>(const ResidentCsrMatrix<float>&,
                                                       const ResidentVector<float>&,
                                                       ResidentVector<float>&,
                                                       const SolveOptions&,
                                                       ExecutionContext&);
#endif

#ifdef PLAMATRIX_USE_DOUBLE
template IterativeSolverReport pcgCudaResident<double>(const ResidentCsrMatrix<double>&,
                                                        const ResidentVector<double>&,
                                                        ResidentVector<double>&,
                                                        const SolveOptions&,
                                                        ExecutionContext&);
#endif

} // namespace resident_solver_detail

} // namespace plamatrix::internal
