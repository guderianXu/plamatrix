#include <algorithm>
#include <memory>
#include <type_traits>

#include <cublas_v2.h>
#include <cusolverDn.h>

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        // Kept separate from default-stream Matrix handles. Rebind the Tensor
        // stream on every call, including after a context has been recreated.
        struct Handles
        {
            int device = -1;
            cublasHandle_t blas = nullptr;
            cusolverDnHandle_t solver = nullptr;

            explicit Handles(int index) : device(index) {}
            ~Handles() noexcept
            {
                int previous = device;
                static_cast<void>(cudaGetDevice(&previous));
                static_cast<void>(cudaSetDevice(device));
                if (blas) static_cast<void>(cublasDestroy(blas));
                if (solver) static_cast<void>(cusolverDnDestroy(solver));
                if (previous != device) static_cast<void>(cudaSetDevice(previous));
            }
        };

        template <typename T>
        __global__ void matrixPointers(T** matrices, T** columns, T* a, T* b, Index n, Index nrhs, int count)
        {
            for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                 i += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                matrices[i] = a + i * n * n;
                if (nrhs) columns[i] = b + i * n * nrhs;
            }
        }

        template <typename T>
        void solve(Handles& handles, cudaStream_t stream, Tensor& a, Tensor& b, Tensor& info, int n, int nrhs)
        {
            if (!handles.blas) PLAMATRIX_CHECK_CUBLAS(cublasCreate(&handles.blas));
            PLAMATRIX_CHECK_CUBLAS(cublasSetStream(handles.blas, stream));
            auto* data = a.data_ptr<T>();
            auto* rhs = b.data_ptr<T>();
            auto* status = info.data_ptr<std::int32_t>();
            const bool small = n <= 64;
            Tensor workspace;
            if (!small)
            {
                if (!handles.solver) PLAMATRIX_CHECK_CUSOLVER(cusolverDnCreate(&handles.solver));
                PLAMATRIX_CHECK_CUSOLVER(cusolverDnSetStream(handles.solver, stream));
                int size = 0;
                if constexpr (std::is_same_v<T, float>)
                    PLAMATRIX_CHECK_CUSOLVER(cusolverDnSgetrf_bufferSize(handles.solver, n, n, data, n, &size));
                else
                    PLAMATRIX_CHECK_CUSOLVER(cusolverDnDgetrf_bufferSize(handles.solver, n, n, data, n, &size));
                if (size < 0) throw std::overflow_error("solve_ex: invalid cuSOLVER workspace size");
                workspace = empty({size}, a.options());
            }

            // Bound pointer/pivot storage and keep the library batch count representable.
            const Index capacity = std::min<Index>(info.numel(), 65535);
            auto pivots = empty({capacity, n}, info.options());
            auto* pivot = pivots.data_ptr<std::int32_t>();
            static_assert(sizeof(T*) == sizeof(Index));
            auto pointers = empty({2, capacity}, info.options().dtype(kInt64));
            auto** matrices = reinterpret_cast<T**>(pointers.data_ptr<Index>());
            auto** columns = matrices + capacity;
            for (Index start = 0; start < info.numel(); start += capacity)
            {
                const int count = static_cast<int>(std::min(capacity, info.numel() - start));
                const auto blocks = static_cast<unsigned>((count + 255) / 256);
                auto* first = data + start * n * n;
                auto* values = nrhs ? rhs + start * n * nrhs : nullptr;
                matrixPointers<<<blocks, 256, 0, stream>>>(matrices, columns, first, values, n, nrhs, count);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                if (small)
                {
                    if constexpr (std::is_same_v<T, float>)
                        PLAMATRIX_CHECK_CUBLAS(cublasSgetrfBatched(handles.blas, n, matrices, n, pivot,
                                                                   status + start, count));
                    else
                        PLAMATRIX_CHECK_CUBLAS(cublasDgetrfBatched(handles.blas, n, matrices, n, pivot,
                                                                   status + start, count));
                }
                else
                {
                    auto* scratch = workspace.data_ptr<T>();
                    for (Index i = 0; i < count; ++i)
                    {
                        auto* matrix = first + i * n * n;
                        if constexpr (std::is_same_v<T, float>)
                            PLAMATRIX_CHECK_CUSOLVER(cusolverDnSgetrf(handles.solver, n, n, matrix, n, scratch,
                                                                     pivot + i * n, status + start + i));
                        else
                            PLAMATRIX_CHECK_CUSOLVER(cusolverDnDgetrf(handles.solver, n, n, matrix, n, scratch,
                                                                     pivot + i * n, status + start + i));
                    }
                }
                if (!nrhs) continue;
                // Both LU routines produce one-based pivots. Use a single batched solve
                // to avoid the CUDA 13.1 getrs TRSM barrier issue with narrow RHS.
                int invalid = 0;
                if constexpr (std::is_same_v<T, float>)
                    PLAMATRIX_CHECK_CUBLAS(cublasSgetrsBatched(handles.blas, CUBLAS_OP_N, n, nrhs,
                                                               matrices, n, pivot, columns, n, &invalid, count));
                else
                    PLAMATRIX_CHECK_CUBLAS(cublasDgetrsBatched(handles.blas, CUBLAS_OP_N, n, nrhs,
                                                               matrices, n, pivot, columns, n, &invalid, count));
                if (invalid) throw std::runtime_error("solve_ex: cuBLAS getrs rejected a parameter");
            }
            PLAMATRIX_CHECK_CUDA(cudaStreamSynchronize(stream));
        }
    }

    void solveCuda(Tensor& a, Tensor& b, Tensor& info, Index rhs)
    {
        const auto device = a.device().index();
        auto& context = *tensor::Access::storage(a).context;
        std::lock_guard<std::recursive_mutex> lock(context.mutex);
        PLAMATRIX_CHECK_CUDA(cudaSetDevice(device));
        const auto stream = cuda::NativeAccess::stream(*context.execution);
        static thread_local std::unique_ptr<Handles> handles;
        if (!handles || handles->device != device) handles = std::make_unique<Handles>(device);
        const int n = static_cast<int>(a.size(-1)), nrhs = static_cast<int>(rhs);
        if (a.dtype() == kFloat32)
            solve<float>(*handles, stream, a, b, info, n, nrhs);
        else
            solve<double>(*handles, stream, a, b, info, n, nrhs);
    }
}
