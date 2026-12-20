#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/handles.h"
#include <algorithm>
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
        void solve(cudaStream_t stream, Tensor& a, Tensor& b, Tensor& info, int n, int nrhs)
        {
            cuda::Handles lease;
            const auto blas = lease.blas(stream);
            auto* data = a.data_ptr<T>();
            auto* rhs = b.data_ptr<T>();
            auto* status = info.data_ptr<std::int32_t>();
            const bool small = n <= 64;
            const auto solver = small ? nullptr : lease.solver(stream);
            Tensor workspace;
            if (!small)
            {
                int size = 0;
                if constexpr (std::is_same_v<T, float>)
                    PLAMATRIX_CHECK_CUSOLVER(cusolverDnSgetrf_bufferSize(solver, n, n, data, n, &size));
                else
                    PLAMATRIX_CHECK_CUSOLVER(cusolverDnDgetrf_bufferSize(solver, n, n, data, n, &size));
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
                        PLAMATRIX_CHECK_CUBLAS(cublasSgetrfBatched(blas, n, matrices, n, pivot,
                                                                   status + start, count));
                    else
                        PLAMATRIX_CHECK_CUBLAS(cublasDgetrfBatched(blas, n, matrices, n, pivot,
                                                                   status + start, count));
                }
                else
                {
                    auto* scratch = workspace.data_ptr<T>();
                    for (Index i = 0; i < count; ++i)
                    {
                        auto* matrix = first + i * n * n;
                        if constexpr (std::is_same_v<T, float>)
                            PLAMATRIX_CHECK_CUSOLVER(cusolverDnSgetrf(solver, n, n, matrix, n, scratch,
                                                                     pivot + i * n, status + start + i));
                        else
                            PLAMATRIX_CHECK_CUSOLVER(cusolverDnDgetrf(solver, n, n, matrix, n, scratch,
                                                                     pivot + i * n, status + start + i));
                    }
                }
                if (!nrhs) continue;
                // Both LU routines produce one-based pivots. Use a single batched solve
                // to avoid the CUDA 13.1 getrs TRSM barrier issue with narrow RHS.
                int invalid = 0;
                if constexpr (std::is_same_v<T, float>)
                    PLAMATRIX_CHECK_CUBLAS(cublasSgetrsBatched(blas, CUBLAS_OP_N, n, nrhs,
                                                               matrices, n, pivot, columns, n, &invalid, count));
                else
                    PLAMATRIX_CHECK_CUBLAS(cublasDgetrsBatched(blas, CUBLAS_OP_N, n, nrhs,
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
        auto lock = context.acquire();
        ::plamatrix::internal::cuda::DeviceGuard device_guard(device);
        const auto stream = cuda::NativeAccess::stream(*context.execution);
        const int n = static_cast<int>(a.size(-1)), nrhs = static_cast<int>(rhs);
        if (a.dtype() == kFloat32)
            solve<float>(stream, a, b, info, n, nrhs);
        else
            solve<double>(stream, a, b, info, n, nrhs);
    }
}
