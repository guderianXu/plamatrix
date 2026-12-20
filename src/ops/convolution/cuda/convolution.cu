#include "plamatrix/internal/ops/convolution.h"

#include <climits>
#include <algorithm>
#include <type_traits>

#include "plamatrix/internal/core/error_check.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/ops/gemm.h"

namespace plamatrix::internal::convolution
{
    using tensor::Storage;
    namespace
    {
        struct CudaState
        {
            cublasHandle_t handle = nullptr;
            int device = 0;
            CudaState()
            {
                PLAMATRIX_CHECK_CUDA(cudaGetDevice(&device));
                PLAMATRIX_CHECK_CUBLAS(cublasCreate(&handle));
                try { PLAMATRIX_CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH)); }
                catch (...) { static_cast<void>(cublasDestroy(handle)); throw; }
            }
            ~CudaState()
            {
                if (!handle) return;
                int previous = device;
                static_cast<void>(cudaGetDevice(&previous));
                static_cast<void>(cudaSetDevice(device));
                static_cast<void>(cublasDestroy(handle));
                if (previous != device) static_cast<void>(cudaSetDevice(previous));
            }
        };

        template <typename Scalar>
        __global__ void unfold(const Scalar* input, Scalar* patches, ConvParameters p)
        {
            const Index count = static_cast<Index>(p.tile) * p.inner;
            const Index plane = static_cast<Index>(p.ih) * p.iw;
            for (Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 index < count; index += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const Index k = index / p.tile;
                const Index position = p.start + index % p.tile;
                const Index c = k / (static_cast<Index>(p.kh) * p.kw);
                const Index ky = (k / p.kw) % p.kh, kx = k % p.kw;
                const Index iy = (position / p.ow) * p.sh + ky * p.dh - p.ph;
                const Index ix = (position % p.ow) * p.sw + kx * p.dw - p.pw;
                const Index channel = static_cast<Index>(p.batch) * p.ic + p.group * (p.ic / p.groups) + c;
                patches[index] = iy >= 0 && iy < p.ih && ix >= 0 && ix < p.iw
                    ? input[channel * plane + iy * p.iw + ix] : Scalar(0);
            }
        }

        template <typename Scalar>
        __global__ void store(const Scalar* product, const Scalar* bias, Scalar* output, ConvParameters p)
        {
            const Index plane = static_cast<Index>(p.oh) * p.ow;
            const Index columns = p.oc / p.groups;
            const Index count = static_cast<Index>(p.tile) * columns;
            const Index group_offset = (static_cast<Index>(p.batch) * p.oc + p.group * columns) * plane;
            for (Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
                 index < count; index += static_cast<Index>(gridDim.x) * blockDim.x)
            {
                const Index column = index / p.tile;
                const Index destination = group_offset + column * plane + p.start + index % p.tile;
                const Scalar value = p.pointwise ? output[destination] : product[index];
                output[destination] = p.has_bias ? value + bias[p.group * columns + column] : value;
            }
        }

        unsigned int blocks(Index count)
        {
            return static_cast<unsigned int>(std::min<Index>((count + 255) / 256, 65535));
        }

        template <typename Scalar>
        void compute(const Storage& input, const Storage& weight, const Storage* bias, Storage& output,
                     ConvParameters p, ConvWorkspace& workspace)
        {
            const auto columns = p.oc / p.groups;
            if (p.tile > INT_MAX || p.inner > INT_MAX || columns > INT_MAX)
                throw std::overflow_error("Conv2d CUDA GEMM dimensions exceed cuBLAS int range");
            PLAMATRIX_CHECK_CUDA(cudaSetDevice(static_cast<int>(input.context->execution->device().index)));
            auto stream = cuda::NativeAccess::stream(*input.context->execution);
            const auto* x = static_cast<const Scalar*>(input.pointer());
            const auto* w = static_cast<const Scalar*>(weight.pointer()) +
                            static_cast<Index>(p.group) * columns * p.inner;
            auto* y = static_cast<Scalar*>(output.pointer());
            auto* a = p.pointwise ? const_cast<Scalar*>(x) +
                (static_cast<Index>(p.batch) * p.ic + p.group * (p.ic / p.groups)) * p.ih * p.iw
                : static_cast<Scalar*>(workspace.patches->pointer());
            auto* c = p.pointwise ? y +
                (static_cast<Index>(p.batch) * p.oc + p.group * columns) * p.oh * p.ow
                : static_cast<Scalar*>(workspace.product->pointer());
            if (!p.pointwise)
            {
                unfold<<<blocks(static_cast<Index>(p.tile) * p.inner), 256, 0, stream>>>(x, a, p);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
            const Scalar alpha = Scalar(1), beta = Scalar(0);
            if (!workspace.backend_state) workspace.backend_state = std::make_shared<CudaState>();
            const auto handle = std::static_pointer_cast<CudaState>(workspace.backend_state)->handle;
            PLAMATRIX_CHECK_CUBLAS(cublasSetStream(handle, stream));
            if constexpr (std::is_same_v<Scalar, float>)
            {
                PLAMATRIX_CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    static_cast<int>(p.tile), static_cast<int>(columns), static_cast<int>(p.inner),
                    &alpha, a, static_cast<int>(p.tile), w, static_cast<int>(p.inner),
                    &beta, c, static_cast<int>(p.tile)));
            }
            else
            {
                PLAMATRIX_CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    static_cast<int>(p.tile), static_cast<int>(columns), static_cast<int>(p.inner),
                    &alpha, a, static_cast<int>(p.tile), w, static_cast<int>(p.inner),
                    &beta, c, static_cast<int>(p.tile)));
            }
            if (!p.pointwise || p.has_bias)
            {
                store<<<blocks(static_cast<Index>(p.tile) * columns), 256, 0, stream>>>(c,
                    bias ? static_cast<const Scalar*>(bias->pointer()) : x, y, p);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
            // Scratch can be reused/destroyed immediately, and no temporary input lifetime escapes.
            input.context->execution->synchronize();
        }
    }

    void convCuda(const Storage& input, const Storage& weight, const Storage* bias, Storage& output,
                  ConvParameters p, ConvWorkspace& workspace)
    {
#ifdef PLAMATRIX_USE_FLOAT
        if (input.dtype == kFloat32) return compute<float>(input, weight, bias, output, p, workspace);
#endif
#ifdef PLAMATRIX_USE_DOUBLE
        if (input.dtype == kFloat64) return compute<double>(input, weight, bias, output, p, workspace);
#endif
        throw std::invalid_argument("Conv2d CUDA dtype disabled");
    }
}
