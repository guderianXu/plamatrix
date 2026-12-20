#include "plamatrix/internal/cuda/handles.h"
#include "plamatrix/internal/dense/auto_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "backend_context.h"
#include "gpu_storage.h"

#ifdef PLAMATRIX_WITH_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "plamatrix/internal/dense/dense_ops.h"
#include "plamatrix/internal/dense/dense_storage.h"
#include "plamatrix/internal/dense/elementwise.h"
#include "plamatrix/internal/ops/gemm.h"
#include "plamatrix/internal/ops/reduction.h"
#endif

#ifdef PLAMATRIX_WITH_OPENCL
#include "opencl_ops.h"
#endif
#ifdef PLAMATRIX_WITH_VULKAN
#include "vulkan_ops.h"
#endif

namespace plamatrix::internal::detail
{
#ifdef PLAMATRIX_WITH_CUDA
    namespace
    {
        template <typename Scalar>
        Scalar cudaDot(const DenseStorage<Scalar, Device::GPU>& left, const DenseStorage<Scalar, Device::GPU>& right)
        {
            if (left.size() != right.size())
                throw Error(ErrorCode::InvalidArgument, "CUDA dense dot requires operands of equal size");
            if (left.size() > static_cast<Index>(std::numeric_limits<int>::max()))
                throw Error(ErrorCode::InvalidArgument, "CUDA dense dot size exceeds the cuBLAS int range");
            Scalar result{};
            cuda::Handles lease;
            const auto handle = lease.blas(nullptr);
            if constexpr (std::is_same_v<Scalar, float>)
                PLAMATRIX_CHECK_CUBLAS(
                    cublasSdot(handle, static_cast<int>(left.size()), left.data(), 1, right.data(), 1, &result));
            else
                PLAMATRIX_CHECK_CUBLAS(
                    cublasDdot(handle, static_cast<int>(left.size()), left.data(), 1, right.data(), 1, &result));
            return result;
        }
    } // namespace
#endif

    template <typename Scalar>
    std::shared_ptr<GpuStorage<Scalar>> uploadGpu(Backend backend, const Scalar* source, Index rows, Index columns)
    {
        if (!backendAvailable<Scalar>(backend))
        {
            unavailable(backend);
        }
        if (backend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            auto host = DenseStorage<Scalar, Device::CPU>::uninitialized(rows, columns);
            std::memcpy(host.data(), source, static_cast<std::size_t>(rows * columns) * sizeof(Scalar));
            return std::make_shared<GpuStorage<Scalar>>(host.toGpu());
#endif
        }
        const auto context = sharedContext(backend);
        ResidentMatrix<Scalar> result(rows, columns, context);
        result.copyFromHost(source, static_cast<std::size_t>(rows * columns));
        return std::make_shared<GpuStorage<Scalar>>(backend, std::move(result));
    }

    template <typename Scalar> void downloadGpu(const GpuStorage<Scalar>& source, Scalar* destination)
    {
        if (source.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            auto host = source.cudaMatrix->toCpu();
            std::memcpy(destination, host.data(), static_cast<std::size_t>(host.size()) * sizeof(Scalar));
            return;
#endif
        }
        source.portableMatrix->copyToHost(destination, source.portableMatrix->size());
    }

    template <typename Scalar>
    std::shared_ptr<GpuStorage<Scalar>> multiplyGpu(const GpuStorage<Scalar>& left, const GpuStorage<Scalar>& right)
    {
        if (left.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            return std::make_shared<GpuStorage<Scalar>>(gemm(*left.cudaMatrix, *right.cudaMatrix));
#endif
        }
#ifdef PLAMATRIX_WITH_OPENCL
        if (left.selectedBackend == Backend::OpenCl)
        {
            auto& left_matrix = *left.portableMatrix;
            auto& right_matrix = *right.portableMatrix;
            auto& program = openClProgram<Scalar>(left_matrix.context());
            ResidentMatrix<Scalar> output(left_matrix.rows(), right_matrix.cols(), left_matrix.contextOwner());
            constexpr std::size_t tile_size = 16;
            constexpr std::size_t tile_threads = tile_size * tile_size;
            const bool tiled = program.supportsTiledGemm() && left_matrix.rows() >= tile_size &&
                               right_matrix.cols() >= tile_size && left_matrix.cols() >= tile_size;
            cl_kernel kernel = program.kernel(tiled ? "gemm_tiled_op" : "gemm_naive_op");
            try
            {
                const cl_mem left_buffer = opencl::NativeAccess::buffer(left_matrix);
                const cl_mem right_buffer = opencl::NativeAccess::buffer(right_matrix);
                const cl_mem output_buffer = opencl::NativeAccess::buffer(output);
                const cl_ulong rows = static_cast<cl_ulong>(left_matrix.rows());
                const cl_ulong columns = static_cast<cl_ulong>(right_matrix.cols());
                const cl_ulong inner = static_cast<cl_ulong>(left_matrix.cols());
                setOpenClArg(kernel, 0, left_buffer);
                setOpenClArg(kernel, 1, right_buffer);
                setOpenClArg(kernel, 2, output_buffer);
                setOpenClArg(kernel, 3, rows);
                setOpenClArg(kernel, 4, columns);
                setOpenClArg(kernel, 5, inner);
                const std::size_t tile_rows =
                    (static_cast<std::size_t>(left_matrix.rows()) + tile_size - 1) / tile_size;
                const std::size_t tile_columns =
                    (static_cast<std::size_t>(right_matrix.cols()) + tile_size - 1) / tile_size;
                const std::size_t global = tiled ? tile_rows * tile_columns * tile_threads : output.size();
                const std::size_t local = tile_threads;
                checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(left_matrix.context()),
                                                   kernel,
                                                   1,
                                                   nullptr,
                                                   &global,
                                                   tiled ? &local : nullptr,
                                                   0,
                                                   nullptr,
                                                   nullptr),
                            "clEnqueueNDRangeKernel");
                checkOpenCl(clFinish(opencl::NativeAccess::queue(left_matrix.context())), "clFinish");
                clReleaseKernel(kernel);
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
            return std::make_shared<GpuStorage<Scalar>>(Backend::OpenCl, std::move(output));
        }
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
        {
            if (left.selectedBackend == Backend::Vulkan)
            {
                auto& left_matrix = *left.portableMatrix;
                auto& right_matrix = *right.portableMatrix;
                auto& runtime = vulkan::NativeAccess::runtime(left_matrix.context());
                ResidentMatrix<Scalar> output(left_matrix.rows(), right_matrix.cols(), left_matrix.contextOwner());
                const bool tiled = supportsTiledVulkanGemm(runtime);
                auto& pipeline = tiled ? vulkanDenseTiledGemmPipeline(runtime) : vulkanDenseNaiveGemmPipeline(runtime);
                VulkanGemmParameters parameters{
                    checkedU32(left_matrix.rows()), checkedU32(right_matrix.cols()), checkedU32(left_matrix.cols())};
                vulkan::CommandContext commands(runtime);
                commands.begin();
                constexpr std::size_t tile_size = 16;
                const std::size_t tile_rows =
                    (static_cast<std::size_t>(left_matrix.rows()) + tile_size - 1) / tile_size;
                const std::size_t tile_columns =
                    (static_cast<std::size_t>(right_matrix.cols()) + tile_size - 1) / tile_size;
                const std::size_t scalar_groups = (output.size() + 63) / 64;
                commands.dispatch(pipeline,
                                  {vulkan::NativeAccess::buffer(left_matrix),
                                   vulkan::NativeAccess::buffer(right_matrix),
                                   vulkan::NativeAccess::buffer(output)},
                                  tiled ? tile_rows * tile_columns : scalar_groups,
                                  &parameters,
                                  sizeof(parameters));
                commands.submitAndWait();
                return std::make_shared<GpuStorage<Scalar>>(Backend::Vulkan, std::move(output));
            }
        }
#endif
        unavailable(left.selectedBackend);
    }

    template <typename Scalar>
    std::shared_ptr<GpuStorage<Scalar>>
    binaryGpu(const GpuStorage<Scalar>& left, const GpuStorage<Scalar>& right, std::uint32_t operation)
    {
        if (left.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            if (operation == 0)
                return std::make_shared<GpuStorage<Scalar>>(add(*left.cudaMatrix, *right.cudaMatrix));
            if (operation == 1)
                return std::make_shared<GpuStorage<Scalar>>(sub(*left.cudaMatrix, *right.cudaMatrix));
            return std::make_shared<GpuStorage<Scalar>>(hadamardMultiply(*left.cudaMatrix, *right.cudaMatrix, nullptr));
#endif
        }
#ifdef PLAMATRIX_WITH_OPENCL
        if (left.selectedBackend == Backend::OpenCl)
            return openClBinary(left, right, operation);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
        {
            if (left.selectedBackend == Backend::Vulkan)
                return vulkanElementwise(left, &right, operation, Scalar{});
        }
#endif
        unavailable(left.selectedBackend);
    }

    template <typename Scalar>
    std::shared_ptr<GpuStorage<Scalar>> scaleGpu(const GpuStorage<Scalar>& input, Scalar value)
    {
        if (input.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            return std::make_shared<GpuStorage<Scalar>>(scalarMultiply(*input.cudaMatrix, value, nullptr));
#endif
        }
#ifdef PLAMATRIX_WITH_OPENCL
        if (input.selectedBackend == Backend::OpenCl)
        {
            auto& matrix = *input.portableMatrix;
            auto& program = openClProgram<Scalar>(matrix.context());
            ResidentMatrix<Scalar> output(matrix.rows(), matrix.cols(), matrix.contextOwner());
            cl_kernel kernel = program.kernel("scale_op");
            try
            {
                const cl_mem input_buffer = opencl::NativeAccess::buffer(matrix);
                const cl_mem output_buffer = opencl::NativeAccess::buffer(output);
                const cl_ulong count = static_cast<cl_ulong>(matrix.size());
                setOpenClArg(kernel, 0, input_buffer);
                setOpenClArg(kernel, 1, output_buffer);
                setOpenClArg(kernel, 2, value);
                setOpenClArg(kernel, 3, count);
                const std::size_t global = matrix.size();
                checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(matrix.context()),
                                                   kernel,
                                                   1,
                                                   nullptr,
                                                   &global,
                                                   nullptr,
                                                   0,
                                                   nullptr,
                                                   nullptr),
                            "clEnqueueNDRangeKernel");
                checkOpenCl(clFinish(opencl::NativeAccess::queue(matrix.context())), "clFinish");
                clReleaseKernel(kernel);
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
            return std::make_shared<GpuStorage<Scalar>>(Backend::OpenCl, std::move(output));
        }
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
        {
            if (input.selectedBackend == Backend::Vulkan)
                return vulkanElementwise(input, static_cast<const GpuStorage<Scalar>*>(nullptr), 3, value);
        }
#endif
        unavailable(input.selectedBackend);
    }

    template <typename Scalar> std::shared_ptr<GpuStorage<Scalar>> transposeGpu(const GpuStorage<Scalar>& input)
    {
        if (input.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            return std::make_shared<GpuStorage<Scalar>>(input.cudaMatrix->transpose());
#endif
        }
#ifdef PLAMATRIX_WITH_OPENCL
        if (input.selectedBackend == Backend::OpenCl)
        {
            auto& matrix = *input.portableMatrix;
            auto& program = openClProgram<Scalar>(matrix.context());
            ResidentMatrix<Scalar> output(matrix.cols(), matrix.rows(), matrix.contextOwner());
            cl_kernel kernel = program.kernel("transpose_op");
            try
            {
                const cl_mem input_buffer = opencl::NativeAccess::buffer(matrix);
                const cl_mem output_buffer = opencl::NativeAccess::buffer(output);
                const cl_ulong rows = static_cast<cl_ulong>(matrix.rows());
                const cl_ulong columns = static_cast<cl_ulong>(matrix.cols());
                setOpenClArg(kernel, 0, input_buffer);
                setOpenClArg(kernel, 1, output_buffer);
                setOpenClArg(kernel, 2, rows);
                setOpenClArg(kernel, 3, columns);
                const std::size_t global = matrix.size();
                checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(matrix.context()),
                                                   kernel,
                                                   1,
                                                   nullptr,
                                                   &global,
                                                   nullptr,
                                                   0,
                                                   nullptr,
                                                   nullptr),
                            "clEnqueueNDRangeKernel");
                checkOpenCl(clFinish(opencl::NativeAccess::queue(matrix.context())), "clFinish");
                clReleaseKernel(kernel);
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
            return std::make_shared<GpuStorage<Scalar>>(Backend::OpenCl, std::move(output));
        }
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
        {
            if (input.selectedBackend == Backend::Vulkan)
            {
                auto& matrix = *input.portableMatrix;
                auto& runtime = vulkan::NativeAccess::runtime(matrix.context());
                ResidentMatrix<Scalar> output(matrix.cols(), matrix.rows(), matrix.contextOwner());
                auto& pipeline = vulkanDenseTransposePipeline(runtime);
                VulkanTransposeParameters parameters{checkedU32(matrix.rows()), checkedU32(matrix.cols())};
                vulkan::CommandContext commands(runtime);
                commands.begin();
                commands.dispatch(pipeline,
                                  {vulkan::NativeAccess::buffer(matrix), vulkan::NativeAccess::buffer(output)},
                                  (matrix.size() + 255) / 256,
                                  &parameters,
                                  sizeof(parameters));
                commands.submitAndWait();
                return std::make_shared<GpuStorage<Scalar>>(Backend::Vulkan, std::move(output));
            }
        }
#endif
        unavailable(input.selectedBackend);
    }

    template <typename Scalar> Scalar sumGpu(const GpuStorage<Scalar>& input)
    {
        if (input.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            auto output = internal::sum(*input.cudaMatrix, ReductionAxis::All).toCpu();
            return output(0, 0);
#endif
        }
#ifdef PLAMATRIX_WITH_OPENCL
        if (input.selectedBackend == Backend::OpenCl)
            return openClReduction(input, static_cast<const GpuStorage<Scalar>*>(nullptr));
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
            if (input.selectedBackend == Backend::Vulkan)
                return vulkanReduction(input, nullptr);
#endif
        unavailable(input.selectedBackend);
    }

    template <typename Scalar> Scalar dotGpu(const GpuStorage<Scalar>& left, const GpuStorage<Scalar>& right)
    {
        if (left.selectedBackend != right.selectedBackend)
            throw Error(ErrorCode::InvalidArgument, "dense GPU dot requires operands on the same backend");
        if (left.selectedBackend == Backend::Cuda)
        {
#ifdef PLAMATRIX_WITH_CUDA
            return cudaDot(*left.cudaMatrix, *right.cudaMatrix);
#endif
        }
#ifdef PLAMATRIX_WITH_OPENCL
        if (left.selectedBackend == Backend::OpenCl)
            return openClReduction(left, &right);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
            if (left.selectedBackend == Backend::Vulkan)
                return vulkanReduction(left, &right);
#endif
        unavailable(left.selectedBackend);
    }

    template <typename Scalar>
    GpuQrResult<Scalar> qrGpu(Backend backend, const Scalar* input, Index rows, Index columns)
    {
        if (!backendAvailable<Scalar>(backend))
            unavailable(backend);
#ifdef PLAMATRIX_WITH_OPENCL
        if (backend == Backend::OpenCl)
            return openClQr(input, rows, columns);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
            if (backend == Backend::Vulkan)
                return vulkanQr(input, rows, columns);
#endif
        throw Error(ErrorCode::UnsupportedOperation, "QR is unavailable on the selected GPU backend", backend);
    }

    template <typename Scalar>
    GpuSvdResult<Scalar> svdGpu(Backend backend, const Scalar* input, Index rows, Index columns)
    {
        if (!backendAvailable<Scalar>(backend))
            unavailable(backend);
#ifdef PLAMATRIX_WITH_OPENCL
        if (backend == Backend::OpenCl)
            return openClSvd(input, rows, columns);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
            if (backend == Backend::Vulkan)
                return vulkanSvd(input, rows, columns);
#endif
        throw Error(ErrorCode::UnsupportedOperation, "SVD is unavailable on the selected GPU backend", backend);
    }

    template <typename Scalar>
    GpuSelfAdjointEigenResult<Scalar> selfAdjointEigenGpu(Backend backend, const Scalar* input, Index size)
    {
        if (!backendAvailable<Scalar>(backend))
            unavailable(backend);
#ifdef PLAMATRIX_WITH_OPENCL
        if (backend == Backend::OpenCl)
            return openClSelfAdjointEigen(input, size);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
        if constexpr (std::is_same_v<Scalar, float>)
            if (backend == Backend::Vulkan)
                return vulkanSelfAdjointEigen(input, size);
#endif
        throw Error(ErrorCode::UnsupportedOperation,
                    "Self-adjoint eigendecomposition is unavailable on the selected GPU backend",
                    backend);
    }

#define PLAMATRIX_DEFINE_AUTO_GPU_OPS(ScalarType)                                                                      \
    bool GpuOps<ScalarType>::available(Backend backend) noexcept                                                       \
    {                                                                                                                  \
        return backendAvailable<ScalarType>(backend);                                                                  \
    }                                                                                                                  \
    Backend GpuOps<ScalarType>::backend(const GpuStorage<ScalarType>& storage) noexcept                                \
    {                                                                                                                  \
        return storage.selectedBackend;                                                                                \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::upload(                                                \
        Backend backend, const ScalarType* source, Index rows, Index columns)                                          \
    {                                                                                                                  \
        return uploadGpu(backend, source, rows, columns);                                                              \
    }                                                                                                                  \
    void GpuOps<ScalarType>::download(const GpuStorage<ScalarType>& source, ScalarType* destination)                   \
    {                                                                                                                  \
        downloadGpu(source, destination);                                                                              \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::multiply(const GpuStorage<ScalarType>& left,           \
                                                                         const GpuStorage<ScalarType>& right)          \
    {                                                                                                                  \
        return multiplyGpu(left, right);                                                                               \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::add(const GpuStorage<ScalarType>& left,                \
                                                                    const GpuStorage<ScalarType>& right)               \
    {                                                                                                                  \
        return binaryGpu(left, right, 0);                                                                              \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::subtract(const GpuStorage<ScalarType>& left,           \
                                                                         const GpuStorage<ScalarType>& right)          \
    {                                                                                                                  \
        return binaryGpu(left, right, 1);                                                                              \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::scale(const GpuStorage<ScalarType>& input,             \
                                                                      ScalarType value)                                \
    {                                                                                                                  \
        return scaleGpu(input, value);                                                                                 \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::cwiseProduct(const GpuStorage<ScalarType>& left,       \
                                                                             const GpuStorage<ScalarType>& right)      \
    {                                                                                                                  \
        return binaryGpu(left, right, 2);                                                                              \
    }                                                                                                                  \
    std::shared_ptr<GpuStorage<ScalarType>> GpuOps<ScalarType>::transpose(const GpuStorage<ScalarType>& input)         \
    {                                                                                                                  \
        return transposeGpu(input);                                                                                    \
    }                                                                                                                  \
    ScalarType GpuOps<ScalarType>::sum(const GpuStorage<ScalarType>& input)                                            \
    {                                                                                                                  \
        return sumGpu(input);                                                                                          \
    }                                                                                                                  \
    ScalarType GpuOps<ScalarType>::dot(const GpuStorage<ScalarType>& left, const GpuStorage<ScalarType>& right)        \
    {                                                                                                                  \
        return dotGpu(left, right);                                                                                    \
    }                                                                                                                  \
    GpuQrResult<ScalarType> GpuOps<ScalarType>::qr(                                                                    \
        Backend backend, const ScalarType* input, Index rows, Index columns)                                           \
    {                                                                                                                  \
        return qrGpu(backend, input, rows, columns);                                                                   \
    }                                                                                                                  \
    GpuSvdResult<ScalarType> GpuOps<ScalarType>::svd(                                                                  \
        Backend backend, const ScalarType* input, Index rows, Index columns)                                           \
    {                                                                                                                  \
        return svdGpu(backend, input, rows, columns);                                                                  \
    }                                                                                                                  \
    GpuSelfAdjointEigenResult<ScalarType> GpuOps<ScalarType>::selfAdjointEigen(                                        \
        Backend backend, const ScalarType* input, Index size)                                                          \
    {                                                                                                                  \
        return selfAdjointEigenGpu(backend, input, size);                                                              \
    }

    PLAMATRIX_DEFINE_AUTO_GPU_OPS(float)
    PLAMATRIX_DEFINE_AUTO_GPU_OPS(double)

#undef PLAMATRIX_DEFINE_AUTO_GPU_OPS

} // namespace plamatrix::internal::detail
