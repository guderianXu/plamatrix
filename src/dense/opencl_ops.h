#pragma once

#include "backend_context.h"
#include "gpu_storage.h"
#include "opencl_program.h"
#include "portable_jacobi.h"

namespace plamatrix::internal::detail
{
    namespace
    {
        template <typename Scalar>
        std::shared_ptr<GpuStorage<Scalar>>
        openClBinary(const GpuStorage<Scalar>& left, const GpuStorage<Scalar>& right, cl_uint operation)
        {
            auto& left_matrix = *left.portableMatrix;
            auto& right_matrix = *right.portableMatrix;
            auto& program = openClProgram<Scalar>(left_matrix.context());
            ResidentMatrix<Scalar> output(left_matrix.rows(), left_matrix.cols(), left_matrix.contextOwner());
            cl_kernel kernel = program.kernel("binary_op");
            try
            {
                const cl_mem left_buffer = opencl::NativeAccess::buffer(left_matrix);
                const cl_mem right_buffer = opencl::NativeAccess::buffer(right_matrix);
                const cl_mem output_buffer = opencl::NativeAccess::buffer(output);
                const cl_ulong count = static_cast<cl_ulong>(left_matrix.size());
                setOpenClArg(kernel, 0, left_buffer);
                setOpenClArg(kernel, 1, right_buffer);
                setOpenClArg(kernel, 2, output_buffer);
                setOpenClArg(kernel, 3, count);
                setOpenClArg(kernel, 4, operation);
                const std::size_t global = left_matrix.size();
                checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(left_matrix.context()),
                                                   kernel,
                                                   1,
                                                   nullptr,
                                                   &global,
                                                   nullptr,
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

        template <typename Scalar>
        Scalar openClReduction(const GpuStorage<Scalar>& left, const GpuStorage<Scalar>* right)
        {
            auto& matrix = *left.portableMatrix;
            if (matrix.size() == 0)
                return Scalar{};
            auto& program = openClProgram<Scalar>(matrix.context());
            constexpr std::size_t localSize = 64;
            const std::size_t maximumGroups = (matrix.size() + localSize - 1) / localSize;
            ResidentMatrix<Scalar> first(static_cast<Index>(maximumGroups), 1, matrix.contextOwner());
            ResidentMatrix<Scalar> second(static_cast<Index>(maximumGroups), 1, matrix.contextOwner());
            cl_kernel kernel = program.kernel("reduce_op");
            try
            {
                cl_mem currentLeft = opencl::NativeAccess::buffer(matrix);
                cl_mem currentRight =
                    right == nullptr ? currentLeft : opencl::NativeAccess::buffer(*right->portableMatrix);
                ResidentMatrix<Scalar>* output = &first;
                std::size_t remaining = matrix.size();
                cl_uint operation = right == nullptr ? 0U : 1U;
                do
                {
                    const std::size_t groups = (remaining + localSize - 1) / localSize;
                    const std::size_t global = groups * localSize;
                    const cl_mem outputBuffer = opencl::NativeAccess::buffer(*output);
                    const cl_ulong count = static_cast<cl_ulong>(remaining);
                    setOpenClArg(kernel, 0, currentLeft);
                    setOpenClArg(kernel, 1, currentRight);
                    setOpenClArg(kernel, 2, outputBuffer);
                    setOpenClArg(kernel, 3, count);
                    setOpenClArg(kernel, 4, operation);
                    checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(matrix.context()),
                                                       kernel,
                                                       1,
                                                       nullptr,
                                                       &global,
                                                       &localSize,
                                                       0,
                                                       nullptr,
                                                       nullptr),
                                "clEnqueueNDRangeKernel reduction");
                    remaining = groups;
                    currentLeft = outputBuffer;
                    currentRight = outputBuffer;
                    operation = 0U;
                    output = output == &first ? &second : &first;
                } while (remaining > 1);
                checkOpenCl(clFinish(opencl::NativeAccess::queue(matrix.context())), "clFinish reduction");
                Scalar result{};
                (output == &first ? second : first).copyToHost(&result, 1);
                clReleaseKernel(kernel);
                return result;
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
        }

        template <typename Scalar> GpuQrResult<Scalar> openClQr(const Scalar* inputValues, Index rows, Index columns)
        {
            const auto context = sharedContext(Backend::OpenCl);
            ResidentMatrix<Scalar> input(rows, columns, context);
            ResidentMatrix<Scalar> qr(rows, columns, context);
            ResidentMatrix<Scalar> tau(std::min(rows, columns), 1, context);
            ResidentMatrix<Scalar> q(rows, rows, context);
            ResidentMatrix<Scalar> r(rows, columns, context);
            ResidentMatrix<Scalar> status(1, 1, context);
            input.copyFromHost(inputValues, input.size());
            auto& program = openClProgram<Scalar>(input.context());
            cl_kernel kernel = program.kernel("qr_op");
            try
            {
                const cl_mem inputBuffer = opencl::NativeAccess::buffer(input);
                const cl_mem qrBuffer = opencl::NativeAccess::buffer(qr);
                const cl_mem tauBuffer = opencl::NativeAccess::buffer(tau);
                const cl_mem qBuffer = opencl::NativeAccess::buffer(q);
                const cl_mem rBuffer = opencl::NativeAccess::buffer(r);
                const cl_mem statusBuffer = opencl::NativeAccess::buffer(status);
                const cl_ulong rowCount = static_cast<cl_ulong>(rows);
                const cl_ulong columnCount = static_cast<cl_ulong>(columns);
                const Scalar epsilon = std::numeric_limits<Scalar>::epsilon();
                setOpenClArg(kernel, 0, inputBuffer);
                setOpenClArg(kernel, 1, qrBuffer);
                setOpenClArg(kernel, 2, tauBuffer);
                setOpenClArg(kernel, 3, qBuffer);
                setOpenClArg(kernel, 4, rBuffer);
                setOpenClArg(kernel, 5, statusBuffer);
                setOpenClArg(kernel, 6, rowCount);
                setOpenClArg(kernel, 7, columnCount);
                setOpenClArg(kernel, 10, epsilon);
                constexpr std::size_t localSize = 64;
                const auto enqueue = [&](Index step, cl_uint operation, std::size_t groups)
                {
                    const cl_ulong stepValue = static_cast<cl_ulong>(step);
                    setOpenClArg(kernel, 8, stepValue);
                    setOpenClArg(kernel, 9, operation);
                    const std::size_t global = groups * localSize;
                    checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(input.context()),
                                                       kernel,
                                                       1,
                                                       nullptr,
                                                       &global,
                                                       &localSize,
                                                       0,
                                                       nullptr,
                                                       nullptr),
                                "clEnqueueNDRangeKernel QR");
                };
                const std::size_t initialCount = std::max(input.size(), q.size());
                enqueue(0, 0, (initialCount + localSize - 1) / localSize);
                const Index steps = std::min(rows, columns);
                for (Index step = 0; step < steps; ++step)
                {
                    enqueue(step, 1, 1);
                    if (columns - step - 1 > 0)
                        enqueue(step, 2, static_cast<std::size_t>(columns - step - 1));
                }
                enqueue(0, 3, (initialCount + localSize - 1) / localSize);
                for (Index step = steps; step-- > 0;)
                    enqueue(step, 4, static_cast<std::size_t>(rows));
                checkOpenCl(clFinish(opencl::NativeAccess::queue(input.context())), "clFinish QR");
                GpuQrResult<Scalar> result;
                result.q.resize(q.size());
                result.r.resize(r.size());
                Scalar rank{};
                q.copyToHost(result.q.data(), result.q.size());
                r.copyToHost(result.r.data(), result.r.size());
                status.copyToHost(&rank, 1);
                result.rank = static_cast<Index>(std::llround(rank));
                clReleaseKernel(kernel);
                return result;
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
        }

        template <typename Scalar> GpuSvdResult<Scalar> openClSvd(const Scalar* inputValues, Index rows, Index columns)
        {
            const auto context = sharedContext(Backend::OpenCl);
            ResidentMatrix<Scalar> work(rows, columns, context);
            ResidentMatrix<Scalar> vectors(columns, columns, context);
            work.copyFromHost(inputValues, work.size());
            std::vector<Scalar> identity(static_cast<std::size_t>(columns * columns), Scalar{});
            for (Index index = 0; index < columns; ++index)
                identity[static_cast<std::size_t>(index + index * columns)] = Scalar{1};
            vectors.copyFromHost(identity.data(), identity.size());
            const auto schedule = makeJacobiPairSchedule<Scalar>(columns);
            if (schedule.pairs.empty())
            {
                std::vector<Scalar> hostWork(work.size());
                work.copyToHost(hostWork.data(), hostWork.size());
                return finalizePortableSvd(hostWork, identity, rows, columns);
            }
            ResidentMatrix<Scalar> pairs(static_cast<Index>(schedule.pairs.size()), 1, context);
            pairs.copyFromHost(schedule.pairs.data(), schedule.pairs.size());
            auto& program = openClProgram<Scalar>(work.context());
            cl_kernel kernel = program.kernel("svd_jacobi_op");
            try
            {
                const cl_mem workBuffer = opencl::NativeAccess::buffer(work);
                const cl_mem vectorBuffer = opencl::NativeAccess::buffer(vectors);
                const cl_ulong rowCount = static_cast<cl_ulong>(rows);
                const cl_ulong columnCount = static_cast<cl_ulong>(columns);
                const Scalar tolerance =
                    std::numeric_limits<Scalar>::epsilon() * static_cast<Scalar>(std::max(rows, columns)) * Scalar{4};
                setOpenClArg(kernel, 0, workBuffer);
                setOpenClArg(kernel, 1, vectorBuffer);
                const cl_mem pairBuffer = opencl::NativeAccess::buffer(pairs);
                setOpenClArg(kernel, 2, pairBuffer);
                setOpenClArg(kernel, 3, rowCount);
                setOpenClArg(kernel, 4, columnCount);
                setOpenClArg(kernel, 7, tolerance);
                constexpr std::size_t localSize = 64;
                const int sweeps = std::is_same_v<Scalar, float> ? 8 : 12;
                for (int sweep = 0; sweep < sweeps; ++sweep)
                {
                    for (std::size_t round = 0; round < schedule.offsets.size(); ++round)
                    {
                        const cl_ulong offset = static_cast<cl_ulong>(schedule.offsets[round]);
                        const cl_ulong count = static_cast<cl_ulong>(schedule.counts[round]);
                        setOpenClArg(kernel, 5, offset);
                        setOpenClArg(kernel, 6, count);
                        const std::size_t global = schedule.counts[round] * localSize;
                        checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(work.context()),
                                                           kernel,
                                                           1,
                                                           nullptr,
                                                           &global,
                                                           &localSize,
                                                           0,
                                                           nullptr,
                                                           nullptr),
                                    "clEnqueueNDRangeKernel SVD");
                    }
                }
                checkOpenCl(clFinish(opencl::NativeAccess::queue(work.context())), "clFinish SVD");
                std::vector<Scalar> hostWork(work.size());
                std::vector<Scalar> hostVectors(vectors.size());
                work.copyToHost(hostWork.data(), hostWork.size());
                vectors.copyToHost(hostVectors.data(), hostVectors.size());
                clReleaseKernel(kernel);
                return finalizePortableSvd(hostWork, hostVectors, rows, columns);
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
        }

        template <typename Scalar>
        GpuSelfAdjointEigenResult<Scalar> openClSelfAdjointEigen(const Scalar* inputValues, Index size)
        {
            const auto context = sharedContext(Backend::OpenCl);
            std::vector<Scalar> symmetric(static_cast<std::size_t>(size * size));
            std::vector<Scalar> identity(static_cast<std::size_t>(size * size), Scalar{});
            for (Index column = 0; column < size; ++column)
            {
                identity[static_cast<std::size_t>(column + column * size)] = Scalar{1};
                for (Index row = 0; row < size; ++row)
                    symmetric[static_cast<std::size_t>(row + column * size)] =
                        row >= column ? inputValues[row + column * size] : inputValues[column + row * size];
            }
            ResidentMatrix<Scalar> matrix(size, size, context);
            ResidentMatrix<Scalar> vectors(size, size, context);
            matrix.copyFromHost(symmetric.data(), symmetric.size());
            vectors.copyFromHost(identity.data(), identity.size());
            const auto schedule = makeJacobiPairSchedule<Scalar>(size);
            if (schedule.pairs.empty())
                return finalizePortableEigen(symmetric, identity, size);
            ResidentMatrix<Scalar> pairs(static_cast<Index>(schedule.pairs.size()), 1, context);
            ResidentMatrix<Scalar> rotations(static_cast<Index>(2 * ((size + 1) / 2)), 1, context);
            pairs.copyFromHost(schedule.pairs.data(), schedule.pairs.size());
            auto& program = openClProgram<Scalar>(matrix.context());
            cl_kernel kernel = program.kernel("eigen_jacobi_op");
            try
            {
                const cl_mem matrixBuffer = opencl::NativeAccess::buffer(matrix);
                const cl_mem vectorBuffer = opencl::NativeAccess::buffer(vectors);
                const cl_ulong matrixSize = static_cast<cl_ulong>(size);
                const Scalar tolerance = std::numeric_limits<Scalar>::epsilon() * static_cast<Scalar>(size) * Scalar{4};
                setOpenClArg(kernel, 0, matrixBuffer);
                setOpenClArg(kernel, 1, vectorBuffer);
                const cl_mem pairBuffer = opencl::NativeAccess::buffer(pairs);
                const cl_mem rotationBuffer = opencl::NativeAccess::buffer(rotations);
                setOpenClArg(kernel, 2, pairBuffer);
                setOpenClArg(kernel, 3, rotationBuffer);
                setOpenClArg(kernel, 4, matrixSize);
                setOpenClArg(kernel, 8, tolerance);
                constexpr std::size_t localSize = 64;
                const int sweeps = std::is_same_v<Scalar, float> ? 8 : 12;
                for (int sweep = 0; sweep < sweeps; ++sweep)
                {
                    for (std::size_t round = 0; round < schedule.offsets.size(); ++round)
                    {
                        const cl_ulong offset = static_cast<cl_ulong>(schedule.offsets[round]);
                        const cl_ulong count = static_cast<cl_ulong>(schedule.counts[round]);
                        setOpenClArg(kernel, 5, offset);
                        setOpenClArg(kernel, 6, count);
                        const std::size_t global = schedule.counts[round] * localSize;
                        for (cl_uint operation = 0; operation < 3; ++operation)
                        {
                            setOpenClArg(kernel, 7, operation);
                            checkOpenCl(clEnqueueNDRangeKernel(opencl::NativeAccess::queue(matrix.context()),
                                                               kernel,
                                                               1,
                                                               nullptr,
                                                               &global,
                                                               &localSize,
                                                               0,
                                                               nullptr,
                                                               nullptr),
                                        "clEnqueueNDRangeKernel self-adjoint eigen");
                        }
                    }
                }
                checkOpenCl(clFinish(opencl::NativeAccess::queue(matrix.context())), "clFinish self-adjoint eigen");
                std::vector<Scalar> hostMatrix(matrix.size());
                std::vector<Scalar> hostVectors(vectors.size());
                matrix.copyToHost(hostMatrix.data(), hostMatrix.size());
                vectors.copyToHost(hostVectors.data(), hostVectors.size());
                clReleaseKernel(kernel);
                return finalizePortableEigen(hostMatrix, hostVectors, size);
            }
            catch (...)
            {
                clReleaseKernel(kernel);
                throw;
            }
        }
    } // namespace
} // namespace plamatrix::internal::detail
