#pragma once

#include "backend_context.h"
#include "gpu_storage.h"
#include "portable_jacobi.h"
#include "vulkan_pipelines.h"

namespace plamatrix::internal::detail
{
    namespace
    {
        template <typename Scalar>
        std::shared_ptr<GpuStorage<Scalar>> vulkanElementwise(const GpuStorage<Scalar>& left,
                                                              const GpuStorage<Scalar>* right,
                                                              std::uint32_t operation,
                                                              Scalar factor)
        {
            static_assert(std::is_same_v<Scalar, float>);
            auto& input = *left.portableMatrix;
            auto& runtime = vulkan::NativeAccess::runtime(input.context());
            ResidentMatrix<Scalar> output(input.rows(), input.cols(), input.contextOwner());
            auto& pipeline =
                right == nullptr ? vulkanDenseScalePipeline(runtime) : vulkanDenseElementwisePipeline(runtime);
            std::vector<vulkan::Buffer*> buffers{vulkan::NativeAccess::buffer(input)};
            if (right != nullptr)
            {
                buffers.push_back(vulkan::NativeAccess::buffer(*right->portableMatrix));
            }
            buffers.push_back(vulkan::NativeAccess::buffer(output));
            VulkanElementwiseParameters parameters{
                checkedU32(static_cast<Index>(input.size())), operation, static_cast<float>(factor)};
            vulkan::CommandContext commands(runtime);
            commands.begin();
            commands.dispatch(pipeline, buffers, (input.size() + 255) / 256, &parameters, sizeof(parameters));
            commands.submitAndWait();
            return std::make_shared<GpuStorage<Scalar>>(Backend::Vulkan, std::move(output));
        }

        float vulkanReduction(const GpuStorage<float>& left, const GpuStorage<float>* right)
        {
            auto& matrix = *left.portableMatrix;
            if (matrix.size() == 0)
                return 0.0F;
            auto& runtime = vulkan::NativeAccess::runtime(matrix.context());
            constexpr std::size_t localSize = 128;
            const std::size_t maximumGroups = (matrix.size() + 2 * localSize - 1) / (2 * localSize);
            ResidentMatrix<float> first(static_cast<Index>(maximumGroups), 1, matrix.contextOwner());
            ResidentMatrix<float> second(static_cast<Index>(maximumGroups), 1, matrix.contextOwner());
            auto& pipeline = vulkanDenseReductionPipeline(runtime);
            vulkan::Buffer* currentLeft = vulkan::NativeAccess::buffer(matrix);
            vulkan::Buffer* currentRight =
                right == nullptr ? currentLeft : vulkan::NativeAccess::buffer(*right->portableMatrix);
            ResidentMatrix<float>* output = &first;
            std::size_t remaining = matrix.size();
            std::uint32_t operation = right == nullptr ? 0U : 1U;
            vulkan::CommandContext commands(runtime);
            commands.begin();
            do
            {
                const std::size_t groups = (remaining + 2 * localSize - 1) / (2 * localSize);
                const VulkanReductionParameters parameters{checkedU32(static_cast<Index>(remaining)), operation};
                commands.dispatch(pipeline,
                                  {currentLeft, currentRight, vulkan::NativeAccess::buffer(*output)},
                                  groups,
                                  &parameters,
                                  sizeof(parameters));
                remaining = groups;
                currentLeft = vulkan::NativeAccess::buffer(*output);
                currentRight = currentLeft;
                operation = 0U;
                output = output == &first ? &second : &first;
            } while (remaining > 1);
            commands.submitAndWait();
            float result = 0.0F;
            (output == &first ? second : first).copyToHost(&result, 1);
            return result;
        }

        GpuQrResult<float> vulkanQr(const float* inputValues, Index rows, Index columns)
        {
            const auto context = sharedContext(Backend::Vulkan);
            ResidentMatrix<float> input(rows, columns, context);
            ResidentMatrix<float> qr(rows, columns, context);
            ResidentMatrix<float> tau(std::min(rows, columns), 1, context);
            ResidentMatrix<float> q(rows, rows, context);
            ResidentMatrix<float> r(rows, columns, context);
            ResidentMatrix<float> status(1, 1, context);
            input.copyFromHost(inputValues, input.size());
            auto& runtime = vulkan::NativeAccess::runtime(input.context());
            auto& pipeline = vulkanDenseQrPipeline(runtime);
            const std::vector<vulkan::Buffer*> buffers{vulkan::NativeAccess::buffer(input),
                                                       vulkan::NativeAccess::buffer(qr),
                                                       vulkan::NativeAccess::buffer(tau),
                                                       vulkan::NativeAccess::buffer(q),
                                                       vulkan::NativeAccess::buffer(r),
                                                       vulkan::NativeAccess::buffer(status)};
            vulkan::CommandContext commands(runtime);
            commands.begin();
            const std::size_t localSize = 128;
            const std::size_t initialCount = std::max(input.size(), q.size());
            const auto dispatch = [&](Index step, std::uint32_t operation, std::size_t groups)
            {
                const VulkanQrParameters parameters{checkedU32(rows),
                                                    checkedU32(columns),
                                                    checkedU32(step),
                                                    operation,
                                                    std::numeric_limits<float>::epsilon()};
                commands.dispatch(pipeline, buffers, groups, &parameters, sizeof(parameters));
            };
            dispatch(0, 0, (initialCount + localSize - 1) / localSize);
            const Index steps = std::min(rows, columns);
            for (Index step = 0; step < steps; ++step)
            {
                dispatch(step, 1, 1);
                if (columns - step - 1 > 0)
                    dispatch(step, 2, static_cast<std::size_t>(columns - step - 1));
            }
            dispatch(0, 3, (initialCount + localSize - 1) / localSize);
            for (Index step = steps; step-- > 0;)
                dispatch(step, 4, static_cast<std::size_t>(rows));
            commands.submitAndWait();
            GpuQrResult<float> result;
            result.q.resize(q.size());
            result.r.resize(r.size());
            float rank = 0.0F;
            q.copyToHost(result.q.data(), result.q.size());
            r.copyToHost(result.r.data(), result.r.size());
            status.copyToHost(&rank, 1);
            result.rank = static_cast<Index>(std::llround(rank));
            return result;
        }

        GpuSvdResult<float> vulkanSvd(const float* inputValues, Index rows, Index columns)
        {
            const auto context = sharedContext(Backend::Vulkan);
            ResidentMatrix<float> work(rows, columns, context);
            ResidentMatrix<float> vectors(columns, columns, context);
            work.copyFromHost(inputValues, work.size());
            std::vector<float> identity(static_cast<std::size_t>(columns * columns), 0.0F);
            for (Index index = 0; index < columns; ++index)
                identity[static_cast<std::size_t>(index + index * columns)] = 1.0F;
            vectors.copyFromHost(identity.data(), identity.size());
            const auto schedule = makeJacobiPairSchedule<float>(columns);
            if (schedule.pairs.empty())
            {
                std::vector<float> hostWork(work.size());
                work.copyToHost(hostWork.data(), hostWork.size());
                return finalizePortableSvd(hostWork, identity, rows, columns);
            }
            ResidentMatrix<float> pairs(static_cast<Index>(schedule.pairs.size()), 1, context);
            pairs.copyFromHost(schedule.pairs.data(), schedule.pairs.size());
            auto& runtime = vulkan::NativeAccess::runtime(work.context());
            vulkan::CommandContext commands(runtime, 64, 192);
            commands.begin();
            const float tolerance =
                std::numeric_limits<float>::epsilon() * static_cast<float>(std::max(rows, columns)) * 4.0F;
            auto& pipeline = vulkanDenseSvdPipeline(runtime);
            const std::vector<vulkan::Buffer*> buffers{vulkan::NativeAccess::buffer(work),
                                                       vulkan::NativeAccess::buffer(vectors),
                                                       vulkan::NativeAccess::buffer(pairs)};
            for (int sweep = 0; sweep < 8; ++sweep)
            {
                for (std::size_t round = 0; round < schedule.offsets.size(); ++round)
                {
                    const VulkanJacobiParameters parameters{checkedU32(rows),
                                                            checkedU32(columns),
                                                            checkedU32(static_cast<Index>(schedule.offsets[round])),
                                                            checkedU32(static_cast<Index>(schedule.counts[round])),
                                                            tolerance};
                    commands.dispatch(pipeline, buffers, schedule.counts[round], &parameters, sizeof(parameters));
                }
            }
            commands.submitAndWait();
            std::vector<float> hostWork(work.size());
            std::vector<float> hostVectors(vectors.size());
            work.copyToHost(hostWork.data(), hostWork.size());
            vectors.copyToHost(hostVectors.data(), hostVectors.size());
            return finalizePortableSvd(hostWork, hostVectors, rows, columns);
        }

        GpuSelfAdjointEigenResult<float> vulkanSelfAdjointEigen(const float* inputValues, Index size)
        {
            const auto context = sharedContext(Backend::Vulkan);
            std::vector<float> symmetric(static_cast<std::size_t>(size * size));
            std::vector<float> identity(static_cast<std::size_t>(size * size), 0.0F);
            for (Index column = 0; column < size; ++column)
            {
                identity[static_cast<std::size_t>(column + column * size)] = 1.0F;
                for (Index row = 0; row < size; ++row)
                    symmetric[static_cast<std::size_t>(row + column * size)] =
                        row >= column ? inputValues[row + column * size] : inputValues[column + row * size];
            }
            ResidentMatrix<float> matrix(size, size, context);
            ResidentMatrix<float> vectors(size, size, context);
            matrix.copyFromHost(symmetric.data(), symmetric.size());
            vectors.copyFromHost(identity.data(), identity.size());
            const auto schedule = makeJacobiPairSchedule<float>(size);
            if (schedule.pairs.empty())
                return finalizePortableEigen(symmetric, identity, size);
            ResidentMatrix<float> pairs(static_cast<Index>(schedule.pairs.size()), 1, context);
            ResidentMatrix<float> rotations(static_cast<Index>(2 * ((size + 1) / 2)), 1, context);
            pairs.copyFromHost(schedule.pairs.data(), schedule.pairs.size());
            auto& runtime = vulkan::NativeAccess::runtime(matrix.context());
            vulkan::CommandContext commands(runtime, 64, 256);
            commands.begin();
            const float tolerance = std::numeric_limits<float>::epsilon() * static_cast<float>(size) * 4.0F;
            auto& pipeline = vulkanDenseEigenPipeline(runtime);
            const std::vector<vulkan::Buffer*> buffers{vulkan::NativeAccess::buffer(matrix),
                                                       vulkan::NativeAccess::buffer(vectors),
                                                       vulkan::NativeAccess::buffer(pairs),
                                                       vulkan::NativeAccess::buffer(rotations)};
            for (int sweep = 0; sweep < 8; ++sweep)
            {
                for (std::size_t round = 0; round < schedule.offsets.size(); ++round)
                {
                    for (std::uint32_t operation = 0; operation < 3; ++operation)
                    {
                        const VulkanEigenParameters parameters{checkedU32(size),
                                                               checkedU32(static_cast<Index>(schedule.offsets[round])),
                                                               checkedU32(static_cast<Index>(schedule.counts[round])),
                                                               operation,
                                                               tolerance};
                        commands.dispatch(pipeline, buffers, schedule.counts[round], &parameters, sizeof(parameters));
                    }
                }
            }
            commands.submitAndWait();
            std::vector<float> hostMatrix(matrix.size());
            std::vector<float> hostVectors(vectors.size());
            matrix.copyToHost(hostMatrix.data(), hostMatrix.size());
            vectors.copyToHost(hostVectors.data(), hostVectors.size());
            return finalizePortableEigen(hostMatrix, hostVectors, size);
        }
    } // namespace
} // namespace plamatrix::internal::detail
