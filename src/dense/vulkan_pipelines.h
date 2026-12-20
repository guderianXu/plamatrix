#pragma once

#include <cstdint>

#include "plamatrix/internal/vulkan/execution.h"
#include "plamatrix/internal/vulkan/native.h"

namespace plamatrix::internal::detail
{
    namespace
    {
        struct VulkanElementwiseParameters
        {
            std::uint32_t count;
            std::uint32_t operation;
            float factor;
        };

        struct VulkanGemmParameters
        {
            std::uint32_t rows;
            std::uint32_t columns;
            std::uint32_t inner;
        };

        struct VulkanTransposeParameters
        {
            std::uint32_t rows;
            std::uint32_t columns;
        };

        struct VulkanReductionParameters
        {
            std::uint32_t count;
            std::uint32_t operation;
        };

        struct VulkanQrParameters
        {
            std::uint32_t rows;
            std::uint32_t columns;
            std::uint32_t step;
            std::uint32_t operation;
            float epsilon;
        };

        struct VulkanJacobiParameters
        {
            std::uint32_t rows;
            std::uint32_t columns;
            std::uint32_t pairOffset;
            std::uint32_t pairCount;
            float tolerance;
        };

        struct VulkanEigenParameters
        {
            std::uint32_t size;
            std::uint32_t pairOffset;
            std::uint32_t pairCount;
            std::uint32_t operation;
            float tolerance;
        };

        vulkan::ComputePipeline& vulkanDenseElementwisePipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(
                runtime,
                "dense_elementwise",
                3,
                sizeof(VulkanElementwiseParameters),
                {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseScalePipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(runtime,
                                                    "dense_scale",
                                                    2,
                                                    sizeof(VulkanElementwiseParameters),
                                                    {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        bool supportsTiledVulkanGemm(vulkan::Runtime& runtime)
        {
            static const bool supported = [&runtime]
            {
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(runtime.physicalDevice(), &properties);
                return properties.limits.maxComputeWorkGroupInvocations >= 256 &&
                       properties.limits.maxComputeWorkGroupSize[0] >= 256 &&
                       properties.limits.maxComputeSharedMemorySize >= 2 * 16 * 16 * sizeof(float);
            }();
            return supported;
        }

        vulkan::ComputePipeline& vulkanDenseTiledGemmPipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(
                runtime,
                "dense_gemm",
                3,
                sizeof(VulkanGemmParameters),
                {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseNaiveGemmPipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(
                runtime,
                "dense_gemm_naive",
                3,
                sizeof(VulkanGemmParameters),
                {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseTransposePipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(runtime,
                                                    "dense_transpose",
                                                    2,
                                                    sizeof(VulkanTransposeParameters),
                                                    {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseReductionPipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(
                runtime,
                "dense_reduce",
                3,
                sizeof(VulkanReductionParameters),
                {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseQrPipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(runtime,
                                                    "dense_qr",
                                                    6,
                                                    sizeof(VulkanQrParameters),
                                                    {VK_ACCESS_SHADER_READ_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseSvdPipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(runtime,
                                                    "dense_svd_jacobi",
                                                    3,
                                                    sizeof(VulkanJacobiParameters),
                                                    {VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT});
            return pipeline;
        }

        vulkan::ComputePipeline& vulkanDenseEigenPipeline(vulkan::Runtime& runtime)
        {
            static vulkan::ComputePipeline pipeline(runtime,
                                                    "dense_eigen_jacobi",
                                                    4,
                                                    sizeof(VulkanEigenParameters),
                                                    {VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT,
                                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT});
            return pipeline;
        }

        std::uint32_t checkedU32(Index value)
        {
            if (value < 0 || static_cast<std::uint64_t>(value) > UINT32_MAX)
            {
                throw Error(ErrorCode::InvalidArgument, "Vulkan dense matrix dimension exceeds uint32 range");
            }
            return static_cast<std::uint32_t>(value);
        }
    } // namespace
} // namespace plamatrix::internal::detail
