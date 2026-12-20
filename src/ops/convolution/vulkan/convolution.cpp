#include "plamatrix/internal/ops/convolution.h"

#ifdef PLAMATRIX_WITH_VULKAN

#include <algorithm>

#include "plamatrix/internal/vulkan/native.h"
#include "plamatrix/internal/vulkan/execution.h"

namespace plamatrix::internal::convolution
{
    using tensor::Storage;
    namespace
    {
        struct VulkanState
        {
            vulkan::ComputePipeline pipeline;
            vulkan::CommandContext commands;
            explicit VulkanState(vulkan::Runtime& runtime)
                : pipeline(runtime, "ops_conv2d", 6, sizeof(ConvParameters),
                    {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT}),
                  commands(runtime, 4, 24) {}
        };
    }

    void convVulkan(const Storage& input, const Storage& weight, const Storage* bias, Storage& output,
                    ConvParameters p, ConvWorkspace& workspace)
    {
        auto& runtime = vulkan::NativeAccess::runtime(*input.context->execution);
        std::lock_guard<std::recursive_mutex> lock(runtime.commandMutex());
        if (!workspace.backend_state) workspace.backend_state = std::make_shared<VulkanState>(runtime);
        const auto state = std::static_pointer_cast<VulkanState>(workspace.backend_state);
        const auto buffer = [](const Storage& value) { return static_cast<vulkan::Buffer*>(value.native()); };
        const std::vector<vulkan::Buffer*> buffers{buffer(input), buffer(weight), buffer(bias ? *bias : input),
            buffer(p.pointwise ? input : *workspace.patches), buffer(p.pointwise ? output : *workspace.product), buffer(output)};
        state->commands.beginTransient();
        state->commands.previousSubmissionBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const auto dispatch = [&](std::uint32_t operation, std::size_t groups)
        {
            p.operation = operation;
            state->commands.dispatch(state->pipeline, buffers,
                std::min({groups, static_cast<std::size_t>(runtime.maxComputeGroupsX()), std::size_t(65535)}),
                &p, sizeof(p));
        };
        if (!p.pointwise) dispatch(0, (static_cast<std::size_t>(p.tile) * p.inner + 63) / 64);
        dispatch(1, ((static_cast<std::size_t>(p.tile) + 7) / 8) *
                    ((static_cast<std::size_t>(p.oc / p.groups) + 7) / 8));
        if (!p.pointwise) dispatch(2, (static_cast<std::size_t>(p.tile) * (p.oc / p.groups) + 63) / 64);
        state->commands.submitAndWait();
    }
}
#endif
