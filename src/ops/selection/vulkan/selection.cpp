#include <algorithm>
#include <map>

#include "plamatrix/internal/ops/selection.h"
#include "plamatrix/internal/vulkan/execution.h"
#include "plamatrix/internal/vulkan/native.h"

namespace plamatrix::internal::selection
{
    namespace
    {
        struct State
        {
            vulkan::ComputePipeline pipeline;
            vulkan::CommandContext commands;
            explicit State(vulkan::Runtime& runtime)
                : pipeline(runtime, "ops_topk", 3, sizeof(TopkParameters),
                    {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT}),
                  commands(runtime, 1, 3) {}
        };

        std::shared_ptr<State> stateFor(vulkan::Runtime& runtime)
        {
            static std::mutex mutex;
            static std::map<vulkan::Runtime*, std::shared_ptr<State>> states;
            std::lock_guard<std::mutex> lock(mutex);
            auto& state = states[&runtime];
            if (!state) state = std::make_shared<State>(runtime);
            return state;
        }
    }

    void topkVulkan(const tensor::Storage& input, tensor::Storage& values, tensor::Storage& indices,
                    TopkParameters p)
    {
        auto& runtime = vulkan::NativeAccess::runtime(*input.context->execution);
        std::lock_guard<std::recursive_mutex> lock(runtime.commandMutex());
        const auto state = stateFor(runtime);
        const auto buffer = [](const tensor::Storage& value)
        {
            return static_cast<vulkan::Buffer*>(value.native());
        };
        const std::vector<vulkan::Buffer*> buffers{buffer(input), buffer(values), buffer(indices)};
        const auto groups = p.k <= 2 ? p.lanes : (p.lanes - 1) / 64 + 1;
        state->commands.beginTransient();
        state->commands.previousSubmissionBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        state->commands.dispatch(state->pipeline, buffers,
            std::min({groups, runtime.maxComputeGroupsX(), std::uint32_t(65535)}), &p, sizeof(p));
        state->commands.submitAndWait();
    }
}
