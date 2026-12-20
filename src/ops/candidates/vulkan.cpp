#include <algorithm>
#include <map>
#include "portable.h"
#include "plamatrix/internal/vulkan/execution.h"
#include "plamatrix/internal/vulkan/native.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        struct State
        {
            internal::vulkan::ComputePipeline pipeline;
            internal::vulkan::CommandContext commands;
            explicit State(internal::vulkan::Runtime& runtime)
                : pipeline(runtime, "ops_candidates", 6, sizeof(Parameters),
                    {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT}),
                  commands(runtime, 3, 18) {}
        };
        std::shared_ptr<State> stateFor(internal::vulkan::Runtime& runtime)
        {
            static std::mutex mutex;
            static std::map<internal::vulkan::Runtime*, std::shared_ptr<State>> states;
            std::lock_guard<std::mutex> lock(mutex);
            auto& state = states[&runtime];
            if (!state) state = std::make_shared<State>(runtime);
            return state;
        }
    }
    void vulkan(const Task& t)
    {
        auto p = parameters(t);
        auto& runtime = internal::vulkan::NativeAccess::runtime(*tensor::Access::storage(*t.a).context->execution);
        std::lock_guard<std::recursive_mutex> lock(runtime.commandMutex());
        const auto state = stateFor(runtime);
        const auto options = t.a->options().dtype(kInt64);
        auto prefix = t.operation == Operation::Compact ? empty({t.a->numel()}, options) : *t.a;
        auto sums = t.operation == Operation::Compact ? empty({(t.a->numel() + 63) / 64}, options) : *t.a;
        const auto buffer = [](const Tensor& x)
        {
            return static_cast<internal::vulkan::Buffer*>(tensor::Access::storage(x).native());
        };
        const std::vector<internal::vulkan::Buffer*> buffers{buffer(*t.a), buffer(t.b ? *t.b : *t.a),
            buffer(*t.out), buffer(prefix), buffer(sums), buffer(t.count ? *t.count : *t.a)};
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
        const bool packed = t.operation == Operation::Predicate ||
            (t.operation == Operation::Neighborhood && t.plan.extrema) ||
            (t.operation == Operation::Gather && t.a->dtype() == kBool);
        const auto work = packed ? (static_cast<std::size_t>(p.n) + 3) / 4 : p.n;
        dispatch(p.operation, (work + 63) / 64);
        if (t.operation == Operation::Compact)
        {
            dispatch(5, 1);
            dispatch(6, (static_cast<std::size_t>(p.n) + 63) / 64);
        }
        state->commands.submitAndWait();
    }
}
