#include <algorithm>
#include <limits>
#include <map>
#include "casting.h"
#include "plamatrix/internal/vulkan/execution.h"
#include "plamatrix/internal/vulkan/native.h"

namespace plamatrix::internal::casting
{
    namespace
    {
        struct Parameters { std::int32_t count, source, target, phase; };
        struct State
        {
            vulkan::ComputePipeline pipeline;
            vulkan::CommandContext commands;
            explicit State(vulkan::Runtime& runtime)
                : pipeline(runtime, "ops_tensor_cast", 4, sizeof(Parameters),
                    {VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT}),
                  commands(runtime, 1, 4) {}
        };
        std::int32_t checked(Index value)
        {
            if (value < 0 || value > std::numeric_limits<std::int32_t>::max() / 4)
                throw std::overflow_error("Tensor Vulkan conversion exceeds checked 32-bit addressing");
            return static_cast<std::int32_t>(value);
        }
    }
    void vulkan(tensorops::Task& t)
    {
        auto& runtime = internal::vulkan::NativeAccess::runtime(*tensor::Access::storage(t.out).context->execution);
        std::lock_guard<std::recursive_mutex> lock(runtime.commandMutex());
        // Both physical bounds and metadata arithmetic are checked before narrowing.
        for (const auto* value : {&t.a, &t.out}) checked(tensor::Access::storage(*value).count);
        std::vector<std::int32_t> values;
        for (const auto value : t.metadata) values.push_back(checked(value));
        const Index rank = t.metadata[0];
        for (const int slot : {0,3})
        {
            Index bound = t.metadata[1 + 5 * rank + slot];
            for (Index d = 0; d < rank; ++d)
            {
                bound += (t.metadata[1+d]-1) * t.metadata[1+(slot+1)*rank+d];
                checked(bound);
            }
        }
        auto metadata = from_blob(values.data(), {static_cast<Index>(values.size())},
            TensorOptions().device(kCPU).dtype(kInt32)).to(t.out.device());
        static std::mutex mutex;
        static std::map<internal::vulkan::Runtime*, std::shared_ptr<State>> states;
        std::shared_ptr<State> state;
        {
            std::lock_guard<std::mutex> guard(mutex);
            auto& cached = states[&runtime];
            if (!cached) cached = std::make_shared<State>(runtime);
            state = cached;
        }
        const auto buffer = [](const Tensor& x)
        {
            return static_cast<internal::vulkan::Buffer*>(tensor::Access::storage(x).native());
        };
        Parameters p{checked(t.parameters.count), static_cast<int>(t.a.dtype()),
            static_cast<int>(t.out.dtype()), t.parameters.op};
        state->commands.beginTransient();
        state->commands.previousSubmissionBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const auto groups = std::min<Index>((t.parameters.count-1)/64+1,
            std::min<std::uint32_t>(runtime.maxComputeGroupsX(),65535));
        state->commands.dispatch(state->pipeline, {buffer(t.a),buffer(t.out),buffer(t.aux),buffer(metadata)},
            static_cast<std::uint32_t>(groups), &p, sizeof(p));
        state->commands.submitAndWait();
    }
}
