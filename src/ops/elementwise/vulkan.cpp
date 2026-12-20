#include <algorithm>
#include <map>
#include <limits>
#include "plamatrix/internal/ops/tensor_ops.h"
#include "plamatrix/internal/vulkan/execution.h"
#include "plamatrix/internal/vulkan/native.h"

namespace plamatrix::internal::tensorops
{
    namespace
    {
        struct State
        {
            internal::vulkan::ComputePipeline pipeline;
            internal::vulkan::CommandContext commands;
            State(internal::vulkan::Runtime& runtime, ScalarType dtype)
                : pipeline(runtime, ("ops_tensor_" + std::string(runtime.supportsShaderInt64() ? "" : "32_") +
                    std::to_string(static_cast<int>(dtype))).c_str(), 6, runtime.supportsShaderInt64() ? sizeof(Parameters) : 44,
                    {VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT}),
                  commands(runtime, 1, 6) {}
        };
        std::shared_ptr<State> stateFor(internal::vulkan::Runtime& runtime, ScalarType type)
        {
            static std::mutex mutex;
            static std::map<std::pair<internal::vulkan::Runtime*, ScalarType>, std::shared_ptr<State>> states;
            std::lock_guard<std::mutex> lock(mutex);
            auto& state = states[{&runtime, type}];
            if (!state) state = std::make_shared<State>(runtime, type);
            return state;
        }
        struct Parameters32
        {
            std::int32_t count, args[8], kind, op;
        };
        std::int32_t checked32(Index value)
        {
            // Reserve headroom for signed coordinate differences and padding reflection.
            constexpr Index limit = std::numeric_limits<std::int32_t>::max() / 4;
            if (value < -limit || value > limit)
                throw std::overflow_error("Tensor Vulkan without shaderInt64 exceeds checked 32-bit addressing");
            return static_cast<std::int32_t>(value);
        }
        std::vector<std::int32_t> metadata32(const Task& t)
        {
            std::vector<std::int32_t> result;
            for (const auto value : t.metadata) result.push_back(checked32(value));
            const Index rank = t.metadata[0];
            for (Index slot = 0; slot < 4; ++slot)
            {
                Index bound = t.metadata[1 + 5 * rank + slot];
                for (Index axis = 0; axis < rank; ++axis)
                {
                    const Index size = t.metadata[1 + axis];
                    const Index stride = t.metadata[1 + (slot + 1) * rank + axis];
                    bound += (size - 1) * stride;
                    checked32(bound);
                }
            }
            return result;
        }
    }
    void vulkan(Task& t)
    {
        static_assert(sizeof(Parameters) == 80, "Tensor shader parameter ABI mismatch");
        auto& runtime = internal::vulkan::NativeAccess::runtime(*tensor::Access::storage(t.out).context->execution);
        const bool native_int64 = runtime.supportsShaderInt64();
        std::lock_guard<std::recursive_mutex> lock(runtime.commandMutex());
        for (const auto* input : {&t.a, &t.b, &t.c, &t.out})
        {
            const auto& storage = tensor::Access::storage(*input);
            if (static_cast<std::uint64_t>(storage.count) * tensor::scalarBytes(storage.dtype) > UINT32_MAX - 1024u)
                throw std::overflow_error("Tensor Vulkan byte offsets exceed uint32 range");
            if (!native_int64) checked32(storage.count);
        }
        Parameters32 parameters32{};
        Tensor metadata;
        if (native_int64)
        {
            metadata = from_blob(t.metadata.data(), {static_cast<Index>(t.metadata.size())},
                TensorOptions().device(kCPU).dtype(kInt64)).to(t.out.device());
        }
        else
        {
            auto values = metadata32(t);
            parameters32.count = checked32(t.parameters.count);
            for (int i = 0; i < 8; ++i) parameters32.args[i] = checked32(t.parameters.args[i]);
            parameters32.kind = static_cast<std::int32_t>(t.parameters.kind);
            parameters32.op = t.parameters.op;
            metadata = from_blob(values.data(), {static_cast<Index>(values.size())},
                TensorOptions().device(kCPU).dtype(kInt32)).to(t.out.device());
        }
        auto dummy = empty({8}, t.a.options());
        const auto buffer = [&](const Tensor& x)
        {
            return static_cast<internal::vulkan::Buffer*>(
                tensor::Access::storage(x.defined() && x.numel() ? x : dummy).native());
        };
        const std::vector<internal::vulkan::Buffer*> buffers{
            buffer(t.a), buffer(t.b), buffer(t.c), buffer(t.out), buffer(t.aux), buffer(metadata)};
        const auto state = stateFor(runtime, t.a.dtype());
        state->commands.beginTransient();
        state->commands.previousSubmissionBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const auto groups = std::min<Index>((t.parameters.count - 1) / 64 + 1,
            std::min<std::uint32_t>(runtime.maxComputeGroupsX(), 65535));
        state->commands.dispatch(state->pipeline, buffers, static_cast<std::uint32_t>(groups),
            native_int64 ? static_cast<const void*>(&t.parameters) : &parameters32,
            native_int64 ? sizeof(t.parameters) : sizeof(parameters32));
        state->commands.submitAndWait();
    }
}
