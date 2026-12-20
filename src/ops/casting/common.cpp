#include "casting.h"

namespace plamatrix::internal::casting
{
    void copy(const Tensor& source, Tensor& target, [[maybe_unused]] TargetState target_state)
    {
        tensorops::sameDevice(source, target);
        if (target.numel() == 0) return;
        auto& context = *tensor::Access::storage(target).context;
        std::lock_guard<std::recursive_mutex> lock(context.mutex);
        auto t = tensorops::task(tensorops::expanded(source, target.sizes()), source, source, target);
        t.parameters.args[0] = static_cast<int>(source.dtype());
        t.parameters.args[1] = static_cast<int>(target.dtype());
#ifdef PLAMATRIX_WITH_CUDA
        if (target.is_cuda() && casting::fastCuda(t, target_state)) return;
#endif
        t.aux = zeros({1}, target.options().dtype(kInt32));
        const auto execute = [&]
        {
            switch (target.device().type())
            {
#ifdef PLAMATRIX_WITH_CUDA
            case kCUDA: return casting::cuda(t);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
            case kOpenCL: return casting::openCl(t);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
            case kVulkan: return casting::vulkan(t);
#endif
            default: throw std::runtime_error("Tensor device conversion backend unavailable");
            }
        };
        const bool check = tensorops::floating(source.dtype()) && !tensorops::floating(target.dtype()) &&
            target.dtype() != kBool;
        if (check)
        {
            execute();
            std::int32_t invalid = 0;
            // Only a four-byte validation status crosses to the host, never operand data.
            tensor::Access::storage(t.aux).readStatus(&invalid, sizeof(invalid));
            if (invalid) throw std::out_of_range("Tensor floating value is outside the target conversion range");
        }
        t.parameters.op = 1;
        execute();
    }
}
