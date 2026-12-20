#include <cmath>

#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/tensor/ops/reduction.h"

#ifdef PLAMATRIX_WITH_CUDA
namespace plamatrix::internal::tensorops
{
    bool rangeCuda(const Tensor& input, double lower, double upper);
}
#endif

namespace plamatrix::v1
{
    namespace
    {
        template <typename T>
        bool rangeCpu(const Tensor& input, double lower, double upper)
        {
            const auto* x = input.data_ptr<T>();
            for (Index y = 0; y < input.size(0); ++y)
            {
                const auto* row = x + y * input.stride(0);
                for (Index i = 0; i < input.size(1); ++i)
                {
                    const double value = row[i * input.stride(1)];
                    if (!(value >= lower && value <= upper)) return false;
                }
            }
            return true;
        }
    }

    bool all_in_range(const Tensor& input, double lower, double upper)
    {
        if (!input.defined() || (input.dtype() != kFloat32 && input.dtype() != kFloat64) ||
            (!input.is_cpu() && !input.is_cuda()) || !std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
            throw std::invalid_argument("all_in_range requires CPU/CUDA floats and ordered finite bounds");
        if (input.numel() == 0) return true;
        // Keep row pitch and the logical origin of a two-dimensional ROI.
        const auto rows = input.dim() == 2 ? input : input.contiguous().view({1, input.numel()});
        auto& context = *internal::tensor::Access::storage(rows).context;
        std::lock_guard<std::recursive_mutex> lock(context.mutex);
#ifdef PLAMATRIX_WITH_CUDA
        if (rows.is_cuda()) return internal::tensorops::rangeCuda(rows, lower, upper);
#endif
        return rows.dtype() == kFloat32 ? rangeCpu<float>(rows, lower, upper) : rangeCpu<double>(rows, lower, upper);
    }
}
