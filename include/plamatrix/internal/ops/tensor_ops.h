#pragma once
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::tensorops
{
    enum class Kind : std::int32_t { Elementwise, Pad, Gather, Reduce, Scatter, Matmul, Solve };
    enum class Op : std::int32_t
    {
        Add, Sub, Mul, Div, Neg, Abs, Clamp, Sqrt, Exp, Sin, Cos, Atan2, Floor, Round,
        Remainder, BitXor, BitAnd, LeftShift, RightShift, IsFinite, Copy, Where, Arange, Fill
    };
    struct Parameters
    {
        Index count = 0;
        Index args[8]{};
        Kind kind = Kind::Elementwise;
        std::int32_t op = 0;
    };
    struct Task
    {
        Tensor a, b, c, out, aux;
        std::vector<Index> metadata;
        Parameters parameters;
    };
    ScalarType defaultFloat();
    ScalarType promoted(ScalarType a, ScalarType b);
    bool floating(ScalarType dtype);
    void sameDevice(const Tensor& a, const Tensor& b);
    std::vector<Index> broadcastShape(const std::vector<Index>& a, const std::vector<Index>& b);
    Tensor expanded(const Tensor& input, const std::vector<Index>& shape);
    Tensor scalar(Scalar value, TensorOptions options);
    Tensor wrappedScalar(Scalar value, const Tensor& input);
    Task task(const Tensor& a, const Tensor& b, const Tensor& c, const Tensor& out);
    void run(Task& task);
    void cpu(Task& task);
    void reduceCpu(Task& task);
    void scatterCpu(Task& task);
    bool gatherCpu(Task& task);
    bool blas(Task& task);
#ifdef PLAMATRIX_WITH_CUDA
    void cuda(Task& task);
    void reduceCuda(Task& task, cudaStream_t stream);
    void checkIndicesCuda(const Tensor& index, Index limit);
    bool scatterCuda(Task& task, const Index* metadata, cudaStream_t stream);
    bool scatterCheckedCuda(Tensor& destination, const Tensor& index, const Tensor& source, Index axis);
    bool gatherCuda(Task& task, cudaStream_t stream);
    bool gatherCheckedCuda(const Tensor& input, const Tensor& index, Index axis, bool selection, Tensor& output);
    const Index* cudaMetadata(const Task& task, ReductionWorkspace& overflow, cudaStream_t stream);
#endif
#ifdef PLAMATRIX_WITH_OPENCL
    void openCl(Task& task);
#endif
#ifdef PLAMATRIX_WITH_VULKAN
    void vulkan(Task& task);
#endif
    Tensor materialize(const Tensor& input);
    void copy(const Tensor& source, Tensor& destination);
}
