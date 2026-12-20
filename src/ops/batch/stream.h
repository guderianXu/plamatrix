#pragma once

#include <functional>
#include "plamatrix/internal/ops/batch.h"
#include "plamatrix/tensor/ops/distance.h"
#ifdef PLAMATRIX_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

namespace plamatrix::internal::batch
{
    struct StreamAccess
    {
#ifdef PLAMATRIX_WITH_CUDA
        using Launch = std::function<void(Work&, cudaStream_t)>;
        static TensorBatchJob enqueue(const TensorStream& stream, Work work, const Launch& launch,
                                      std::function<void()> finish = {});
#endif
    };
#ifdef PLAMATRIX_WITH_CUDA
    void executeCuda(Work& work, cudaStream_t stream);
#endif
}
