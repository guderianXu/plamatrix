#pragma once

#include <exception>
#include "plamatrix/tensor/batch.h"

namespace plamatrix::internal::batch
{
    struct Command
    {
        std::size_t a, b, out;
        bool multiply;
    };
    struct Work
    {
        std::vector<Tensor> values;
        std::vector<Tensor> outputs;
        std::vector<Command> commands;
    };
    /// Owns the device completion resource; wait must drain even partially submitted work on failure.
    struct Completion
    {
        virtual ~Completion() = default;
        virtual bool ready() const = 0;
        virtual void wait() = 0;
    };
    struct Access
    {
        // Retain all submitted resources until completion, including failed/cancelled jobs.
        static TensorBatchJob make(Work work, std::shared_ptr<Completion> completion, std::exception_ptr error = {});
    };
    TensorBatchJob submit(Work work);
    void cpu(Work& work);
#ifdef PLAMATRIX_WITH_CUDA
    std::shared_ptr<Completion> cuda(Work& work);
#endif
} // namespace plamatrix::internal::batch
