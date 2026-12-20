#pragma once

#include <memory>
#include <utility>

#include "plamatrix/internal/device/device_matrix.h"
#ifdef PLAMATRIX_WITH_CUDA
#include "plamatrix/internal/dense/dense_storage.h"
#endif

namespace plamatrix::internal::detail
{
    template <typename Scalar> class GpuStorage
    {
    public:
#ifdef PLAMATRIX_WITH_CUDA
        explicit GpuStorage(DenseStorage<Scalar, Device::GPU>&& value)
            : selectedBackend(Backend::Cuda),
              cudaMatrix(std::make_unique<DenseStorage<Scalar, Device::GPU>>(std::move(value)))
        {
        }
#endif

        GpuStorage(Backend backend, ResidentMatrix<Scalar>&& value)
            : selectedBackend(backend), portableMatrix(std::make_unique<ResidentMatrix<Scalar>>(std::move(value)))
        {
        }

        Backend selectedBackend = Backend::Cpu;
#ifdef PLAMATRIX_WITH_CUDA
        std::unique_ptr<DenseStorage<Scalar, Device::GPU>> cudaMatrix;
#endif
        std::unique_ptr<ResidentMatrix<Scalar>> portableMatrix;
    };
} // namespace plamatrix::internal::detail
