target_sources(plamatrix PRIVATE
    device.cpp
    storage.cpp
    cpu_pool.cpp
    shape.cpp
    tensor.cpp
    conversion.cpp
    factories.cpp)
target_sources(plamatrix PRIVATE views.cpp)
if(PLAMATRIX_WITH_CUDA)
    target_sources(plamatrix PRIVATE cuda_pool.cpp cuda_cache.cpp cuda_status.cpp)
endif()
