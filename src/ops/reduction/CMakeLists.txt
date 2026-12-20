target_sources(plamatrix PRIVATE reduction.cpp ordered.cpp range.cpp cpu.cpp)
if(PLAMATRIX_WITH_CUDA)
    target_sources(plamatrix PRIVATE cuda.cu range.cu)
endif()
