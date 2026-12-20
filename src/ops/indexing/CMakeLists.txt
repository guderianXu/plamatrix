target_sources(plamatrix PRIVATE indexing.cpp padding.cpp cpu.cpp gather_cpu.cpp)
if(PLAMATRIX_WITH_CUDA)
    target_sources(plamatrix PRIVATE cuda.cu gather_cuda.cu padding_cuda.cu)
endif()
