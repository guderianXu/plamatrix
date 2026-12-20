target_sources(plamatrix PRIVATE solve.cpp)
if(PLAMATRIX_WITH_CUDA)
    target_sources(plamatrix PRIVATE cuda.cu)
endif()
