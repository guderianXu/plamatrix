target_sources(plamatrix PRIVATE batch.cpp job.cpp cpu.cpp stream.cpp)
if(PLAMATRIX_WITH_CUDA)
    target_sources(plamatrix PRIVATE cuda.cu)
endif()
