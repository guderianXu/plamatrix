target_sources(plamatrix PRIVATE
    convolution.cpp
    dispatch.cpp
    cpu/convolution.cpp
    cpu/direct.cpp)

if(PLAMATRIX_WITH_CUDA)
    target_sources(plamatrix PRIVATE cuda/convolution.cu cuda/direct.cu)
endif()

if(PLAMATRIX_WITH_OPENCL)
    target_sources(plamatrix PRIVATE opencl/convolution.cpp)
endif()

if(PLAMATRIX_WITH_VULKAN)
    target_sources(plamatrix PRIVATE vulkan/convolution.cpp)
    plamatrix_add_operator_vulkan_shader(ops_conv2d vulkan/conv2d.comp)
endif()
