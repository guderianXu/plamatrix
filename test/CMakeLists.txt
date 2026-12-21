add_executable(plamatrix_tests
    test_main.cpp
    unit/core/allocator_test.cpp
    unit/core/checked_math_test.cpp
    unit/core/device_matrix_test.cpp
    unit/core/parallel_test.cpp
    unit/core/type_contract_test.cpp
    unit/core/execution_context_test.cpp
    unit/core/error_test.cpp
    unit/core/capabilities_test.cpp
    unit/device/device_residency_test.cpp
    unit/dense/dense_matrix_test.cpp
    unit/dense/eigen_core_compatibility_test.cpp
    unit/dense/eigen_style_api_test.cpp
    unit/dense/eigen_style_extended_test.cpp
    unit/dense/matrix_structured_views_test.cpp
    unit/dense/matrix_reductions_cwise_test.cpp
    unit/dense/dense_decompositions_test.cpp
    unit/dense/small_inverse_test.cpp
    unit/dense/matrix_expression_test.cpp
    unit/dense/matrix_map_test.cpp
    unit/dense/self_adjoint_eigen_solver_test.cpp
    unit/dense/matrix_view_test.cpp
    unit/geometry/geometry_test.cpp
    unit/dense/dense_ops_test.cpp
    unit/dense/elementwise_test.cpp
    unit/ops/gemm_test.cpp
    unit/ops/decomposition_test.cpp
    unit/ops/solver_test.cpp
    unit/ops/point_cloud_test.cpp
    integration/cpu_gpu_consistency_test.cpp
    integration/no_cuda_behavior_test.cpp
    integration/point_cloud_workflow_test.cpp
    integration/numpy_reference_test.cpp
    unit/vulkan/cooperative_matrix_fallback_test.cpp
)
target_link_libraries(plamatrix_tests PRIVATE plamatrix GTest::gtest)
add_test(NAME PlaMatrix.PublicApiBoundary
    COMMAND ${CMAKE_COMMAND}
        -S "${CMAKE_CURRENT_SOURCE_DIR}/public_api_contract"
        -B "${CMAKE_CURRENT_BINARY_DIR}/public_api_contract"
        -G "${CMAKE_GENERATOR}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DPLAMATRIX_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_include_directories(plamatrix_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(plamatrix_tests PRIVATE
    TEST_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/reference"
)

include(GoogleTest)

add_executable(plamatrix_tensor_tests
    unit/tensor/tensor_test.cpp
    unit/tensor/interop_test.cpp
    unit/tensor/uint16_test.cpp
    unit/tensor/tensor_alignment_test.cpp
    unit/tensor/topk_test.cpp
    unit/tensor/ordering_test.cpp
    unit/tensor/distance_test.cpp
    unit/tensor/range_test.cpp
    unit/tensor/candidates_test.cpp
    unit/tensor/cuda_compaction_test.cpp
    unit/tensor/ordered_reduction_test.cpp
    unit/tensor/batch_test.cpp
    unit/tensor/block_extrema_test.cpp
    unit/tensor/cuda_scatter_test.cpp
    unit/tensor/cuda_cast_test.cpp
    unit/tensor/cuda_scalar_test.cpp
    unit/tensor/cuda_frontend_test.cpp
    unit/tensor/cuda_collection_test.cpp
    unit/tensor/cuda_pooling_test.cpp
    unit/tensor/native_fill_transfer_test.cpp
    unit/tensor/primitives_test.cpp
    unit/tensor/boundary_test.cpp
    unit/tensor/linalg_batch_test.cpp
    unit/tensor/parallel_ops_test.cpp
    unit/tensor/cuda_pool_test.cpp
    unit/tensor/cuda_cache_test.cpp
    unit/tensor/cuda_small_cache_test.cpp
    unit/tensor/cpu_pool_test.cpp
    unit/tensor/residency_test.cpp
    unit/nn/convolution_test.cpp)
target_link_libraries(plamatrix_tensor_tests PRIVATE plamatrix GTest::gtest_main)
add_test(NAME plamatrix.TensorCpuLegacyAllocator COMMAND plamatrix_tensor_tests
    "--gtest_filter=*Primitives*:*TensorResidency*:*ParallelOps*:*Conv2d*:TensorCpuPool.*")
set_tests_properties(plamatrix.TensorCpuLegacyAllocator PROPERTIES
    ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_CPU_POOL=1;OMP_NUM_THREADS=4;PLAMATRIX_VULKAN_SHADER_DIR=${PROJECT_BINARY_DIR}/vulkan-shaders")
if(PLAMATRIX_WITH_CUDA)
    add_test(NAME plamatrix.TensorLegacyFillTransfer COMMAND plamatrix_tensor_tests
        "--gtest_filter=*NativeFillTransfer*:*TensorResidency*")
    set_tests_properties(plamatrix.TensorLegacyFillTransfer PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_DEVICE_FILL=1;PLAMATRIX_TENSOR_DISABLE_VIEW_TRANSFER=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaSynchronousAllocations COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaCache*:*TensorBatchTest*:*BlockExtrema*")
    set_tests_properties(plamatrix.TensorCudaSynchronousAllocations PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_SYNC_ALLOCATIONS=1;PLAMATRIX_TENSOR_EXACT_CACHE=1")
    add_test(NAME plamatrix.TensorCudaGenericPooling COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaPooling*:*Candidates*")
    set_tests_properties(plamatrix.TensorCudaGenericPooling PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_TILED_POOL=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaLegacyCollection COMMAND plamatrix_tensor_tests
        "--gtest_filter=TensorCudaCollection.*:TensorCudaCompaction.*:*Candidates*")
    set_tests_properties(plamatrix.TensorCudaLegacyCollection PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_MAPPED_COUNT=1;PLAMATRIX_TENSOR_DISABLE_INLINE_COORDINATES=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaCopiedCollectionCount COMMAND plamatrix_tensor_tests
        "--gtest_filter=TensorCudaCollection.*:TensorCudaCompaction.*:*Candidates*")
    set_tests_properties(plamatrix.TensorCudaCopiedCollectionCount PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_MAPPED_STATUS=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaGenericPad COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaFrontends*:*Primitives*Pad*")
    set_tests_properties(plamatrix.TensorCudaGenericPad PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_FAST_PAD=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaGenericPredicates COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaFrontends*:*Candidates*")
    set_tests_properties(plamatrix.TensorCudaGenericPredicates PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_SCALAR_PREDICATES=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaNoReadyCache COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaCache*:*TensorCudaSmallCache*:*TensorCudaScalar*:*TensorCudaCast*:*TensorResidency*:TensorCudaPool.*:*TensorBatch*")
    set_tests_properties(plamatrix.TensorCudaNoReadyCache PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_READY_CACHE=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaNoSmallCache COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaCache*:*TensorCudaSmallCache*:*Primitives*:*ParallelOps*:*TensorResidency*:TensorCudaPool.*")
    set_tests_properties(plamatrix.TensorCudaNoSmallCache PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_SMALL_CACHE=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaLegacyScalars COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScalar*:*Primitives*:*TensorResidency*")
    set_tests_properties(plamatrix.TensorCudaLegacyScalars PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_INLINE_SCALARS=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaLegacyCast COMMAND plamatrix_tensor_tests
        "--gtest_filter=TensorCudaCast.*:*TensorResidency*:*Alignment*Conversions*:*Alignment*Copy*")
    set_tests_properties(plamatrix.TensorCudaLegacyCast PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_FAST_CAST=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaCopiedCastStatus COMMAND plamatrix_tensor_tests
        "--gtest_filter=TensorCudaCast.*:*TensorResidency*")
    set_tests_properties(plamatrix.TensorCudaCopiedCastStatus PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_MAPPED_STATUS=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaExistingCast COMMAND plamatrix_tensor_tests
        "--gtest_filter=TensorCudaCast.*:*TensorResidency*")
    set_tests_properties(plamatrix.TensorCudaExistingCast PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_FRESH_CAST=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaWarpScatter COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*Scatter*:*ParallelOps*IndexValidation*")
    set_tests_properties(plamatrix.TensorCudaWarpScatter PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_COUNTING_SCATTER=1;PLAMATRIX_TENSOR_DISABLE_SORTED_SCATTER=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaLegacyHistogram COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*Scatter*:*ParallelOps*IndexValidation*")
    set_tests_properties(plamatrix.TensorCudaLegacyHistogram PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_COUNTING_SCATTER=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaClearedScatterStatus COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*Scatter*:*ParallelOps*IndexValidation*")
    set_tests_properties(plamatrix.TensorCudaClearedScatterStatus PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_SCATTER_EPOCH=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaScatterMetadata COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*Scatter*:*ParallelOps*IndexValidation*")
    set_tests_properties(plamatrix.TensorCudaScatterMetadata PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_SCATTER_FRONTEND=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaUploadedMetadata COMMAND plamatrix_tensor_tests
        "--gtest_filter=*OrderedReduction*:*Primitives*:*ParallelOps*")
    set_tests_properties(plamatrix.TensorCudaUploadedMetadata PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_INLINE_METADATA=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaStagedScatter COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*Scatter*:*ParallelOps*IndexValidation*")
    set_tests_properties(plamatrix.TensorCudaStagedScatter PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_DIRECT_SCATTER=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaUnfusedScatter COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*Scatter*:*ParallelOps*IndexValidation*")
    set_tests_properties(plamatrix.TensorCudaUnfusedScatter PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_FUSED_SCATTER=1;OMP_NUM_THREADS=4")
    add_test(NAME plamatrix.TensorCudaCopiedIndexStatus COMMAND plamatrix_tensor_tests
        "--gtest_filter=*TensorCudaScatter*:*ParallelOps*:TensorCudaPool.*")
    set_tests_properties(plamatrix.TensorCudaCopiedIndexStatus PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_MAPPED_STATUS=1;OMP_NUM_THREADS=4;PLAMATRIX_VULKAN_SHADER_DIR=${PROJECT_BINARY_DIR}/vulkan-shaders")
    add_test(NAME plamatrix.TensorCudaLegacyAllocator COMMAND plamatrix_tensor_tests
        "--gtest_filter=*Primitives*:*TensorResidency*:*ParallelOps*:TensorCudaPool.*:TensorCudaCompaction.*:*TensorCudaScatter*")
    set_tests_properties(plamatrix.TensorCudaLegacyAllocator PROPERTIES
        ENVIRONMENT "PLAMATRIX_TENSOR_DISABLE_CUDA_POOL=1")
endif()
gtest_discover_tests(plamatrix_tensor_tests TEST_PREFIX plamatrix. DISCOVERY_MODE PRE_TEST
    PROPERTIES ENVIRONMENT "PLAMATRIX_VULKAN_SHADER_DIR=${PROJECT_BINARY_DIR}/vulkan-shaders")
if(PLAMATRIX_WITH_VULKAN)
    add_test(NAME plamatrix.TensorVulkanNoInt64 COMMAND plamatrix_tensor_tests
        "--gtest_filter=*Primitives*:*TensorResidency*:*ParallelOps*:*TensorBoundary*")
    set_tests_properties(plamatrix.TensorVulkanNoInt64 PROPERTIES ENVIRONMENT
        "PLAMATRIX_VULKAN_SHADER_DIR=${PROJECT_BINARY_DIR}/vulkan-shaders;PLAMATRIX_VULKAN_DISABLE_SHADER_INT64=1")
endif()
add_dependencies(plamatrix_tests plamatrix_tensor_tests)

gtest_discover_tests(plamatrix_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
    PROPERTIES SKIP_RETURN_CODE 77
)

add_executable(plamatrix_fixed_allocation_tests unit/dense/fixed_allocation_test.cpp)
target_link_libraries(plamatrix_fixed_allocation_tests PRIVATE plamatrix GTest::gtest_main)
gtest_discover_tests(plamatrix_fixed_allocation_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)
add_dependencies(plamatrix_tests plamatrix_fixed_allocation_tests)

add_executable(plamatrix_opencl_tests
    unit/opencl/iterative_solver_opencl_test.cpp
    unit/opencl/opencl_runtime_test.cpp
)
target_link_libraries(plamatrix_opencl_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_opencl_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_opencl_tests)

if(PLAMATRIX_WITH_VULKAN)
    add_executable(plamatrix_vulkan_tests
        unit/vulkan/block_schur_vulkan_test.cpp
        unit/vulkan/cooperative_matrix_test.cpp
        unit/vulkan/vulkan_runtime_test.cpp
    )
    target_link_libraries(plamatrix_vulkan_tests PRIVATE plamatrix GTest::gtest_main)
    gtest_discover_tests(plamatrix_vulkan_tests
        TEST_PREFIX plamatrix.
        DISCOVERY_MODE PRE_TEST)
    add_dependencies(plamatrix_tests plamatrix_vulkan_tests)
endif()

set(PLAMATRIX_SPARSE_TEST_SOURCES
    unit/sparse/eigen_style_sparse_test.cpp
    unit/sparse/sparse_direct_solver_test.cpp
    unit/sparse/sparse_mature_api_test.cpp
    unit/sparse/csr_matrix_test.cpp
    unit/sparse/iterative_solver_test.cpp
    unit/sparse/sparse_ops_test.cpp
)
if(PLAMATRIX_USE_FLOAT)
    list(APPEND PLAMATRIX_SPARSE_TEST_SOURCES unit/sparse/coo_matrix_test.cpp)
endif()

add_executable(plamatrix_sparse_tests ${PLAMATRIX_SPARSE_TEST_SOURCES})
target_link_libraries(plamatrix_sparse_tests PRIVATE plamatrix GTest::gtest_main)
if(PLAMATRIX_WITH_CUDA)
    target_compile_definitions(plamatrix PRIVATE PLAMATRIX_ITERATIVE_SOLVER_TEST_HOOKS=1)
    target_compile_definitions(
        plamatrix_sparse_tests PRIVATE PLAMATRIX_ITERATIVE_SOLVER_TEST_HOOKS=1)
    target_include_directories(
        plamatrix_sparse_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/sparse)
endif()

gtest_discover_tests(plamatrix_sparse_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_sparse_tests)

add_executable(plamatrix_reduction_tests
    unit/ops/reduction_test.cpp
)
target_link_libraries(plamatrix_reduction_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_reduction_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_reduction_tests)

add_executable(plamatrix_indexing_tests
    unit/ops/indexing_cuda_rows_test.cpp
    unit/ops/indexing_cuda_test.cpp
    unit/ops/indexing_no_cuda_test.cpp
    unit/ops/indexing_test.cpp
    unit/ops/indexing_test_utils.h
    unit/ops/indexing_workspace_test.cpp
)
target_link_libraries(plamatrix_indexing_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_indexing_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_indexing_tests)

add_executable(plamatrix_grouping_tests
    unit/ops/grouping_cuda_test.cpp
    unit/ops/grouping_test.cpp
)
target_link_libraries(plamatrix_grouping_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_grouping_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_grouping_tests)

add_executable(plamatrix_small_matrix_tests
    unit/ops/small_matrix_async_test.cpp
    unit/ops/small_matrix_cuda_test.cpp
    unit/ops/small_matrix_extreme_test.cpp
    unit/ops/small_matrix_workspace_test.cpp
    unit/ops/small_matrix_test.cpp
)
target_link_libraries(plamatrix_small_matrix_tests PRIVATE plamatrix GTest::gtest_main)
if(PLAMATRIX_WITH_CUDA)
    target_compile_definitions(plamatrix PRIVATE PLAMATRIX_SMALL_MATRIX_TEST_HOOKS=1)
    target_compile_definitions(
        plamatrix_small_matrix_tests PRIVATE PLAMATRIX_SMALL_MATRIX_TEST_HOOKS=1)
    target_include_directories(
        plamatrix_small_matrix_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/ops)
endif()

gtest_discover_tests(plamatrix_small_matrix_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_small_matrix_tests)

add_executable(plamatrix_optimization_tests
    unit/optimization/block_schur_test.cpp
)
target_link_libraries(plamatrix_optimization_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_optimization_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_optimization_tests)

add_executable(plamatrix_statistics_tests
    unit/ops/statistics_cuda_test.cpp
    unit/ops/statistics_test.cpp
)
target_link_libraries(plamatrix_statistics_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_statistics_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

add_dependencies(plamatrix_tests plamatrix_statistics_tests)

add_executable(plamatrix_vector_tests
    unit/ops/vector_test.cpp
)
target_link_libraries(plamatrix_vector_tests PRIVATE plamatrix GTest::gtest_main)

gtest_discover_tests(plamatrix_vector_tests
    TEST_PREFIX plamatrix.
    DISCOVERY_MODE PRE_TEST
)

if(PLAMATRIX_WITH_EIGEN_REFERENCE)
    target_sources(plamatrix_tests PRIVATE integration/eigen_reference_test.cpp)
    target_link_libraries(plamatrix_tests PRIVATE Eigen3::Eigen)
endif()
