if(PLAMATRIX_WITH_CUDA)
    if(PLAMATRIX_USE_DOUBLE)
        add_executable(plamatrix_resident_pcg_benchmark resident_pcg_benchmark.cpp)
        target_link_libraries(plamatrix_resident_pcg_benchmark PRIVATE plamatrix)
    endif()
    add_executable(plamatrix_benchmark
        main.cpp
        benchmark_cases.cpp
        benchmark_cases.cu
        release1_cases.cpp
        release1_cases.cu
        release3_cases.cpp
        release3_cases.cu
        report_writer.cpp
    )
    target_include_directories(plamatrix_benchmark PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(plamatrix_benchmark PRIVATE plamatrix)
else()
    add_executable(plamatrix_benchmark
        main.cpp
        benchmark_cases.cpp
        release1_cases.cpp
        release3_cases.cpp
        report_writer.cpp
    )
    target_include_directories(plamatrix_benchmark PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(plamatrix_benchmark PRIVATE plamatrix)
    target_compile_definitions(plamatrix_benchmark PRIVATE PLAMATRIX_NO_CUDA=1)
endif()

if(PLAMATRIX_WITH_EIGEN_REFERENCE AND PLAMATRIX_USE_DOUBLE)
    add_executable(plamatrix_eigen_compare eigen_compare.cpp)
    target_link_libraries(plamatrix_eigen_compare PRIVATE plamatrix Eigen3::Eigen)
    if(PLAMATRIX_BUILD_TESTS)
        add_test(
            NAME plamatrix_eigen_compare_smoke
            COMMAND plamatrix_eigen_compare --size 32 --warmup 0 --trials 1)
        set_tests_properties(plamatrix_eigen_compare_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "gemm,32,plamatrix")
    endif()
elseif(PLAMATRIX_WITH_EIGEN_REFERENCE)
    message(STATUS "Eigen comparison benchmark disabled because PLAMATRIX_USE_DOUBLE=OFF")
endif()

if(PLAMATRIX_USE_FLOAT AND PLAMATRIX_USE_DOUBLE)
    add_executable(plamatrix_tensor_linalg_benchmark tensor_linalg_benchmark.cpp)
    target_link_libraries(plamatrix_tensor_linalg_benchmark PRIVATE plamatrix)
endif()

add_executable(plamatrix_ordering_benchmark tensor_ordering_benchmark.cpp)
target_link_libraries(plamatrix_ordering_benchmark PRIVATE plamatrix)

add_executable(plamatrix_expression_benchmark matrix_expression_benchmark.cpp)
target_link_libraries(plamatrix_expression_benchmark PRIVATE plamatrix)

add_executable(plamatrix_dense_backend_benchmark dense_backend_benchmark.cpp)
target_link_libraries(plamatrix_dense_backend_benchmark PRIVATE plamatrix)

if(PLAMATRIX_WITH_VULKAN)
    add_executable(plamatrix_backend_compare backend_compare.cpp)
    target_sources(plamatrix_backend_compare PRIVATE backend_scenarios.cpp)
    target_link_libraries(plamatrix_backend_compare PRIVATE plamatrix)
    target_include_directories(plamatrix_backend_compare PRIVATE ${PROJECT_SOURCE_DIR})

    add_executable(plamatrix_cooperative_matrix_benchmark cooperative_matrix_benchmark.cpp)
    target_link_libraries(plamatrix_cooperative_matrix_benchmark PRIVATE plamatrix)

    add_executable(plamatrix_schur_backend_benchmark schur_backend_benchmark.cpp)
    target_link_libraries(plamatrix_schur_backend_benchmark PRIVATE plamatrix)
endif()

if(PLAMATRIX_BUILD_TESTS)
    add_executable(plamatrix_backend_scenarios_test
        backend_scenarios.cpp
        backend_scenarios_test.cpp
    )
    target_include_directories(plamatrix_backend_scenarios_test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(plamatrix_backend_scenarios_test PRIVATE plamatrix GTest::gtest_main)
    add_test(NAME plamatrix_backend_scenarios COMMAND plamatrix_backend_scenarios_test)

    add_executable(plamatrix_benchmark_report_test
        report_writer_test.cpp
        report_writer.cpp
    )
    target_include_directories(plamatrix_benchmark_report_test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(plamatrix_benchmark_report_test PRIVATE plamatrix GTest::gtest_main)
    add_test(NAME plamatrix_benchmark_report_schema COMMAND plamatrix_benchmark_report_test)

    foreach(case_name IN ITEMS
            elementwise reduction compact eigh3x3_batch
            coo_to_csr spmv spmm cg pcg)
        add_test(
            NAME plamatrix_benchmark_registers_${case_name}
            COMMAND plamatrix_benchmark --mode cpu --size tiny --case ${case_name}
                --output ${CMAKE_CURRENT_BINARY_DIR}/${case_name}_smoke.md
        )
        set_tests_properties(plamatrix_benchmark_registers_${case_name} PROPERTIES
            PASS_REGULAR_EXPRESSION "${case_name} cpu_serial_total_ms=[0-9]+(\\.[0-9]+)?"
        )
    endforeach()
endif()
