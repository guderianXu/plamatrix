include_guard(GLOBAL)

# Keep an operator's shader beside its numerical implementation. Output remains
# in the common runtime/install directory used by the Vulkan backend.
function(plamatrix_add_operator_vulkan_shader shader_name source_file)
    cmake_parse_arguments(OP "" "" "DEFINITIONS;DEPENDS" ${ARGN})
    if(NOT PLAMATRIX_WITH_VULKAN)
        return()
    endif()
    if(NOT shader_name MATCHES "^[a-z][a-z0-9_]*$")
        message(FATAL_ERROR "Invalid PlaMatrix operator shader name: ${shader_name}")
    endif()
    get_filename_component(shader_input "${source_file}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${shader_input}")
        message(FATAL_ERROR "Missing PlaMatrix operator shader: ${shader_input}")
    endif()
    set(shader_target "plamatrix_shader_${shader_name}")
    if(TARGET "${shader_target}")
        message(FATAL_ERROR "Duplicate PlaMatrix operator shader: ${shader_name}")
    endif()
    set(shader_directory "${PROJECT_BINARY_DIR}/vulkan-shaders")
    set(shader_output "${shader_directory}/${shader_name}.spv")
    set(shader_definitions)
    foreach(definition IN LISTS OP_DEFINITIONS)
        list(APPEND shader_definitions "-D${definition}")
    endforeach()
    add_custom_command(
        OUTPUT "${shader_output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${shader_directory}"
        COMMAND ${PLAMATRIX_GLSLANG_VALIDATOR} -V --target-env vulkan1.1 ${shader_definitions} "${shader_input}" -o "${shader_output}"
        DEPENDS "${shader_input}" ${OP_DEPENDS}
        VERBATIM)
    add_custom_target("${shader_target}" DEPENDS "${shader_output}")
    add_dependencies(plamatrix "${shader_target}")
    set_property(TARGET plamatrix APPEND PROPERTY PLAMATRIX_OPERATOR_SHADERS "${shader_output}")
endfunction()
