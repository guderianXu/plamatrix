# Generate a private table from the exact shader manifest of this build.
file(STRINGS "${MANIFEST}" shaders)
file(WRITE "${OUTPUT}.tmp" "static std::vector<std::uint32_t> embeddedShader(const char* name)\n{\n")
foreach(shader IN LISTS shaders)
    get_filename_component(name "${shader}" NAME_WE)
    file(READ "${shader}" hex HEX)
    string(LENGTH "${hex}" size)
    math(EXPR remainder "${size} % 8")
    if(remainder OR NOT hex MATCHES "^03022307")
        message(FATAL_ERROR "Invalid little-endian SPIR-V module ${shader}")
    endif()
    # SPIR-V consists of 32-bit words. Decode explicitly, independent of host byte order.
    string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u,\n" words "${hex}")
    file(APPEND "${OUTPUT}.tmp"
        "    if (std::strcmp(name, \"${name}\") == 0)\n    {\n"
        "        static constexpr std::uint32_t code[] = {\n${words}        };\n"
        "        return {code, code + sizeof(code) / sizeof(code[0])};\n    }\n")
endforeach()
file(APPEND "${OUTPUT}.tmp" "    throw std::runtime_error(std::string(\"Unknown Vulkan shader \") + name);\n}\n")
file(RENAME "${OUTPUT}.tmp" "${OUTPUT}")
