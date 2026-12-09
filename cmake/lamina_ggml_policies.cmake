# The first step of ggml's project() (CMAKE_PROJECT_ggml_INCLUDE_BEFORE, CMakeLists.txt), in ggml's policy scope.
# Its project() enables ASM, which it compiles nothing in under MSVC: CMake 4.1's CMP0194 unset warns there, and NEW
# finds no assembler (cl no longer counts).
if(POLICY CMP0194)
  cmake_policy(SET CMP0194 OLD)
endif()
