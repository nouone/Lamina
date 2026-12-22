# The glimmer-turbo engine for Lamina: a DLL that puts turbo's server core behind Lamina's engine socket
# (include/lamina/engine_socket.h). Turbo's source tree is included from outside (TURBO_SOURCE_DIR) and its build files
# are not edited; build.ps1 beside this file makes that tree and applies lamina-hooks.patch to it.
cmake_minimum_required(VERSION 3.21)
project(lamina_glimmer_turbo C CXX)

set(TURBO_SOURCE_DIR "" CACHE PATH "turbo's patched llama.cpp tree")
if(NOT EXISTS "${TURBO_SOURCE_DIR}/tools/server/server-context.h")
    message(FATAL_ERROR "TURBO_SOURCE_DIR must name turbo's patched llama.cpp tree (build.ps1 makes it)")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)

# what turbo's tree builds by itself when it is the top project; here it is a part of this one
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
foreach(off TESTS EXAMPLES APP UI)
    set(LLAMA_BUILD_${off} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${TURBO_SOURCE_DIR} turbo EXCLUDE_FROM_ALL)

# lamina-hooks.patch's lines in the server core, and what they include
target_compile_definitions(server-context PRIVATE LAMINA_HOOKS)
target_include_directories(server-context PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# its URL checks use turbo's own httplib, which its server's DLL links
target_link_libraries(server-context PUBLIC vendor::cpp-httplib)

file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/TURBO_VERSION TURBO_VERSION LIMIT_COUNT 1)
add_library(lamina-glimmer-turbo SHARED adapter.cpp)
target_compile_definitions(lamina-glimmer-turbo PRIVATE TURBO_VERSION="${TURBO_VERSION}")
target_include_directories(lamina-glimmer-turbo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${TURBO_SOURCE_DIR}/tools/server ${TURBO_SOURCE_DIR}/tools/mtmd)
target_link_libraries(lamina-glimmer-turbo PRIVATE server-context llama-common mtmd llama ggml)

add_executable(socket-probe probe.cpp)
target_include_directories(socket-probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
