cmake_minimum_required(VERSION 3.18)
project(plato_duplex_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Pass -DLLAMA_CPP_DIR=/path/to/llama.cpp (pre-built or fetched)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source tree")
set(LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build" CACHE PATH "Path to built llama.cpp binaries/libs")

if(NOT LLAMA_CPP_DIR)
  message(FATAL_ERROR "Set -DLLAMA_CPP_DIR=/path/to/llama.cpp")
endif()

add_executable(duplex_llama_bridge duplex_llama_bridge.cpp)
target_include_directories(duplex_llama_bridge PRIVATE
  "${LLAMA_CPP_DIR}/include"
  "${LLAMA_CPP_DIR}/ggml/include"
)
find_library(LLAMA_LIB NAMES llama PATHS "${LLAMA_BUILD_DIR}/src" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/src/Release" REQUIRED)
find_library(GGML_LIB NAMES ggml PATHS "${LLAMA_BUILD_DIR}/ggml/src" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/ggml/src/Release" REQUIRED)
find_library(GGML_BASE_LIB NAMES ggml-base PATHS "${LLAMA_BUILD_DIR}/ggml/src" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/ggml/src/Release" REQUIRED)
target_link_libraries(duplex_llama_bridge PRIVATE "${LLAMA_LIB}" "${GGML_LIB}" "${GGML_BASE_LIB}")
