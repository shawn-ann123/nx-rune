cmake_minimum_required(VERSION 3.22.0)

set(lib_name NNdetect)

include(CheckLanguage)
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include /usr/local/include
    PATH_SUFFIXES aarch64-linux-gnu x86_64-linux-gnu)
find_library(TENSORRT_LIBRARY nvinfer REQUIRED)
find_library(TENSORRT_ONNX_PARSER_LIBRARY nvonnxparser REQUIRED)
if(NOT TENSORRT_INCLUDE_DIR)
    message(FATAL_ERROR "TensorRT headers not found (NvInfer.h). Install libnvinfer-dev.")
endif()

set(NNDETECT_HAS_CUDA_PREPROCESS 0)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            # Jetson Orin (JetPack 6 / CUDA 12.x) is sm_87; override CMake 3.22's default 52.
            set(CMAKE_CUDA_ARCHITECTURES 87)
        else()
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
    endif()
    # Keep the CUDA kernel in a separate static object library using C++17/CUDA17
    # so CMake 3.22 does not try to enable unsupported CUDA20 flags.
    add_library(${lib_name}_cuda_preprocess STATIC src/preprocess_kernel.cu)
    set_target_properties(${lib_name}_cuda_preprocess PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
    set(NNDETECT_HAS_CUDA_PREPROCESS 1)
    message(STATUS "[NNdetect] CUDA fused preprocess kernel ENABLED (arch=${CMAKE_CUDA_ARCHITECTURES})")
else()
    message(WARNING "[NNdetect] CUDA compiler not found; falling back to CPU preprocess")
endif()

add_library(${lib_name}_lib SHARED src/NNDetector.cpp)
target_compile_features(${lib_name}_lib PRIVATE cxx_std_20)
target_compile_definitions(${lib_name}_lib PRIVATE RP_HAS_CUDA_PREPROCESS=${NNDETECT_HAS_CUDA_PREPROCESS})
target_include_directories(${lib_name}_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/config
)
target_include_directories(${lib_name}_lib PRIVATE ${TENSORRT_INCLUDE_DIR})
target_link_libraries(
    ${lib_name}_lib
    PRIVATE
        app_interface_lib
        class_loader_lib
        config_loader_lib
        google_logger_lib
        img_viz_lib
        CUDA::cudart
        ${TENSORRT_LIBRARY}
        ${TENSORRT_ONNX_PARSER_LIBRARY}
        opencv_core
        opencv_imgproc
)
if(NNDETECT_HAS_CUDA_PREPROCESS)
    target_link_libraries(${lib_name}_lib PRIVATE ${lib_name}_cuda_preprocess)
endif()
