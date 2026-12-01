cmake_minimum_required(VERSION 3.18)
project(ImageFilterBench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_AUTOMOC ON)

set(OpenCV_DIR "C:/vcpkg/installed/x64-windows/share/opencv4")
set(CMAKE_PREFIX_PATH "C:/vcpkg/installed/x64-windows")

find_package(OpenCV REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Qt6 COMPONENTS Widgets REQUIRED)

add_executable(ImageFilterBench
    main.cpp
    filters_cpu.cpp
    filters_cuda.cu
)

target_include_directories(ImageFilterBench PRIVATE ${OpenCV_INCLUDE_DIRS})

target_link_libraries(ImageFilterBench PRIVATE
    ${OpenCV_LIBS}
    Qt6::Widgets
    OpenMP::OpenMP_CXX
)
