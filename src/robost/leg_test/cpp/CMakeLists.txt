cmake_minimum_required(VERSION 3.16)
project(robost_leg_test_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

add_library(robstride STATIC robstride.cpp)
target_include_directories(robstride PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(can_bench can_bench.cpp)
target_link_libraries(can_bench robstride)

add_executable(test_robstride test_robstride.cpp)
target_link_libraries(test_robstride robstride)

enable_testing()
add_test(NAME robstride_frames COMMAND test_robstride)

add_executable(fake_motors fake_motors.cpp)
target_link_libraries(fake_motors robstride)
