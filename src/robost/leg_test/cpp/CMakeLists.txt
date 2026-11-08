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

add_executable(motor_params motor_params.cpp)
target_link_libraries(motor_params robstride)

add_executable(fake_motors fake_motors.cpp)
target_link_libraries(fake_motors robstride)

# --- leg_run: the swing test's real-time loop (needs Eigen and MuJoCo) ------------------
# MuJoCo: the library in the Python wheel (pip install mujoco==3.11.0, the version that
# exports the plan), or -DMUJOCO_DIR=<dir with libmujoco.so* and include/>.
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT MUJOCO_DIR)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import mujoco, os; print(os.path.dirname(mujoco.__file__))"
      OUTPUT_VARIABLE MUJOCO_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
endif()
file(GLOB MUJOCO_LIBRARY "${MUJOCO_DIR}/libmujoco.so*")
if(TARGET Eigen3::Eigen AND MUJOCO_LIBRARY AND EXISTS "${MUJOCO_DIR}/include/mujoco/mujoco.h")
  list(GET MUJOCO_LIBRARY 0 MUJOCO_LIBRARY)
  add_library(mujoco_lib SHARED IMPORTED)
  set_target_properties(mujoco_lib PROPERTIES
    IMPORTED_LOCATION "${MUJOCO_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_DIR}/include")
  add_executable(leg_run leg_run.cpp)
  target_link_libraries(leg_run robstride Eigen3::Eigen mujoco_lib)
  set_target_properties(leg_run PROPERTIES BUILD_RPATH "${MUJOCO_DIR}")
  message(STATUS "leg_run: MuJoCo ${MUJOCO_LIBRARY}")
else()
  message(WARNING "leg_run skipped: needs Eigen3 (apt install libeigen3-dev) and MuJoCo "
                  "(pip install mujoco==3.11.0, or -DMUJOCO_DIR=...)")
endif()
