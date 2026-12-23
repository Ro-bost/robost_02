# The robot program for the Jetson Orin Nano (it builds and runs on the PC too: --fake).
#
#   cmake -S hardware/orin -B hardware/orin/build
#   cmake --build hardware/orin/build -j
#   ctest --test-dir hardware/orin/build
#
# MuJoCo: as the simulation finds it (the `robost` conda env, or -DMUJOCO_DIR=<pip wheel's
# mujoco folder or the release tarball's folder>). The Jetson builds it from the folder
# deploy.sh sends (README.md).
cmake_minimum_required(VERSION 3.16)
project(robost_robot LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# Every file with the same vector flags: Eigen's fixed-size types change their alignment
# with them, and the robot code shares them with the controller library.
option(ROBOST_MPC_NATIVE "Compile with -march=native (for the CPU it builds on)" ON)
if(ROBOST_MPC_NATIVE)
  add_compile_options(-march=native)
endif()

# OSQP / QDLDL sources already on disk, so no download: the ones deploy.sh sends along (the
# Jetson then builds without internet), else the ones the simulation's build fetched (PC).
foreach(_dep osqp qdldl)
  string(TOUPPER ${_dep} _DEP)
  set(_var FETCHCONTENT_SOURCE_DIR_${_DEP})
  if(${_var} AND NOT EXISTS "${${_var}}/CMakeLists.txt")
    unset(${_var} CACHE)  # that folder is gone (a deleted build): look again
  endif()
  foreach(_dir "${REPO_ROOT}/third_party/${_dep}" "${REPO_ROOT}/src/robost/mpc/build/_deps/${_dep}-src")
    if(NOT ${_var} AND EXISTS "${_dir}/CMakeLists.txt")
      set(${_var} "${_dir}" CACHE PATH "" FORCE)
    endif()
  endforeach()
endforeach()

# The controller: the simulation's library, the same code on the robot (no viewer here).
set(ROBOST_MPC_WITH_VIEWER OFF CACHE BOOL "" FORCE)
add_subdirectory("${REPO_ROOT}/src/robost/mpc" mpc)
get_target_property(_mj_lib mujoco::mujoco IMPORTED_LOCATION)
get_filename_component(MUJOCO_LIB_DIR "${_mj_lib}" DIRECTORY)

# RobStride frame encoding / decoding, from the leg test (checked on the real leg).
add_library(robstride STATIC "${REPO_ROOT}/src/robost/leg_test/cpp/robstride.cpp")
target_include_directories(robstride PUBLIC "${REPO_ROOT}/src/robost/leg_test/cpp")

# The bridge firmware's logic: the --fake bridges run it, and its PC test.
add_library(spine_core STATIC ../stm32_spine/src/spine_core.c)
target_include_directories(spine_core PUBLIC ../stm32_spine/src ../common)
set_target_properties(spine_core PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_compile_options(spine_core PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
add_library(robot_hw STATIC
  src/app.cpp
  src/config.cpp
  src/fake_robot.cpp
  src/gamepad.cpp
  src/hardware.cpp
  src/imu_ebimu.cpp
  src/logger.cpp
  src/motors.cpp
  src/robot_model.cpp
  src/rt.cpp
  src/safety.cpp
  src/spine_link.cpp
  tools/session.cpp)
target_include_directories(robot_hw PUBLIC src tools ../common)
target_link_libraries(robot_hw PUBLIC robost_mpc_core robstride spine_core Threads::Threads)
target_compile_options(robot_hw PRIVATE -Wall -Wextra)

set(ROBOT_PROGRAMS rs06_robot spine_test motor_check calibrate imu_test pad_test)
add_executable(rs06_robot src/rs06_robot.cpp)
foreach(_tool spine_test motor_check calibrate imu_test pad_test)
  add_executable(${_tool} tools/${_tool}.cpp)
endforeach()
foreach(_exe ${ROBOT_PROGRAMS})
  target_link_libraries(${_exe} PRIVATE robot_hw)
  target_compile_options(${_exe} PRIVATE -Wall -Wextra)
  set_target_properties(${_exe} PROPERTIES BUILD_RPATH "${MUJOCO_LIB_DIR}")
endforeach()

# Tests: ctest --test-dir hardware/orin/build
enable_testing()
add_executable(test_spine_core ../stm32_spine/test/test_spine_core.c)
target_link_libraries(test_spine_core PRIVATE spine_core)
set_target_properties(test_spine_core PROPERTIES C_STANDARD 11)
add_test(NAME spine_core COMMAND test_spine_core)

add_executable(test_robot_hw tests/test_robot_hw.cpp)
target_link_libraries(test_robot_hw PRIVATE robot_hw)
target_compile_definitions(test_robot_hw PRIVATE
  ROBOT_CONF="${CMAKE_CURRENT_SOURCE_DIR}/config/robot.conf"
  ROBOT_KNEE_CSV="${REPO_ROOT}/assets/robost_hw/knee_linkage.csv")
set_target_properties(test_robot_hw PROPERTIES BUILD_RPATH "${MUJOCO_LIB_DIR}")
add_test(NAME robot_hw COMMAND test_robot_hw)
