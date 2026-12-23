# Cross toolchain: GNU Arm Embedded (arm-none-eabi-gcc) for the Cortex-M4F of the F446.
#
# Found on PATH (Ubuntu: sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi), or
# under ARM_TOOLCHAIN_DIR (Arm's own release unpacked anywhere: the folder holding bin/).
# ARM_EXTRA_FLAGS (environment) is added to compiling and linking, for unusual installs.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(ARM_TOOLCHAIN_DIR "$ENV{ARM_TOOLCHAIN_DIR}" CACHE PATH
    "arm-none-eabi toolchain folder (holding bin/); empty: search PATH")
find_program(ARM_GCC arm-none-eabi-gcc HINTS "${ARM_TOOLCHAIN_DIR}/bin")
if(NOT ARM_GCC)
  message(FATAL_ERROR
    "arm-none-eabi-gcc not found. Install it once:\n"
    "  sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi stlink-tools\n"
    "or unpack Arm's toolchain and pass -DARM_TOOLCHAIN_DIR=<folder holding bin/>.")
endif()
get_filename_component(_arm_bin "${ARM_GCC}" DIRECTORY)

set(CMAKE_C_COMPILER "${_arm_bin}/arm-none-eabi-gcc")
set(CMAKE_ASM_COMPILER "${_arm_bin}/arm-none-eabi-gcc")
set(CMAKE_OBJCOPY "${_arm_bin}/arm-none-eabi-objcopy" CACHE FILEPATH "" FORCE)
set(CMAKE_SIZE "${_arm_bin}/arm-none-eabi-size" CACHE FILEPATH "" FORCE)

set(_arm_cpu "-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard")
set(CMAKE_C_FLAGS_INIT "${_arm_cpu} $ENV{ARM_EXTRA_FLAGS}")
set(CMAKE_ASM_FLAGS_INIT "${_arm_cpu}")
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "${_arm_cpu} --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections $ENV{ARM_EXTRA_FLAGS}")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
