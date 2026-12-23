# Firmware of the Nucleo-F446RE CAN bridges ("spine"). Build and flash from a terminal:
#
#   cmake --preset default            # once (downloads the CMSIS headers)
#   cmake --build build               # -> build/spine.elf, .bin, .hex
#   cmake --build build -t flash      # one board over ST-LINK USB (STLINK_SERIAL=... picks one)
#   cmake --build build -t flash_all  # every connected board
cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/arm-none-eabi.cmake")
endif()

project(stm32_spine C ASM)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)

include(cmake/cmsis.cmake)

add_executable(spine
  src/main.c
  src/board.c
  src/can.c
  src/spi_link.c
  src/spine_core.c
  src/syscalls.c
  src/system.c
  ${CMSIS_STARTUP}
)
set_target_properties(spine PROPERTIES SUFFIX ".elf")
target_include_directories(spine PRIVATE src ../common)
target_include_directories(spine SYSTEM PRIVATE "${CMSIS_INCLUDE_DIR}")
target_compile_definitions(spine PRIVATE STM32F446xx)
target_compile_options(spine PRIVATE
  $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Wshadow -Wundef -Wdouble-promotion -Wconversion
                          -fno-common -ffunction-sections -fdata-sections>)
target_link_options(spine PRIVATE
  "-T${CMAKE_CURRENT_SOURCE_DIR}/link/stm32f446re.ld"
  "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/spine.map"
  -Wl,--print-memory-usage)
set_property(TARGET spine APPEND PROPERTY LINK_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/link/stm32f446re.ld")

add_custom_command(TARGET spine POST_BUILD
  COMMAND ${CMAKE_OBJCOPY} -O binary spine.elf spine.bin
  COMMAND ${CMAKE_OBJCOPY} -O ihex spine.elf spine.hex
  COMMAND ${CMAKE_SIZE} spine.elf
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  BYPRODUCTS spine.bin spine.hex
  VERBATIM)

set(_flash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/flash.sh")
add_custom_target(flash
  COMMAND bash "${_flash}" "${CMAKE_CURRENT_BINARY_DIR}/spine.bin"
  DEPENDS spine USES_TERMINAL VERBATIM)
add_custom_target(flash_all
  COMMAND bash "${_flash}" --all "${CMAKE_CURRENT_BINARY_DIR}/spine.bin"
  DEPENDS spine USES_TERMINAL VERBATIM)
