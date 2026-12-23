# CMSIS headers and the start-up file, from ST's GitHub repositories at fixed commits, each
# checked by SHA-256. Downloaded once into the build folder (about 1.5 MB). Without internet:
# copy the nine files into one folder and pass -DCMSIS_DIR=<that folder> (from any machine's
# build/cmsis, or an STM32CubeF4 package: Drivers/CMSIS/Include, .../Device/ST/STM32F4xx/...).
#
# Sets CMSIS_INCLUDE_DIR and CMSIS_STARTUP.
set(CMSIS_DIR "" CACHE PATH "folder holding the CMSIS files (empty: download them)")

# cmsis-device-f4 v2.6.12 and cmsis_core v5.9.0 (CMSIS Core(M) 5.6)
set(_dev "https://raw.githubusercontent.com/STMicroelectronics/cmsis-device-f4/8c79dcf2f1d866d139a5d66240083ae6194b6dd1")
set(_core "https://raw.githubusercontent.com/STMicroelectronics/cmsis_core/1a2f783395dd72778a98ebe7771f36ca1c30a35e")
set(_cmsis_files
  "${_dev}/Include/stm32f4xx.h|26c7213c428989f2616b8e9850a0673d6d56ff161438b200d7a87316c6809007"
  "${_dev}/Include/stm32f446xx.h|0fef076602f1903892690c19d3fc0ccb83d61171d31912096ce04a66019fc5bc"
  "${_dev}/Include/system_stm32f4xx.h|02c067d5a135f540c03215dc834b1e60a97bbd4e55bfd3994b0c82a15ea3012a"
  "${_dev}/Source/Templates/gcc/startup_stm32f446xx.s|448435eb5d2ffe063490bcac42b9c861461ce05528141d87e62f8425c00131f8"
  "${_core}/Include/core_cm4.h|f5b63d52dd1557b15ca414cb59c264f595a7b5669db2a5878dffe22f4caedc8c"
  "${_core}/Include/cmsis_compiler.h|b51963d271c1571ca3463654c76aa7ea50c4eac5d0a2710df10414ac64d9e0f8"
  "${_core}/Include/cmsis_gcc.h|43bfd1fe69fbbc2ca70aaf7d43cc3e20f16e0c7f66e1bdef9b51af6dc14b2617"
  "${_core}/Include/cmsis_version.h|184c19fd3ee73632edf35a0b4d49cd48be75fbf49e6ccb19d9db05fa83bea4b3"
  "${_core}/Include/mpu_armv7.h|29206b52ee02290ed6f5a5415ebd4187de802cf176d9b3cb844390d8e5571372"
)

if(CMSIS_DIR)
  set(_dir "${CMSIS_DIR}")
  foreach(_entry IN LISTS _cmsis_files)
    string(REGEX REPLACE "\\|.*" "" _url "${_entry}")
    get_filename_component(_name "${_url}" NAME)
    if(NOT EXISTS "${_dir}/${_name}")
      message(FATAL_ERROR "CMSIS_DIR=${_dir} has no ${_name}")
    endif()
  endforeach()
else()
  set(_dir "${CMAKE_BINARY_DIR}/cmsis")
  foreach(_entry IN LISTS _cmsis_files)
    string(REGEX REPLACE "\\|.*" "" _url "${_entry}")
    string(REGEX REPLACE ".*\\|" "" _sha "${_entry}")
    get_filename_component(_name "${_url}" NAME)
    set(_file "${_dir}/${_name}")
    if(EXISTS "${_file}")
      file(SHA256 "${_file}" _have)
      if(_have STREQUAL _sha)
        continue()
      endif()
    endif()
    message(STATUS "Downloading ${_name}")
    file(DOWNLOAD "${_url}" "${_file}" EXPECTED_HASH SHA256=${_sha} TLS_VERIFY ON STATUS _status)
    list(GET _status 0 _code)
    if(NOT _code EQUAL 0)
      file(REMOVE "${_file}")
      list(GET _status 1 _msg)
      message(FATAL_ERROR "Could not download ${_url}: ${_msg}\n"
                          "Without internet, pass -DCMSIS_DIR=<folder with the CMSIS files>.")
    endif()
  endforeach()
endif()

set(CMSIS_INCLUDE_DIR "${_dir}")
set(CMSIS_STARTUP "${_dir}/startup_stm32f446xx.s")
