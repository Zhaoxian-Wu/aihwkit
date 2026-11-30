# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

include_guard(GLOBAL)

# The probe exports calibrate(), which returns the consumer's generated C++ header.
function(rpu_add_device_calibration name consumer source)
  if(CMAKE_CROSSCOMPILING)
    message(STATUS "Skipping ${name} calibration while cross-compiling")
    return()
  endif()
  if(CMAKE_CONFIGURATION_TYPES AND CMAKE_VERSION VERSION_LESS 3.20)
    message(STATUS "Skipping ${name} calibration for this multi-config CMake version")
    return()
  endif()

  set(probe "_rpu_${name}_probe")
  pybind11_add_module(${probe} MODULE EXCLUDE_FROM_ALL NO_EXTRAS "${source}")
  if(ARGN)
    target_link_libraries(${probe} PRIVATE ${ARGN})
  endif()
  set_target_properties(${probe} PROPERTIES CXX_STANDARD ${RPU_CXX_STANDARD})

  set(runner "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/run_probe.py")
  set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/${name}")
  if(CMAKE_CONFIGURATION_TYPES)
    set(output_dir "${output_dir}/$<CONFIG>")
  endif()
  set(header "${output_dir}/${name}_calibration_generated.h")
  add_custom_command(
    OUTPUT "${header}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_dir}"
    COMMAND "${RPU_PYTHON_EXECUTABLE}" "${runner}" "${probe}" "$<TARGET_FILE:${probe}>" "${header}"
    DEPENDS ${probe} "${runner}"
    COMMENT "Running ${name} device calibration"
    VERBATIM
  )

  add_custom_target(rpu_calibrate_${name} DEPENDS "${header}")
  add_dependencies(${consumer} rpu_calibrate_${name})
  target_include_directories(${consumer} PRIVATE "${output_dir}")
  string(TOUPPER "${name}" upper_name)
  target_compile_definitions(${consumer} PRIVATE "RPU_${upper_name}_CALIBRATED")
endfunction()
