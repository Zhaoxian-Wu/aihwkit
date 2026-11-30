# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

include(DeviceCalibration.cmake)

if(USE_CUDA)
  rpu_add_device_calibration(bm_row_reuse rpu_base bm_row_reuse/probe.cpp
    RPU_GPU torch_cpu torch_cuda c10_cuda c10)
endif()
