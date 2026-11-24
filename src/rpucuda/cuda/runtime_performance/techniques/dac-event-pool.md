# Pool DAC buffers with CUDA events

Reuse prepared-DAC storage with event-based lifetime tracking and charge final pool cleanup to the measured operation.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/dac_event_pool.hpp`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/dac_event_pool_cuda.cpp`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/prepared_dac_interval_native.cpp`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/qualified-manager-parent.cpp`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/rpu_pulsed_meta_parameter.h`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/legacy-native-parent/sout_prepared_head.h`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_event_native.cpp`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_interval.cu`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_native_math.cuh`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_workspace.cu`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/prepared_dac_workspace.inc`
- `src/rpucuda/cuda/runtime_performance/dac_event/event-native-build/sout_prepared_head.h`
- `tools/runtime_performance/controls/dac_event_model_controls.py`
- `tools/runtime_performance/controls/prepared_head.py`
- `tools/runtime_performance/controls/strict_head.py`
