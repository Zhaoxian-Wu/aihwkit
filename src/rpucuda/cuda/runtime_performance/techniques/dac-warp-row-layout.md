# Use a warp-row DAC compaction layout

Change compaction/layout scheduling while retaining ordered work and original DAC computation.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.cu`
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_aux.inc`
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/dac_compact_validation.hpp`
- `src/rpucuda/cuda/runtime_performance/dac_compact/aux-build/sout_prepared_head.h`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.cu`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact.inc`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_math.inc`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/dac_compact_validation.hpp`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_interval.cu`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_native_math.cuh`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.cu`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/prepared_dac_workspace.inc`
- `src/rpucuda/cuda/runtime_performance/dac_compact/core-build/sout_prepared_head.h`
- `src/rpucuda/cuda/runtime_performance/dac_compact/counter-build/dac_density_observer.cu`
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.cpp`
- `src/rpucuda/cuda/runtime_performance/dac_compact/dac_compact_native.hpp`
- `tools/runtime_performance/controls/dac_compact_native.py`
- `tools/runtime_performance/controls/dac_compact_native_dependency_proof.py`
- `tools/runtime_performance/controls/dac_compact_warprow_model_controls.py`
- `tools/runtime_performance/controls/prepared_head.py`
- `tools/runtime_performance/controls/strict_head.py`
