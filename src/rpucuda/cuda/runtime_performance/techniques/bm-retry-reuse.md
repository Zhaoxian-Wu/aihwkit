# Reuse bound-management retry work

Reuse certified retry information and sparse flag processing while preserving original retry decisions and RNG progression.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/common/bm_acceleration_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_sparse_no_index.cu`
- `tools/runtime_performance/controls/bm_acceleration.py`
- `tools/runtime_performance/controls/bm_flags.py`
- `tools/runtime_performance/controls/fused_embedding.py`
- `tools/runtime_performance/controls/fused_embedding_manager.py`
- `tools/runtime_performance/controls/output_mapping.py`
- `tools/runtime_performance/controls/prove_xorwow_jump.py`
- `tools/runtime_performance/controls/rng_jump_plan.py`
- `tools/runtime_performance/controls/speculative_embedding.py`
