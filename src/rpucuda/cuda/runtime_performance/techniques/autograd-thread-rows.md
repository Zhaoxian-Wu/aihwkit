# Scope row metadata to the autograd thread

Carry row information through the executing autograd thread and retain the original proof/admission and fallback checks.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/common/bm_first_sparse_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_first_sparse_cached.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_sparse_256.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_thread_rows.cu`
- `src/rpucuda/cuda/runtime_performance/common/thread_rows_bm_hook.cpp`
- `tools/runtime_performance/controls/bm_flags.py`
- `tools/runtime_performance/controls/bm_thread_rows.py`
- `tools/runtime_performance/controls/fused_embedding.py`
- `tools/runtime_performance/controls/fused_embedding_manager.py`
- `tools/runtime_performance/controls/output_mapping.py`
- `tools/runtime_performance/controls/prove_xorwow_jump.py`
- `tools/runtime_performance/controls/rng_jump_plan.py`
- `tools/runtime_performance/controls/speculative_embedding.py`
