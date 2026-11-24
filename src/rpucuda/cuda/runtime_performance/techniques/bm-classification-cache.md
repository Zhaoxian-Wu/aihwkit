# Cache BM row classification

Retain row-classification results and use them in later BM work with the original fallback path.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/common/bm_cached_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/flag_cached_classification.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_sparse_no_index.cu`
- `src/rpucuda/cuda/runtime_performance/common/row_reuse_flags_view.cpp`
- `tools/runtime_performance/controls/bm_acceleration.py`
- `tools/runtime_performance/controls/bm_cached.py`
- `tools/runtime_performance/controls/bm_flags.py`
- `tools/runtime_performance/controls/fused_embedding.py`
- `tools/runtime_performance/controls/fused_embedding_manager.py`
- `tools/runtime_performance/controls/output_mapping.py`
- `tools/runtime_performance/controls/prove_xorwow_jump.py`
- `tools/runtime_performance/controls/rng_jump_plan.py`
- `tools/runtime_performance/controls/row_reuse.py`
- `tools/runtime_performance/controls/speculative_embedding.py`
