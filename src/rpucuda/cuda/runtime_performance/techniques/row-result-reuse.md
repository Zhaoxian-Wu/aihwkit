# Reuse unchanged embedding/head row results

Cache physically unchanged rows and reuse their results while retaining the original analog read and invalidation checks.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `tools/runtime_performance/controls/bm_flags.py`
- `tools/runtime_performance/controls/embedding_graph.py`
- `tools/runtime_performance/controls/embedding_preparation.py`
- `tools/runtime_performance/controls/fused_embedding.py`
- `tools/runtime_performance/controls/fused_embedding_manager.py`
- `tools/runtime_performance/controls/output_mapping.py`
- `tools/runtime_performance/controls/prepared_head.py`
- `tools/runtime_performance/controls/row_reuse.py`
- `tools/runtime_performance/controls/speculative_embedding.py`
- `tools/runtime_performance/controls/strict_head.py`
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_certified_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_host_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/bm_flag_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/common/exact_energy.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_certified.cu`
- `src/rpucuda/cuda/runtime_performance/common/flag_only.cu`
- `src/rpucuda/cuda/runtime_performance/common/fused_embedding.cu`
- `src/rpucuda/cuda/runtime_performance/common/head_changed_rows.cu`
- `src/rpucuda/cuda/runtime_performance/common/head_rows_tiled.cu`
- `src/rpucuda/cuda/runtime_performance/common/output_mapping_control.cpp`
- `src/rpucuda/cuda/runtime_performance/common/raw_bits_compare.cu`
- `src/rpucuda/cuda/runtime_performance/common/row_reuse.cpp`
- `src/rpucuda/cuda/runtime_performance/native_v17/io_manager.cu`
- `src/rpucuda/cuda/runtime_performance/native_v17/maximizer.cu`
- `src/rpucuda/cuda/runtime_performance/native_v17/sout_prepared_head.h`
