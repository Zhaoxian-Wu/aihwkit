# Scan adjacent elements for classification

Use the qualified adjacent-element classifier with the existing row-flag/native bridge and retain the old scan as fallback.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/classifier/bm_first_sparse_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/classifier/cached_adjacent_native.inc`
- `src/rpucuda/cuda/runtime_performance/classifier/cached_parallel_native.inc`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_certified.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached_adjacent.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached_parallel.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_only.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_sparse_256.cu`
- `tools/runtime_performance/controls/bm_thread_rows_cached_parallel.py`
- `tools/runtime_performance/controls/cached_parallel_native.py`
