# Parallelize the final ADC path

Use the qualified wider final-ADC variant with the accepted classifier/first-partial prerequisites; retain physical ADC and RNG semantics.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/adc_host/bm_bounded_sharded.cpp`
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_continuation.cu`
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_math.cuh`
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_pipeline.cpp`
- `src/rpucuda/cuda/runtime_performance/adc_host/bounded_sharded_policy.hpp`
- `src/rpucuda/cuda/runtime_performance/adc_host/final_adc_native_host.inc`
- `src/rpucuda/cuda/runtime_performance/adc_host/first_native_partial_api.h`
- `src/rpucuda/cuda/runtime_performance/adc_host/first_native_partial_host.inc`
- `src/rpucuda/cuda/runtime_performance/adc_host/sharded_repair_plan.hpp`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.cu`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.inc`
- `src/rpucuda/cuda/runtime_performance/adc_math/normal_radius_hybrid_sweep_frozen.cuh`
- `src/rpucuda/cuda/runtime_performance/classifier/bm_first_sparse_io_hook.cpp`
- `src/rpucuda/cuda/runtime_performance/classifier/cached_parallel_native.inc`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_certified.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_first_sparse_cached_parallel.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_only.cu`
- `src/rpucuda/cuda/runtime_performance/classifier/flag_sparse_256.cu`
- `tools/runtime_performance/controls/bm_flags.py`
- `tools/runtime_performance/controls/bm_thread_rows_cached_parallel.py`
- `tools/runtime_performance/controls/cached_parallel_native.py`
- `tools/runtime_performance/controls/final_adc_wide_native.py`
- `tools/runtime_performance/controls/first_native_wide_final_adc.py`
- `tools/runtime_performance/controls/fused_embedding.py`
- `tools/runtime_performance/controls/fused_embedding_manager.py`
- `tools/runtime_performance/controls/output_mapping.py`
- `tools/runtime_performance/controls/prove_xorwow_jump.py`
- `tools/runtime_performance/controls/rng_jump_plan.py`
- `tools/runtime_performance/controls/row_reuse.py`
- `tools/runtime_performance/controls/speculative_embedding.py`
