# Cache ADC mapping scalars

Load invariant mapping values once in the ADC path; preserve alias guards and account for per-read plan/event operations.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_branch_select.inc`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_higher_owner.cu`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_mapping_cache.cu`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_mapping_cache.inc`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.cu`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_owner_partitions.inc`
- `src/rpucuda/cuda/runtime_performance/adc_math/gaussian_adc_wide_uniform.inc`
- `src/rpucuda/cuda/runtime_performance/adc_math/higher_owner_partition_tables.inc`
- `src/rpucuda/cuda/runtime_performance/adc_math/normal_radius_hybrid_sweep_frozen.cuh`
- `src/rpucuda/cuda/runtime_performance/adc_math/owner_partition_tables.inc`
- `src/rpucuda/cuda/runtime_performance/adc_owner_host/native_ephemeral.cpp`
- `tools/runtime_performance/controls/final_adc_mapping_cache_parts.py`
- `tools/runtime_performance/controls/final_adc_owner_parts.py`
