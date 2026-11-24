# Fuse loss row statistics

Compute the needed loss statistics in the specialized row kernel and use the corresponding model/autograd wrapper.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/common/nll_row_stats.cu`
- `tools/runtime_performance/controls/nll_row_stats_model.py`
