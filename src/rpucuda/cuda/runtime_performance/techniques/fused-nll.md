# Fuse negative-log-likelihood processing

Use the dedicated NLL/autograd implementation and sparse target processing rather than redundant loss intermediates.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `src/rpucuda/cuda/runtime_performance/common/nll_sparse_backward.cu`
- `tools/runtime_performance/controls/nll_sparse.py`
