# Compose BM with row-statistics loss

Enable the already qualified BM path and row-statistics loss together through the exact model-module composition.

These implementation sources belong to the historical private-runtime path. They retain the original source bytes and guards; they are not enabled by the default simulator build. Numerical, ownership, RNG, fallback and caller-lifetime contracts must be retained when integrating them. A new build or integration needs its own appropriate qualification.

## Implementation files

- `tools/runtime_performance/controls/nll_row_stats_model.py`
- `tools/runtime_performance/controls/receipt_exit_observer.py`
- `tools/runtime_performance/controls/run_combined_bm_loss_gate.py`
