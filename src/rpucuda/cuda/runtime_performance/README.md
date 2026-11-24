# Runtime performance implementation history

This directory recovers implementations used by the historical record-setting training runs. Each performance commit identifies one technique and includes its source and necessary dependencies. The companion Python controls are in `tools/runtime_performance/controls/`; scheduler controls are in `tools/runtime_performance/`.

These are historical private-runtime implementations, with their original C ABI, symbol interposition, shape/recipe guards and fail-closed fallbacks. Their qualification belongs to the original frozen sources and loaded libraries. Recovering the source does not qualify a rebuilt library, a different GPU, or integration into the default native caller. The AIHWKit parent of this source-history branch is not automatically the originally measured reference.

The default CUDA CMake file selects only `src/rpucuda/cuda/*.cu`, so it does not link these nested candidate sources. No default simulator dispatch is changed. The `native_v17/` snapshot is an overlay from the original private native build, not a replacement of the current native implementation. Compile it only with its matching parent headers and build context. Companion Python modules likewise require the frozen runtime, dependency libraries and their expected fingerprints; they are not drop-in public AIHWKit APIs.

Preserve the original arithmetic/reduction order, DAC/ADC and noise, random-stream ownership, buffer and event lifecycle, bound-management retries and fallback behavior. Scheduler optimizations must keep the same requested CPU policy for all matched arms and restore the prior policy. Supporting dependencies can precede a displayed record without themselves setting a displayed high; do not attribute a whole cross-job interval to its final technique alone.

The local `working-space/leaderboard.md` maps each strict displayed record to its implementation commit. The local source plan records original package manifests, per-file hashes, commands and external artifact dependencies. Skills, leaderboard and raw evidence/logs are workspace-only and are intentionally not committed here.
