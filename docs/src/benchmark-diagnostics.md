# Adapter and scheduler diagnostics

When comparing repeated LP solves across solver wrappers, differences in how an
adapter manages its internal cache can outweigh differences in modeling syntax.

In the [synthetic cascade benchmark](parallel-results.md), `Clp.jl` (via MOI)
reloads the native Clp problem after in-place modifications rather than calling
incremental C setters; see [the JuMP comparison code](benchmarks-jump.md) for
details. Two standalone diagnostic scripts in `benchmarks/` isolate adapter
cache behavior and thread-pool scheduling on the same generated inputs:

- **Clp cache diagnostic**:
  ```sh
  julia --startup-file=no --project=benchmarks benchmarks/diagnose_clp_cache.jl "$out_cache" 11
  ```
  Compares standard JuMP/Clp updates against explicit inner/outer MOI cache
  resets (a diagnostic probe specific to that adapter's internal layout rather
  than a general JuMP recommendation).
- **Parallel scheduler diagnostic**:
  ```sh
  julia --startup-file=no --project=benchmarks -t 8 benchmarks/diagnose_parallel_clp.jl "$out_sched" 11
  ```
  Compares multi-thread chunk scheduling configurations within a single process.

See [benchmark method and reproduction](benchmarks.md) for environment setup and
reporting guidelines.
