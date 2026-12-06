# Benchmark method and reproduction

The `benchmarks/` directory provides standalone scripts on deterministic
synthetic cascade LPs so you can verify numerical agreement and measure cold
compilation, serial updates and parallel throughput on your own machine and
Julia version.

## Overview of benchmark scripts

All multi-frontend comparisons use the separate `--project=benchmarks`
environment (which adds `JuMP`, `Clp.jl`, `HiGHS.jl`, `ParametricOptInterface`
and `ThreadTeams` without adding them to `ReactiveModel`'s runtime dependencies).

| Script | Focus | Project | Example command |
| :--- | :--- | :--- | :--- |
| `benchmarks/test_reproduce.jl` | Quick numerical consistency smoke test across frontends | `--project=benchmarks` | `julia --startup-file=no --project=benchmarks benchmarks/test_reproduce.jl` |
| `benchmarks/test_frontends.jl` | Check Small/Medium/Large cascade presets across RM, JuMP, MOI and POI | `--project=benchmarks` | `julia --startup-file=no --project=benchmarks benchmarks/test_frontends.jl small medium large` |
| `benchmarks/reproduce.jl` | Short serial comparison writing TOML records | `--project=benchmarks` | `julia --startup-file=no --project=benchmarks benchmarks/reproduce.jl "$out" 5` |
| `benchmarks/parallel_comparison.jl` | Serial & multi-thread throughput across 288+ LPs (see [serial/parallel protocol](parallel-results.md)) | `--project=benchmarks -t 8` | `julia --startup-file=no --project=benchmarks -t 8 benchmarks/parallel_comparison.jl "$out" 11 8 32 9` |
| `benchmarks/compilation_scaling.jl` | Cold compilation vs family count `N` and key count `K` (see [compilation protocol](compilation-results.md)) | `--project=.` | `julia --startup-file=no --project=. benchmarks/compilation_scaling.jl "$out/f4.toml" 4 1` |
| `benchmarks/diagnose_clp_cache.jl` | Adapter cache-reload diagnostics for Clp (see [adapter diagnostics](benchmark-diagnostics.md)) | `--project=benchmarks` | `julia --startup-file=no --project=benchmarks benchmarks/diagnose_clp_cache.jl "$out" 11` |

## Run numerical consistency checks first

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks benchmarks/test_reproduce.jl
julia --startup-file=no --project=benchmarks benchmarks/test_frontends.jl small medium large
```

Every benchmark harness verifies objective agreement and primal feasibility
before timing. On degenerate LPs, distinct primal or dual vectors can achieve
the same optimal objective value.

## Select and record the execution mode

ReactiveModel defaults to `execution_mode = "dev"` for fast interactive
compilation. When benchmarking specialized warm-loop throughput or zero Julia
heap allocations alongside `safe_mode=false`, configure `execution_mode = "trim_safe"`
in the benchmark environment's `LocalPreferences.toml`:

```toml
[ReactiveModel]
execution_mode = "trim_safe"
```

Always record both `execution_mode` (`"dev"` vs `"trim_safe"`) and `safe_mode`
(`false` vs `true`) alongside your timing results.

## Matched comparisons and reporting checklist

1. **Match the mathematical problem and solver settings**: keep row/column
   counts, tolerances, presolve settings and point sequences identical when
   isolating update overhead; see [JuMP comparison code](benchmarks-jump.md) and
   [synthetic input specification](benchmark-inputs.md).
2. **State timing boundaries**: the [parallel protocol](parallel-results.md#Run-the-benchmark)
   excludes construction, compilation, warmup and pre-sample GC from
   repeated-solve timings, while [compilation scaling](compilation-results.md)
   measures cold definition, construction and first solve separately.
3. **Retain environment metadata**: save the raw TOML output together with the
   Git revision, `Manifest.toml`, Julia version, CPU model, thread count and
   competing machine load.
