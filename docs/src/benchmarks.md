# Benchmarks & comparison

This page summarizes measured repeated-solve and compilation results on
deterministic synthetic cascade LPs, and links to the standalone scripts so you
can reproduce every run on your own machine.

## 1. Repeated-solve results (288 synthetic cascade LPs)

Measured on **Apple M1 Max** (macOS `aarch64`, **Julia 1.13.2**, `JuMP 1.32.1`,
`HiGHS 1.26.1` / `HiGHS_jll 1.15.1`, `Clp 1.4.0` / `Clp_jll`, `ThreadTeams 1.3.0`).
Each sweep solves **288 LPs** (32 inflow/price scenarios × 9 initial stocks,
median of 11 rotating passes; construction and warmup excluded; see
[synthetic input specification](benchmark-inputs.md) and
[JuMP comparison code](benchmarks-jump.md)):

| Configuration | `Small` (50×44) 1T | `Small` 8T | `Medium` (172×102) 1T | `Medium` 8T | `Large` (390×236) 1T | `Large` 8T | Julia allocs / 288 LPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RM (`HiGHSBackend`, `trim_safe`)** | **327 µs** | **49 µs** | **340 µs** | **51 µs** | **528 µs** | **79 µs** | **0 KB** |
| JuMP / HiGHS (flat buffers) | 339 µs | 51 µs | 348 µs | 54 µs | 558 µs | 83 µs | 660 – 1,980 KB |
| JuMP / HiGHS (named, guarded) | 343 µs | 50 µs | 386 µs | 58 µs | 639 µs | 95 µs | 656 – 3,968 KB |
| **RM (`ClpBackend`, `trim_safe`)** | **36 µs** | **17 µs** | **68 µs** | **16 µs** | **241 µs** | **39 µs** | **0 KB** |
| JuMP / Clp.jl (flat buffers) | 378 µs | 314 µs | 565 µs | 330 µs | 1,617 µs | 402 µs | 14.9 – 65.3 MB |
| JuMP / Clp.jl (named, guarded) | 378 µs | 315 µs | 581 µs | 333 µs | 1,658 µs | 416 µs | 15.0 – 67.5 MB |

*(Values are median wall time per LP = sweep median / 288; 8T measures 8-worker
throughput across 8 independent workspaces.)*

### Reading these numbers fairly

- **Same incremental solver (`HiGHS`)**: `HiGHS.jl` exposes incremental MOI
  updates. When a JuMP user maintains a dedicated guarded `update!` function (or
  flat preallocated buffers), JuMP/HiGHS is already fast—ReactiveModel matches
  flat-buffer speed while keeping the formulation in **a single `@model`
  definition**, with **0 Julia heap allocations** in `"trim_safe"` mode.
- **Wrapper cache differences (`Clp`)**: `ClpBackend` sends incremental C updates
  and warm-starts `Clp_dual` on the exact same `Clp_jll` binary, whereas
  `Clp.jl` 1.4 reloads the native LP on modification (see
  [adapter diagnostics](benchmark-diagnostics.md)).

## 2. Compilation & edit latency: `"dev"` vs `"trim_safe"`

Measured on a 25-variable-family + 25-constraint-family `@model` (`ClpBackend`,
Apple Silicon, Julia 1.13.2):

| Metric | `"dev"` *(default)* | `"trim_safe"` |
| :--- | ---: | ---: |
| Cold build + first `solve` | **2.0 s** | 8.9 s |
| Incremental 1-constraint edit (`Revise`) | **~0.05 s** | ~0.9 s |
| Internal payload type size | **25 B** | 20.9 KB |
| Warm 200-LP RHS sweep (60×60 LP) | 35 µs/LP | **12 µs/LP (0 KB)** |
| `juliac --trim=safe` native executable | — | **Supported** |

## 3. Reproduce on your machine

All multi-frontend scripts live in the separate `--project=benchmarks`
environment:

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks benchmarks/test_reproduce.jl
julia --startup-file=no --project=benchmarks benchmarks/test_frontends.jl small medium large
```

| Script | Purpose | Example command |
| :--- | :--- | :--- |
| `benchmarks/reproduce.jl` | Short serial check across RM, JuMP, MOI and POI | `julia --startup-file=no --project=benchmarks benchmarks/reproduce.jl "$out" 5` |
| `benchmarks/parallel_comparison.jl` | Full 1T / 8T sweep ([protocol](parallel-results.md#Run-the-benchmark)) | `julia --startup-file=no --project=benchmarks -t 8 benchmarks/parallel_comparison.jl "$out" 11 8 32 9` |
| `benchmarks/compilation_scaling.jl` | Cold compile scaling vs family/key counts ([protocol](compilation-results.md)) | `julia --startup-file=no --project=. benchmarks/compilation_scaling.jl "$out/f4.toml" 4 1` |
| `benchmarks/diagnose_clp_cache.jl` | Clp MOI cache reload diagnostic ([details](benchmark-diagnostics.md)) | `julia --startup-file=no --project=benchmarks benchmarks/diagnose_clp_cache.jl "$out" 11` |

> [!NOTE]
> `ReactiveModel` defaults to `execution_mode = "dev"`. To benchmark the
> zero-allocation `"trim_safe"` path, add
> `[ReactiveModel]\nexecution_mode = "trim_safe"` to `LocalPreferences.toml` in
> the target project directory.

### Detailed reference pages

- [Modeling approaches (JuMP, MOI, POI & RM)](why/ergonomics.md)
- [Measuring repeated solves](why/performance.md)
- [Serial and parallel protocol](parallel-results.md) & [JuMP comparison code](benchmarks-jump.md)
- [Synthetic input specification](benchmark-inputs.md) & [adapter diagnostics](benchmark-diagnostics.md)
- [Compilation scaling protocol](compilation-results.md) & [internal design](guide/design.md)
