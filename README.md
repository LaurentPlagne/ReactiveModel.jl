# ReactiveModel.jl

[![CI](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-manual-blue.svg)](https://laurentplagne.github.io/ReactiveModel.jl/)

**[Documentation](https://laurentplagne.github.io/ReactiveModel.jl/)** ·
[First model](https://laurentplagne.github.io/ReactiveModel.jl/tutorials/first-model/) ·
[From JuMP to ReactiveModel](https://laurentplagne.github.io/ReactiveModel.jl/guide/from-jump/) ·
[API reference](https://laurentplagne.github.io/ReactiveModel.jl/api/)

`ReactiveModel.jl` is a lightweight Julia package for solving a **fixed-structure linear or mixed-integer program (LP/MILP) thousands of times** as parameters change (time steps, scenarios, initial states in simulation or SDDP/Bellman loops).

Instead of writing a `build_model` function **and** a separate imperative `update_model!` function full of `set_normalized_rhs` / `set_upper_bound` calls, you write the equations **once** as functions of `(data, point)`. ReactiveModel tracks what depends on `point`, diffs the numbers, and pushes only actual changes to a persistent HiGHS or Clp solver.

---

## Side-by-side: imperative updates vs `@model`

<table>
<tr>
<th>Persistent JuMP (build + manual setter routine)</th>
<th>ReactiveModel (single declarative definition)</th>
</tr>
<tr>
<td>

```julia
using JuMP, HiGHS

function build_dispatch(data)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    G = 1:length(data.cap)
    @variable(m, 0.0 <= p[g in G] <= data.cap[g])
    @constraint(m, bal, sum(p[g] for g in G) == data.demand[1])
    @objective(m, Min, sum(data.cost[g] * p[g] for g in G))
    return (; m, p, bal)
end

function solve_step!(s, data, point)
    for g in eachindex(data.cap)
        set_upper_bound(s.p[g], data.cap[g] * point.avail)
        set_objective_coefficient(
            s.m, s.p[g], data.cost[g] * point.fuel
        )
    end
    set_normalized_rhs(s.bal, data.demand[point.t])
    optimize!(s.m)
    return objective_value(s.m)
end

# Fixed study arrays (not isbits):
data = (cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
s    = build_dispatch(data)

# Per-solve isbits point:
p2   = (t=2, avail=0.9, fuel=1.1)
cost = solve_step!(s, data, p2)
```

</td>
<td>

```julia
using ReactiveModel

@model Dispatch(data, point) begin
    G = 1:length(data.cap)
    @variable p[g in G] in [0.0, data.cap[g] * point.avail]
    @constraint bal sum(p[g] for g in G) == data.demand[point.t]
    @objective Min sum(
        data.cost[g] * point.fuel * p[g] for g in G
    )
end

# Fixed study arrays wrapped once in ConstData:
data  = (cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
study = ConstData(Dispatch(data), data)
p1    = (t=1, avail=1.0, fuel=1.0)
prob  = LinearProblem(study, p1)

# Per-solve isbits point (data stays inside prob):
p2   = (t=2, avail=0.9, fuel=1.1)
sol  = solve(prob, p2)
cost = objective_value(sol)
```

</td>
</tr>
</table>

> **When to use JuMP / MOI / POI vs ReactiveModel:**
> [JuMP](https://jump.dev/JuMP.jl/stable/), [MOI](https://jump.dev/MathOptInterface.jl/stable/) and [ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/) are Julia's general-purpose optimization stack—choose them whenever you need nonlinear/conic constraints, solver callbacks, dynamic column/row generation, or broad solver coverage. ReactiveModel focuses specifically on fixed-topology LP/MILP families solved repeatedly across `isbits` parameter points (including AOT binaries via `juliac --trim=safe`).

---

## Quick start

```julia
using Pkg
Pkg.add(url="https://github.com/LaurentPlagne/ReactiveModel.jl")
```

HiGHS and Clp come prepackaged via binary JLL artifacts—nothing else to install:

```julia
using ReactiveModel

@model Dispatch(data, point) begin
    @variable production[g in 1:2] in [0.0, data.capacity[g]]
    @constraint balance sum(production[g] for g in 1:2) == data.demand[point.t]
    @objective Min sum(data.cost[g] * production[g] for g in 1:2)
end

data  = (capacity=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
study = ConstData(Dispatch(data), data)          # attach read-only study data once
prob  = LinearProblem(study, (t=1,); backend=HiGHSBackend(), safe_mode=true)

sol1  = solve(prob, (t=1,))                      # builds & solves at t=1
cost1 = objective_value(sol1)                    # 4600.0

sol2  = solve(prob, (t=2,))                      # updates RHS 100 -> 110, reuses basis
cost2 = objective_value(sol2)                    # 5300.0
prod2 = [primal(sol2, :production, g) for g in 1:2] # [80.0, 30.0]
```

---

## Benchmarks at a glance

Measured on **288 synthetic cascade LPs** per sweep (Apple M1 Max, Julia 1.13.2, `JuMP 1.32.1`, `HiGHS 1.26.1`, `Clp 1.4.0`, `ThreadTeams 1.3.0`; `Small` = 50×44, `Large` = 390×236; median of 11 passes, construction excluded):

### Act 1 — Incremental `HiGHS`: ergonomics vs speed

![Act 1: HiGHS ergonomics vs speed](docs/src/assets/bench-highs-stages.svg)

| Configuration (`HiGHS_jll`) | `Small` (1T / 8T) | `Large` (1T / 8T) | Julia allocs / 288 LPs |
| :--- | ---: | ---: | ---: |
| **RM (`HiGHSBackend`, `trim_safe`)** | **332 / 48 µs** | **529 / 83 µs** | **0 B** |
| JuMP / HiGHS (flat buffers) | 342 / 52 µs | 562 / 86 µs | 660 KiB – 1.93 MiB |
| JuMP / HiGHS (named, guarded) | 346 / 51 µs | 643 / 97 µs | 656 KiB – 3.87 MiB |
| JuMP / HiGHS (named, unconditional) | 394 / 58 µs | 991 / 145 µs | 2.38 – 16.44 MiB |

With an incremental MOI solver (`HiGHS.jl`), JuMP can approach RM's speed (`562 µs` vs `529 µs` on Large 1T), but only by moving from idiomatic named updates (`991 µs`) to guarded blocks (`643 µs`) and finally flat preallocated buffers (`562 µs`). ReactiveModel keeps a single `@model` with **0 Julia heap allocations**.

### Act 2 — Unlocking `Clp` warm-start

![Act 2: Unlocking Clp warm-start](docs/src/assets/bench-clp-vs-highs.svg)

| Configuration (`Clp_jll`) | `Small` (1T / 8T) | `Large` (1T / 8T) | Julia allocs / 288 LPs |
| :--- | ---: | ---: | ---: |
| **RM (`ClpBackend`, `trim_safe`)** | **37 / 16 µs** | **239 / 39 µs** | **0 B** |
| JuMP / Clp.jl (flat + `reset_inner`) | 148 / 57 µs | 1,379 / 218 µs | 14.5 – 63.8 MiB |
| JuMP / Clp.jl (flat, warm opts) | 437 / 344 µs | 1,687 / 420 µs | 14.6 – 63.8 MiB |
| JuMP / Clp.jl (named, unconditional) | 849 / 702 µs | 2,351 / 790 µs | 37.8 – 176.9 MiB |

`Clp_dual` warm-start is **2×–9× faster than HiGHS** on small and medium LPs (`37–239 µs`), whereas `Clp.jl` 1.4 (in maintenance mode) reloads the LP cold (`supports_incremental_interface == false`). Switching to `backend=ClpBackend()` in ReactiveModel unlocks Clp's warm-start with zero model changes. Full tables (`Medium` included), side-by-side staged code, and reproduction scripts are in [Benchmarks](docs/src/benchmarks.md).

### 2. Two execution modes: `"dev"` (default) vs `"trim_safe"`

`Preferences.jl` selects between fast interactive compilation (`"dev"`, default) and static AOT / zero-allocation specialization (`"trim_safe"`), measured on a 25-family `@model`:

| Metric (Apple Silicon, Julia 1.13.2) | `"dev"` *(default)* | `"trim_safe"` |
| :--- | ---: | ---: |
| Cold build + 1st solve (25 var + 25 constraint families) | **2.0 s** | 8.9 s |
| Incremental 1-constraint edit with `Revise` | **~0.05 s** | ~0.9 s |
| Internal payload type spelling | **25 B** | 20.9 KB |
| Warm 200-LP RHS sweep (`ClpBackend`, 60×60 LP) | 35 µs/LP | **12 µs/LP (0 allocs)** |
| `juliac --trim=safe` standalone native binary | — | **Supported** |

Switch modes in an AOT build project (or via `set_execution_mode!(:trim_safe)` + restart) without touching model code:

```toml
# LocalPreferences.toml
[ReactiveModel]
execution_mode = "trim_safe"
```

*(Independently, pass `safe_mode=true` to `LinearProblem` while developing to verify every `update_when` condition against full formula evaluation via `update_report(problem)`.)*

---

## Core rules in 30 seconds

1. **`data` (`ConstData`)** holds arrays, dicts and graphs by reference—keep them constant during solves, and call `rebuild!(problem)` if you mutate them.
2. **`point` (`Parameters`)** is an `isbits` `NamedTuple` or `struct` (e.g. `(t=1, scenario=2)`) with a fixed concrete type per `LinearProblem`.
3. **`Solution` is a reused live view**—copy scalars or vectors (`[primal(sol, :x, i) for i in I]`) before the next `solve`.
4. **Concurrency**—give each worker task its own workspace via `similar(problem)` sharing read-only `ConstData`.

## License

Laurent Plagne — <laurent.plagne@gmail.com>. Released under the [MIT license](LICENSE).
