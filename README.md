# ReactiveModel.jl

[![CI](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-manual-blue.svg)](https://laurentplagne.github.io/ReactiveModel.jl/)

**[Documentation](https://laurentplagne.github.io/ReactiveModel.jl/)** ·
[First model](https://laurentplagne.github.io/ReactiveModel.jl/tutorials/first-model/) ·
[From JuMP to ReactiveModel](https://laurentplagne.github.io/ReactiveModel.jl/guide/from-jump/) ·
[SDDP cut pool](https://laurentplagne.github.io/ReactiveModel.jl/tutorials/sddp-cut-pool/) ·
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

## Benchmarks: a self-contained Hydro-Thermal SDP (3,360 LPs)

[benchmarks/sdp_benchmark.jl](benchmarks/sdp_benchmark.jl) solves a complete **3-reservoir, 4-thermal-unit Stochastic Dynamic Programming** problem over 12 weeks (backward Bellman pass using duals + 64 forward Monte-Carlo trajectories = **3,360 LPs**, `340×126`; Apple M1 Max, Julia `1.13.2`, `JuMP 1.32.1`, `HiGHS 1.26.1`, `Clp 1.4.0`, `ThreadTeams 1.3.0`, `RM` in `trim_safe`).

### Act 1 — Incremental `HiGHS`: ergonomics vs speed

![Act 1: HiGHS stages](docs/src/assets/bench-highs-stages.svg)

With an incremental MOI solver (`HiGHS.jl`), JuMP progresses from idiomatic named updates (`2.52 s`) to manual block guards (`1.76 s`) and flat `direct_model` buffers (`1.72 s`). ReactiveModel keeps a single compact `@model` (`1.59 s` in 1T, `255 ms` in 8T)—see the [step-by-step code comparison](docs/src/benchmarks.md).

### Act 2 — Unlocking `Clp` warm-start

![Act 2: Clp warm-start](docs/src/assets/bench-clp-vs-highs.svg)

`Clp_dual` warm-start is the fastest solver on these subproblems (`0.44 s` in 1T, `90 ms` in 8T), whereas `Clp.jl` 1.4 (in maintenance mode) reloads the LP cold (`supports_incremental_interface == false`). Passing `backend=ClpBackend()` in ReactiveModel unlocks Clp's warm-start with zero model changes.

### Bonus — 6-reservoir SDDP with 512 Benders cuts per stage (29,696 LPs)

![SDDP benchmark](docs/src/assets/bench-sddp.svg)

A non-degenerate pre-allocated or amortized doubling cut pool (`64 → 512`, zero Julia recompilation) matches dynamic `@constraint` JuMP bounds to `< 1e-6` while unlocking `ClpBackend()` warm-start (`6.72 s` in 1T and `1.95 s` in 8T vs `46.52 s` / `21.58 s` on `Clp.jl`, and `17.6–20.5 s` on `HiGHS`). See the [SDDP cut-pool tutorial](docs/src/tutorials/sddp-cut-pool.md) and [benchmarks/sddp_benchmark.jl](benchmarks/sddp_benchmark.jl).

### Two execution modes: `"dev"` (default) vs `"trim_safe"`

- **`"dev"` (default)**: fast interactive compilation (`~2.0 s` cold build + solve on a 25-family `@model`, `~50 ms` `Revise` constraint edits), though large repeated-update loops run **~2× slower in steady state** than in `"trim_safe"`, so enable `"trim_safe"` for production and benchmarks.
- **`"trim_safe"`**: zero-allocation hot loop and standalone AOT executables via `juliac --trim=safe`—enable in `LocalPreferences.toml` without touching model code:

```toml
# LocalPreferences.toml
[ReactiveModel]
execution_mode = "trim_safe"
```

Keep the package root free of `LocalPreferences.toml` for daily `"dev"` work, and place `LocalPreferences.toml` in a dedicated `build/` subproject for production and `juliac` (or spot-test in a `"dev"` REPL via `MyModel(data; mode=:trim_safe)`)—see [Switching modes in practice](https://laurentplagne.github.io/ReactiveModel.jl/guide/trimming/#Switching-modes-in-practice).

*(Pass `safe_mode=true` to `LinearProblem` while developing to verify `update_when` predicates via `update_report(problem)`.)*

---

## Core rules in 30 seconds

1. **`data` (`ConstData`)** holds arrays, dicts and graphs by reference—keep them constant during solves, and call `rebuild!(problem)` if you mutate them (or `invalidate!(problem, :family[, key])` when only one family's numbers changed, e.g. Bellman cuts written in place: the solver basis is kept).
2. **`point` (`Parameters`)** is an `isbits` `NamedTuple` or `struct` (e.g. `(t=1, scenario=2)`) with a fixed concrete type per `LinearProblem`. It is optional: `@model Plan(data)` + `LinearProblem(Plan, data)` + `solve(problem)` solves a static model.
3. **`Solution` is a reused live view**—copy scalars or vectors (`[primal(sol, :x, i) for i in I]`) before the next `solve`.
4. **Concurrency**—give each worker task its own workspace via `similar(problem)` sharing read-only `ConstData`.

*Shortcut:* `LinearProblem(Dispatch, data, point)` is equivalent to `LinearProblem(ConstData(Dispatch(data), data), point)`.

## License

Laurent Plagne — <laurent.plagne@gmail.com>. Released under the [MIT license](LICENSE).
