# ReactiveModel.jl

`ReactiveModel.jl` solves a **fixed-structure linear or mixed-integer program
(LP/MILP) repeatedly** across changing parameter points (time steps, scenarios,
initial states). You write the equations and their `(data, point)` dependencies
**once**; the library keeps a persistent HiGHS or Clp model in memory and pushes
only actual numerical changes between solves.

## Side-by-side: imperative updates vs `@model`

```@raw html
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem;align-items:start;">
<div>
<p><strong>Persistent JuMP (build + manual setter routine)</strong></p>
```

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

```@raw html
</div>
<div>
<p><strong>ReactiveModel (single declarative definition)</strong></p>
```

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

```@raw html
</div>
</div>
```

[JuMP](https://jump.dev/JuMP.jl/stable/),
[MathOptInterface](https://jump.dev/MathOptInterface.jl/stable/) and
[ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/) are
Julia's general-purpose optimization stack—use them whenever you need nonlinear
or conic models, solver callbacks, or dynamic column/row generation.
ReactiveModel focuses on fixed-topology LP/MILP families solved repeatedly across
`isbits` parameter points; see [modeling approaches](why/ergonomics.md) and
[from JuMP to ReactiveModel](guide/from-jump.md).

## How state is organized

```@raw html
<div class="rm-diagram" tabindex="0" role="group" aria-label="Definition, inputs and owned numerical state">
```

![ConstData shares the definition and read-only study payload. A changing isbits point feeds a private workspace and persistent backend. Study mutation requires rebuilding every sharing problem; changed families or keys require a new definition.](assets/mechanism-model-state.svg)

```@raw html
</div>
```

## Benchmarks: Hydro-Thermal SDP (3,360 LPs)

Measured on a self-contained **3-reservoir, 4-thermal-unit SDP** over 12 weeks
(backward Bellman recursion + 64 Monte-Carlo trajectories = **3,360 LPs**,
`340×126`; Apple M1 Max, Julia `1.13.2`, `ReactiveModel` in `trim_safe`):

![Act 1: HiGHS stages on Hydro-Thermal SDP](assets/bench-highs-stages.svg)

With an incremental MOI solver (`HiGHS.jl`), hand-tuned flat `direct_model`
JuMP approaches ReactiveModel's speed (`1.72 s` vs `1.59 s` in 1T), whereas
ReactiveModel keeps a single compact `@model`.

![Act 2: Unlocking Clp warm-start on Hydro-Thermal SDP](assets/bench-clp-vs-highs.svg)

`Clp_dual` warm-start solves the complete SDP **3.6× faster than HiGHS**
(`0.44 s` in 1T, `90 ms` in 8T), while `Clp.jl` 1.4 (in maintenance mode)
reloads the LP cold; switching to `backend=ClpBackend()` unlocks Clp without
changing `@model`.

![6-Reservoir Hydro-Thermal SDDP](assets/bench-sddp.svg)

With a pre-allocated or doubling cut pool (`64 → 512`), `ReactiveModel` scales
to a 6-reservoir, 5,632-cut SDDP (`29,696` LPs in `6.72 s` 1T / `1.95 s` 8T on
`ClpBackend`); see [SDDP with a cut pool](tutorials/sddp-cut-pool.md) and
[benchmarks & comparison](benchmarks.md).

Two `Preferences.jl` execution modes cover development and deployment:
- **`"dev"` (default)**: fast interactive compilation (`~2.0 s` cold build +
  solve on a 25-family `@model`, `~50 ms` `Revise` edits).
- **`"trim_safe"`**: zero-allocation hot loop and standalone AOT executables
  via `juliac --trim=safe`.

See [benchmarks & comparison](benchmarks.md) for the staged side-by-side code
comparison and reproduction command.

## Where to go next

1. **[Install](installation.md)** and run **[your first model](tutorials/first-model.md)**.
2. Validate business helpers with `safe_mode=true` in **[business functions](tutorials/business-functions.md)**.
3. Port an existing loop with **[from JuMP to ReactiveModel](guide/from-jump.md)**
   (or build models programmatically with the **[callback API](tutorials/first-model-functional.md)**).
4. Explore **[network flow](tutorials/indexed-families.md)**,
   **[reservoir stage & parallelism](tutorials/bellman-recursion.md)** and
   **[a small SDDP loop](tutorials/sddp.md)**.
