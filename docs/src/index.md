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

## Benchmarks at a glance

Measured on **288 synthetic cascade LPs** per sweep (Apple M1 Max, Julia 1.13.2;
`Small` = 50 vars / 44 rows, `Large` = 390 vars / 236 rows):

| Configuration | `Small` (1T / 8T) | `Large` (1T / 8T) | Julia heap allocs (288 LPs) |
| :--- | ---: | ---: | ---: |
| **RM (`HiGHSBackend`, `trim_safe`)** | **327 / 49 µs** | **528 / 79 µs** | **0 KB** |
| JuMP / HiGHS (named, block-guarded) | 343 / 50 µs | 639 / 95 µs | 656 – 3,968 KB |
| JuMP / HiGHS (flat preallocated buffers) | 339 / 51 µs | 558 / 83 µs | 660 – 1,980 KB |
| **RM (`ClpBackend`, `trim_safe`)** | **36 / 17 µs** | **241 / 39 µs** | **0 KB** |
| JuMP / Clp.jl (named, block-guarded) | 378 / 315 µs | 1,658 / 416 µs | 15.0 – 67.5 MB |
| JuMP / Clp.jl (flat preallocated buffers) | 378 / 314 µs | 1,617 / 402 µs | 14.9 – 65.3 MB |

And for interactive comfort vs AOT deployment (`Preferences.jl` `execution_mode`,
25-family `@model`):
- **`"dev"` (default)**: **2.0 s** cold build+solve, **~0.05 s** `Revise` edit of
  one constraint, **25 B** payload type.
- **`"trim_safe"`**: **0 B** warm Julia allocations and full
  `juliac --trim=safe` native binary support.

See [benchmarks & comparison](benchmarks.md) for full tables and reproduction scripts.

## Where to go next

1. **[Install](installation.md)** and run **[your first model](tutorials/first-model.md)**.
2. Validate business helpers with `safe_mode=true` in **[business functions](tutorials/business-functions.md)**.
3. Port an existing loop with **[from JuMP to ReactiveModel](guide/from-jump.md)**
   (or build models programmatically with the **[callback API](tutorials/first-model-functional.md)**).
4. Explore **[network flow](tutorials/indexed-families.md)**,
   **[reservoir stage & parallelism](tutorials/bellman-recursion.md)** and
   **[a small SDDP loop](tutorials/sddp.md)**.
