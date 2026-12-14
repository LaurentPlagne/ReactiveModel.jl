# ReactiveModel.jl

[![CI](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-manual-blue.svg)](https://laurentplagne.github.io/ReactiveModel.jl/)

Write a linear or mixed-integer model **once** and solve it at many parameter
points. ReactiveModel infers which bounds, coefficients and right-hand sides
depend on the point. It updates a persistent solver when the numbers change.

Use it for fixed-structure LP/MILP families in simulations, scenario sweeps
and dynamic programming. For nonlinear or conic models, solver callbacks or
frequent structural edits, consider [JuMP](https://jump.dev/JuMP.jl/stable/).

[Manual](https://laurentplagne.github.io/ReactiveModel.jl/) ·
[First model](https://laurentplagne.github.io/ReactiveModel.jl/tutorials/first-model/) ·
[From JuMP](https://laurentplagne.github.io/ReactiveModel.jl/guide/from-jump/) ·
[API and migration](https://laurentplagne.github.io/ReactiveModel.jl/api/)

## Install

Requires Julia 1.12 or later. HiGHS (LP/MILP) and Clp (LP) are included.

```julia
using Pkg
Pkg.add(url="https://github.com/LaurentPlagne/ReactiveModel.jl")
```

## Solve two dispatch problems

Two generators meet demand at minimum cost. In the second period demand rises,
available capacity drops and fuel becomes more expensive.

```julia
using ReactiveModel

@model Dispatch(data, point) begin
    G = eachindex(data.cap)
    @variable p[g in G] in [0.0, data.cap[g] * point.avail]
    @constraint balance sum(p[g] for g in G) == data.demand[point.t]
    @objective Min sum(data.cost[g] * point.fuel * p[g] for g in G)
end

data = (cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
p1 = (t=1, avail=1.0, fuel=1.0)
p2 = (t=2, avail=0.9, fuel=1.1)

prob = LinearProblem(Dispatch, data, p1)
cost1 = objective_value(prob, p1)  # 4600.0
cost2 = objective_value(prob, p2)  # 6094.0
```

The first call builds and solves the model. The second updates the bounds,
balance and costs. The solver decides whether to reuse its basis.

## Three rules for repeated solves

1. **Keep the point type fixed.** Use a small `isbits` named tuple or struct.
   Put arrays in `data`. Static models also support `LinearProblem(Plan, data)`.
2. **Tell the model about data edits.** Call `rebuild!(prob)` on each sharing
   problem, or [invalidate every affected family or key](docs/src/guide/concepts.md).
   Changed keys or key order require a new problem.
3. **Save results explicitly.** `solve` reuses a live solution. Store scalar costs
   as above, copy one family or keep a complete snapshot.

```julia
sol = solve(prob, p1)
saved = snapshot(sol)
output = copy(primal_values(sol, :p))
solve(prob, p2)
@assert objective_value(saved) ≈ 4600 && objective_value(sol) ≈ 6094
@assert output ≈ [80.0, 20.0]
```

## Coming from JuMP

The equations above also define the updates. Here is the equivalent persistent
JuMP model with explicit setters. See the [migration guide](docs/src/guide/from-jump.md)
and [comparison with JuMP + ParametricOptInterface](docs/src/why/ergonomics.md).

<details>
<summary>Show the JuMP implementation</summary>

Run in a separate session with JuMP and HiGHS installed.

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

data = (cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
s    = build_dispatch(data)

p1   = (t=1, avail=1.0, fuel=1.0)
p2   = (t=2, avail=0.9, fuel=1.1)
cost1 = solve_step!(s, data, p1)  # 4600.0
cost2 = solve_step!(s, data, p2)  # 6094.0
```

</details>

## Performance

Median of five warmed runs of the [3,360-LP hydro-thermal study](docs/src/benchmarks.md)
with HiGHS on one thread (Apple M1 Max, Julia 1.13.2, 14 December 2026).

| Implementation | Time |
| --- | ---: |
| ReactiveModel (`dev`, default) | 1.72 s |
| ReactiveModel (`trim_safe`) | 1.68 s |
| JuMP, flat buffers and `direct_model` | 1.85 s |
| JuMP, guarded updates | 1.92 s |
| JuMP, idiomatic updates | 3.13 s |

The machine was shared. Both modes overlap in [timing samples](docs/src/assets/sdp-modes-2026-12-14.toml).
They differ most in Julia allocations. The manual also covers
[Clp and SDDP](docs/src/tutorials/sddp-cut-pool.md),
[parallel workspaces](docs/src/tutorials/bellman-recursion.md) and
[native compilation](docs/src/guide/trimming.md).

**Upgrading an existing client?** Advanced functions remain available as
`ReactiveModel.name`. Add `using ReactiveModel.Legacy` after `using ReactiveModel`
to restore the previous unqualified callback, backend and inspection names.

## License

Laurent Plagne — <laurent.plagne@gmail.com>. Released under the [MIT license](LICENSE).
