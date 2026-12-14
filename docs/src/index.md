# ReactiveModel.jl

Write a linear or mixed-integer model **once** and solve it at many parameter
points. ReactiveModel infers which bounds, coefficients and right-hand sides
depend on the point. It updates a persistent solver when the numbers change.

Use it for fixed-structure LP/MILP families in simulations, scenario sweeps
and dynamic programming. For nonlinear or conic models, solver callbacks or
frequent structural edits, consider [JuMP](https://jump.dev/JuMP.jl/stable/).

Start with [installation](installation.md) and [your first model](tutorials/first-model.md).
If you already use JuMP, see the [translation guide](guide/from-jump.md).

## One definition, two solves

```@example home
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
@assert cost1 ≈ 4600 && cost2 ≈ 6094 # hide
(cost1, cost2)
```

The first solve dispatches 80 and 20 MW. At the second point the cheaper
generator can deliver only 72 MW, so the other supplies 38 MW. Both prices
rise by 10%. The same equations determine the new bounds, demand and costs.

For a history of complete results, use `snapshot(solve(prob, point))`.
Read about [result lifetimes](guide/solve-cycle.md) and
[updating study arrays](guide/concepts.md) before writing a simulation loop.

## How state is organized

```@raw html
<div class="rm-diagram" tabindex="0" role="group" aria-label="Definition, inputs and owned numerical state">
```

![ConstData shares the definition and read-only study payload. A changing isbits point feeds a private workspace and persistent backend. Notify every sharing problem of study edits with rebuild! or invalidate!; changed families or keys require a new definition.](assets/mechanism-model-state.svg)

```@raw html
</div>
```

## Performance and deployment

Compare [the same workload across execution modes and solvers](benchmarks.md).
Use [safe mode](tutorials/business-functions.md) to check update conditions,
and [the trimming guide](guide/trimming.md) for standalone binaries.

## Where to go next

1. **[Install](installation.md)** and run **[your first model](tutorials/first-model.md)**.
2. Validate business helpers with `safe_mode=true` in **[business functions](tutorials/business-functions.md)**.
3. Port an existing loop with **[from JuMP to ReactiveModel](guide/from-jump.md)**
   (or build models programmatically with the **[callback API](tutorials/first-model-functional.md)**).
4. Explore **[network flow](tutorials/indexed-families.md)**,
   **[reservoir stage & parallelism](tutorials/bellman-recursion.md)** and
   **[a small SDDP loop](tutorials/sddp.md)**.
