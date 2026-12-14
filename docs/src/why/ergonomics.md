# Modeling approaches

Julia offers mature, well-established tools for mathematical optimization.
Choosing how to represent and update an optimization problem depends on the
problem class, whether the model's structure evolves between solves, solver
requirements, and how parameter dependencies are maintained in application code.

## Ecosystem overview

- **[JuMP](https://jump.dev/JuMP.jl/stable/)** is Julia's standard algebraic
  modeling language. It supports linear, mixed-integer, quadratic, conic and
  nonlinear optimization across dozens of open-source and commercial solvers, as
  well as solver callbacks and arbitrary structural changes. A JuMP model can be
  kept in memory and modified incrementally between solves; see JuMP's manual on
  [modifying constraints](https://jump.dev/JuMP.jl/stable/manual/constraints/#Modify-a-constant-term)
  and variable bounds.
- **[MathOptInterface](https://jump.dev/MathOptInterface.jl/stable/) (MOI)** is
  the foundational solver abstraction layer underlying JuMP. Using MOI directly
  gives fine-grained control over variable/constraint indices, sets, bridges and
  in-place modification operations across solvers.
- **[ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/)
  (POI)** builds on JuMP and MOI to represent parameters explicitly inside an
  optimization model so parameter values can be updated and re-solved without
  manual coefficient bookkeeping.
- **ReactiveModel** focuses on a narrower, specialized problem class:
  **fixed-structure linear and mixed-integer linear programs (LPs/MILPs)** solved
  repeatedly across `isbits` parameter points. Formulas of `(study_data, point)`
  are written once (via `@model` or callbacks), dependencies are inferred or
  checked via `safe_mode`, and numerical deltas are sent directly to persistent
  backends.

Each project's own documentation is the authoritative reference for its features
and supported problem classes.

## Comparing the contracts

| Approach | Typical strengths | How parameter changes are expressed |
| :--- | :--- | :--- |
| **JuMP** (imperative updates) | Broadest model classes (LP to NLP/conic), dynamic row/column additions, callbacks, wide solver support | Build the model once, then call `set_normalized_rhs`, `set_normalized_coefficient`, `set_upper_bound` or `fix` in an update function |
| **JuMP + POI** | Algebraic JuMP syntax with first-class parameter objects across MOI solvers | Declare parameters in the model and update parameter values before `optimize!` |
| **Direct MOI / C API** | Explicit low-level control over indices, memory layout and solver-specific attributes | Manage column/row indices and modification calls directly |
| **ReactiveModel** | Single formula definition for both assembly and diffing on fixed-topology LP/MILP families; `"dev"` and `"trim_safe"` (`juliac`) modes | Write bounds, equations and costs as functions of `(data, point)`; pass the next `point` to `solve(problem, point)` |

### Side-by-side comparison

```@raw html
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem;align-items:start;">
<div>
<p><strong>Persistent JuMP (build + explicit setter routine)</strong></p>
```

```julia
function build_dispatch(data)
    model = Model(HiGHS.Optimizer)
    @variable(model, 0.0 <= prod[g in 1:data.G] <= data.cap[g])
    @constraint(model, bal, sum(prod[g] for g in 1:data.G) == data.demand[1])
    @objective(model, Min, sum(data.cost[g] * prod[g] for g in 1:data.G))
    return (; model, prod, bal)
end

function update_dispatch!(m, data, t, availability)
    for g in 1:data.G
        set_upper_bound(m.prod[g], data.cap[g] * availability)
    end
    set_normalized_rhs(m.bal, data.demand[t])
    optimize!(m.model)
end

data = (G=2, cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
m    = build_dispatch(data)
update_dispatch!(m, data, 1, 1.0)
update_dispatch!(m, data, 2, 0.9)
```

```@raw html
</div>
<div>
<p><strong>ReactiveModel (one formula for assembly & diffing)</strong></p>
```

```julia
@model Dispatch(data, point) begin
    @variable prod[g in 1:data.G] in [0.0, data.cap[g] * point.availability]
    @constraint bal sum(prod[g] for g in 1:data.G) == data.demand[point.t]
    @objective Min sum(data.cost[g] * prod[g] for g in 1:data.G)
end

data  = (G=2, cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
prob  = LinearProblem(Dispatch, data, (t=1, availability=1.0))

cost1 = objective_value(prob, (t=1, availability=1.0))
sol = solve(prob, (t=2, availability=0.9))
```

```@raw html
</div>
</div>
```

Conversely, if your workflow requires nonlinear constraints, conic sets, lazy
constraint callbacks, or adding/removing variables dynamically inside the solve
loop, JuMP and MOI are designed directly for those capabilities, whereas
ReactiveModel intentionally restricts its `@model` grammar (see
[DSL grammar](../guide/dsl.md)).

For a practical guide to converting an existing fixed-structure JuMP loop, see
[translating a JuMP model to ReactiveModel](../guide/from-jump.md).

## Fair empirical comparisons

When benchmarking modeling approaches on a specific workload:

1. Solve the exact same mathematical formulation and verify objective values and
   primal feasibility before comparing runtimes.
2. Keep the native solver and solver tolerances matched when isolating frontend
   update overhead; report complete frontend + solver configurations when solvers
   differ.
3. State clearly which update policy is measured (for example, unconditional
   setters vs block-guarded setters in JuMP, or `safe_mode=true` vs
   `safe_mode=false` and `execution_mode = "dev"` vs `"trim_safe"` in
   ReactiveModel).

See [measuring repeated solves](performance.md) and the
[benchmark method](../benchmarks.md) for the reproducible synthetic cascade
protocols included in this repository.
