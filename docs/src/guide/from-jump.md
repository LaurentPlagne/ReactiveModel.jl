# Translating a JuMP model to ReactiveModel

[JuMP](https://jump.dev/JuMP.jl/stable/),
[MathOptInterface](https://jump.dev/MathOptInterface.jl/stable/) (MOI) and
[ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/) (POI)
form Julia's general-purpose mathematical optimization ecosystem. They support a
wide range of problem classes (linear, mixed-integer, quadratic, conic and
nonlinear), solver callbacks, bridges, and arbitrary structural modifications
such as adding or deleting variables and constraints between solves.

ReactiveModel addresses a narrower, complementary case: **a fixed-structure
linear or mixed-integer linear program (LP/MILP) solved repeatedly across
changing parameter points**, where you want one declarative formulation to serve
both initial assembly and incremental numerical updates.

This guide provides a systematic checklist and translation reference—useful both
when migrating an existing JuMP loop by hand and when instructing a coding agent
to translate a project.

## 1. Check whether the model fits ReactiveModel's contract

Before translating a JuMP model, verify three structural conditions:

| Requirement | Fits ReactiveModel | Keep JuMP / MOI / POI instead |
| :--- | :--- | :--- |
| **Expression class** | Decision variables appear only in affine (linear) terms; parameter/data formulas may be arbitrarily nonlinear | Quadratic, conic or general nonlinear expressions of decision variables |
| **Index spaces & domains** | Variable/constraint index sets and variable domains (`:continuous`, `:integer`, `:binary`) stay fixed across repeated solves | Inner solve loops that add or delete columns/rows dynamically at every step (e.g. column generation or lazy-constraint callbacks) |
| **Solver interaction** | Standard LP/MILP solve, objective, primal, LP row dual and activity queries on supported backends (`HiGHSBackend`, `ClpBackend`, optional extensions) | Solver-specific MOI attributes, lazy/user-cut callbacks, or solvers not covered by a ReactiveModel backend |

If cuts or rows grow only occasionally (for example between outer SDDP training
passes), you can either preallocate a fixed pool of inactive rows and call
[`rebuild!`](@ref) when coefficients change (see the
[SDDP tutorial](../tutorials/sddp.md)), or construct a new [`ProblemDefinition`](@ref)
when dimensions change.

## 2. Split inputs into `ConstData` and `point`

In a typical JuMP codebase, build and update functions read from a mix of study
structures, arrays and loop variables. Partition those inputs into two roles:

1. **Study data (`data` inside [`ConstData`](@ref))**: arrays, matrices,
   dictionaries, network graphs and configuration structs. Held by reference and
   treated as read-only during a solve loop. If study arrays are mutated between
   phases, call `rebuild!(problem)` before solving again.
2. **Parameter point (`point` inside [`Parameters`](@ref))**: a small `isbits`
   `NamedTuple` or immutable `struct` (such as `(t=1, scenario=3, initial_stock=45.0)`)
   holding what varies from solve to solve. Every solve on a given `LinearProblem`
   must pass the exact same concrete type for `point`.

## 3. Construct-by-construct translation reference

| JuMP pattern | ReactiveModel equivalent | Migration notes |
| :--- | :--- | :--- |
| `model = Model(HiGHS.Optimizer)` | `@model Name(data, point) begin ... end` then `LinearProblem(ConstData(Name(data), data), init_point; backend=HiGHSBackend(), safe_mode=true)` | Start with `safe_mode=true` during migration to verify every update condition automatically |
| `@variable(model, l <= x[i in I] <= u)` | `@variable x[i in data.I] in [l, u]` | Bounds `l`, `u` may depend on `data`, `point` and `i`, never on decision variables; `I` may depend only on `data` |
| `@variable(model, x >= 0, Int)` / `Bin` | `@variable x >= 0.0 domain=:integer` / `domain=:binary` | Domains are fixed at definition time (`HiGHSBackend` supports integer and binary) |
| `fix(x[i], v; force=true)` | `@variable x[i in data.I] in [v, v]` | Express fixed values as equal lower and upper bounds depending on `point` |
| `@expression(model, cap, f(data, t))` *(no decision variables)* | Setup alias `cap = f(data, point.t)` inside `@model`, or a pure helper function outside `@model` | Setup bindings can only hold scalar/data/parameter values, **never** decision-variable expressions |
| `@expression(model, gen, sum(x[i] for i in I))` *(contains variables)* | Inline `sum(x[i] for i in data.I)` in `@constraint` / `@objective`, or compose objectives with [`compose_objectives`](@ref) | Variable-containing subexpressions cannot be bound to local variables inside `@model`; for procedural assembly, use the [functional API](../tutorials/first-model-functional.md) |
| `for i in I; if active(i); @constraint(model, ...); end; end` | `@constraint cname[i in data.I; active(data, i)] ...` | `@model` is declarative: `for` loops and `if` blocks around declarations are rejected; use indexed families and `; filter` conditions depending on `data` |
| Point-dependent row activation | `@constraint cname[i in data.I] (point.active ? 1.0 : 0.0) * x[i] <= (point.active ? rhs : 0.0)` | Keep row keys fixed across `point`; use conditional scalar coefficients/bounds when a constraint is neutralized at certain points |
| `sum(x[i, j] for i in I for j in J)` | `sum(x[i, j] for i in data.I, j in data.J)` or `sum(sum(x[i, j] for j in J(i)) for i in data.I)` | Use comma-separated iterators (with optional single `if` filter) or nested `sum(...)` calls |
| `set_normalized_rhs`, `set_normalized_coefficient`, `set_objective_coefficient`, `set_upper_bound` | **None needed** — delete the separate update routine | Parameter dependencies in `@model` drive incremental diffing automatically on `solve(problem, new_point)` |
| `optimize!(model)` + status check | `sol = solve(problem, point)` or `objective_value(problem, point)` | Non-optimal outcomes throw [`SolveError`](@ref) (`err.status`); catch `SolveError` if infeasible probes are expected |
| `value(x[i])`, `dual(c[i])`, `value(c[i])` | `primal(sol, :x, i)`, `dual(sol, :c, i)`, `activity(sol, :c, i)` | `sol` is a **reusable live view** updated by the next solve: copy values you want to keep across iterations |

### Common pitfalls to watch for

1. **Helper functions and global state**: helper functions called from `@model`
   must be deterministic functions of their explicit `(data, point, ...)`
   arguments. Passing `point` as a whole to `helper(data, point)` is supported
   and infers a conservative whole-point dependency.
2. **Normalized `activity` and `dual` signs**: ReactiveModel moves affine
   constants to the right-hand side (`x + 1.0 == d` is stored as `x == d - 1.0`).
   [`activity`](@ref) returns the variable part (`x`), while [`objective_value`](@ref)
   includes objective constants. Check dual signs on one reference point when
   porting sensitivity or Benders/SDDP cut formulas, because JuMP/MOI and native
   LP backends can use opposite sign conventions on `<=` / `>=` / `==` rows.
3. **Uniform concrete `point` type**: `(t=1, limit=5.0)` and `(t=1, limit=5)`
   have different concrete types (`Float64` vs `Int`). Construct points with
   consistent types (e.g. `Float64(limit)` or a dedicated `struct`).

## 4. Side-by-side before-and-after example

Consider a two-generator dispatch problem with load-shedding slack where
generator availability, demand and fuel price multiplier vary across operating
points:

```@raw html
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem;align-items:start;">
<div>
<p><strong>Persistent JuMP (build + manual <code>solve_jump_point!</code>)</strong></p>
```

```julia
using JuMP, HiGHS

function build_jump_dispatch(data)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    G = 1:length(data.capacity)
    @variable(model, 0.0 <= prod[g in G] <= data.capacity[g])
    @variable(model, 0.0 <= shed <= data.max_shed)
    @constraint(model, balance,
        sum(prod[g] for g in G) + shed == data.demand[1])
    @objective(model, Min,
        sum(data.cost[g] * prod[g] for g in G) +
        data.penalty * shed)
    return (; model, prod, shed, balance)
end

function solve_jump_point!(state, data, point)
    for g in eachindex(data.capacity)
        set_upper_bound(state.prod[g],
            data.capacity[g] * point.availability)
        set_objective_coefficient(state.model, state.prod[g],
            data.cost[g] * point.fuel_index)
    end
    set_normalized_rhs(state.balance, data.demand[point.t])
    optimize!(state.model)
    return objective_value(state.model)
end

data = (
    capacity=[80.0, 60.0], cost=[40.0, 70.0],
    demand=[100.0, 125.0], max_shed=50.0, penalty=500.0,
)
state = build_jump_dispatch(data)

p2   = (t=2, availability=0.75, fuel_index=1.2)
cost = solve_jump_point!(state, data, p2)
```

```@raw html
</div>
<div>
<p><strong>ReactiveModel (single <code>@model</code> definition)</strong></p>
```

```julia
using ReactiveModel

@model DispatchWithReserve(data, point) begin
    G = 1:length(data.capacity)
    @variable prod[g in G] in [
        0.0, data.capacity[g] * point.availability
    ]
    @variable shed in [0.0, data.max_shed]
    @constraint balance (
        sum(prod[g] for g in G) + shed == data.demand[point.t]
    )
    @objective Min (
        sum(data.cost[g] * point.fuel_index * prod[g] for g in G) +
        data.penalty * shed
    )
end

data = (
    capacity=[80.0, 60.0], cost=[40.0, 70.0],
    demand=[100.0, 125.0], max_shed=50.0, penalty=500.0,
)
study   = ConstData(DispatchWithReserve(data), data)
p1      = (t=1, availability=1.0, fuel_index=1.0)
problem = LinearProblem(study, p1; backend=HiGHSBackend(), safe_mode=true)

p2   = (t=2, availability=0.75, fuel_index=1.2)
sol  = solve(problem, p2)
cost = objective_value(sol)
```

```@raw html
</div>
</div>
```

### Executed verification of the translated model

```@example from_jump
using ReactiveModel

@model DispatchWithReserve(data, point) begin
    G = 1:length(data.capacity)
    @variable prod[g in G] in [0.0, data.capacity[g] * point.availability]
    @variable shed in [0.0, data.max_shed]
    @constraint balance sum(prod[g] for g in G) + shed == data.demand[point.t]
    @objective Min (
        sum(data.cost[g] * point.fuel_index * prod[g] for g in G) +
        data.penalty * shed
    )
end

data = (
    capacity = [80.0, 60.0],
    cost = [40.0, 70.0],
    demand = [100.0, 125.0],
    max_shed = 50.0,
    penalty = 500.0,
)

initial_point = (t = 1, availability = 1.0, fuel_index = 1.0)
study   = ConstData(DispatchWithReserve(data), data)
problem = LinearProblem(study, initial_point; backend = HiGHSBackend(), safe_mode = true)

# Point 1: 80 MW on unit 1 + 20 MW on unit 2 -> 40*80 + 70*20 = 4600
sol1 = solve(problem, initial_point)
step1 = (
    cost = objective_value(sol1),
    prod = [primal(sol1, :prod, g) for g in 1:2],
    shed = primal(sol1, :shed),
    price = dual(sol1, :balance),
)
@assert isapprox(step1.cost, 4600.0)
@assert step1.prod ≈ [80.0, 20.0]
@assert isapprox(step1.shed, 0.0)
@assert isapprox(step1.price, 70.0)

# Point 2: lower availability (0.75 -> caps 60 and 45, total 105 < 125 -> 20 MW shed)
point2 = (t = 2, availability = 0.75, fuel_index = 1.2)
sol2 = solve(problem, point2)
step2 = (
    cost = objective_value(sol2),
    prod = [primal(sol2, :prod, g) for g in 1:2],
    shed = primal(sol2, :shed),
)
@assert isapprox(step2.cost, 48.0 * 60.0 + 84.0 * 45.0 + 500.0 * 20.0)
@assert step2.prod ≈ [60.0, 45.0]
@assert isapprox(step2.shed, 20.0)
@assert all(c.missed == 0 for c in update_report(problem))
(step1.cost, step2.cost)
```

## 5. Recommended verification workflow

1. **Develop in `"dev"` mode with `safe_mode=true`**: `"dev"` is the default
   `execution_mode`, keeping compilation and `Revise` edits fast while
   `safe_mode=true` reevaluates every formula on each solve and checks inferred
   or explicit `update_when` clauses.
2. **Cross-check against the reference JuMP model**: run both implementations on
   a representative grid of points. Compare `objective_value` and primal
   feasibility first; on degenerate LPs, distinct primal or dual vectors can
   share the same optimal objective value.
3. **Inspect `update_report(problem)`**: verify `missed == 0` across all
   components before switching to `safe_mode=false` (for example with
   `similar(problem; safe_mode=false)`).
4. **Enable `"trim_safe"` only when needed**: once the formulation is validated,
   set `execution_mode = "trim_safe"` in `LocalPreferences.toml` (or pass
   `mode=:trim_safe`) if your application requires zero-allocation warm inner
   loops or AOT compilation with `juliac --trim=safe`. See
   [compiling applications with trimming](trimming.md).
