# Data and dependencies

ReactiveModel separates a mathematical definition, study inputs and the point
used for one solve. Understanding this separation is necessary for correct
caching and numerical updates.

## Definition, data and point

| Object | Role | What may change |
| :--- | :--- | :--- |
| `ProblemDefinition` | Variable/constraint families, keys, domains, relations and objective | Create a new definition when families or keys change |
| `ConstData` | Definition and study payload, held by reference | Notify each problem of numerical edits |
| Parameter point | Selectors and numerical state for one solve | Values may change; the concrete `isbits` type stays fixed |
| `LinearProblem` | Mutable numerical workspace and backend | Updated by `solve`, `objective_value` and `rebuild!` |

```@raw html
<div class="rm-diagram" tabindex="0" role="group" aria-label="Definition, inputs and owned numerical state">
```

![The fixed definition and study payload are held by reference in ConstData. The changing point feeds one LinearProblem's private numerical workspace and persistent backend. Mutated study data requires rebuilding or invalidating affected entries on every sharing problem; changed families or keys require a new definition.](../assets/mechanism-model-state.svg)

```@raw html
</div>
```

Study data can contain arrays, dictionaries and mutable structs. Their lengths
need not be encoded in types. The parameter point can be a named tuple such as
`(t=1, scenario=2)` or an immutable struct of numbers. Ordinary arrays are not
`isbits` and belong in study data. A fixed-size numerical state can use a tuple.

ReactiveModel stores the preceding point by value. It does not copy study arrays
or monitor their mutations. For one problem, all points must have the same
concrete type, including field names and field types.

## Updating study data

During a solve, keep the data and all shared arrays read-only. Between solves,
choose the narrowest operation that covers **every** dependency. The model
does not observe array mutations. A different point alone can leave stale values.

| What changed? | What to do before reading results |
| --- | --- |
| Only the point | `solve(problem, point)` with the same concrete point type |
| A known family, objective or key | `invalidate!(problem, :balance)`, `invalidate!(problem, :objective)` or `invalidate!(problem, :production, 1)` and solve |
| Several keys in a family | `invalidate_keys!(problem, :flow, [(1, 2), (2, 3)])` and solve |
| Unknown numerical dependencies | `rebuild!(problem)` and solve |
| Family names, key values, key order, dimensions, domains or senses | Construct a new definition and problem |

For instance, a change to the first generator's capacity affects only one
variable bound. Each problem sharing the array needs its own notification.
The following example compares targeted invalidation with a full rebuild.

```@example study_contract
using ReactiveModel

@model StudyContractDispatch(data, point) begin
    @variable production[g in 1:2] in [0.0, data.capacity[g]]
    @constraint balance production[1] + production[2] == data.demand[point.t]
    @objective Min 10.0 * production[1] + 20.0 * production[2]
end

data = (capacity=[10.0, 10.0], demand=[5.0, 9.0])
problem = LinearProblem(StudyContractDispatch, data, (t=1,))
initial_cost = objective_value(problem, (t=1,))
@assert isapprox(initial_cost, 50.0)

other = similar(problem)
data.capacity[1] = 2.0
invalidate!(problem, :production, 1)
rebuild!(other)
new_cost = objective_value(problem, (t=1,))
@assert new_cost ≈ 80.0
@assert new_cost ≈ objective_value(other, (t=1,))
(initial_cost, new_cost)
```

Rebuilding keeps the definition and family keys, invalidates earlier results,
and reconstructs numerical data. Buffers may be reallocated. Before a first
solve, numerical construction can remain pending until a point is supplied.

Stop all solves and result queries before modifying shared data. Invalidate
every affected component on every sharing problem, including the objective
when it reads the same array. [`invalidate!`](@ref) without a target forces
reevaluation of all formulas against the existing solver. Use [`rebuild!`](@ref)
if your adapter cannot apply the changes incrementally.

In a controlled loop, a version field can drive reevaluation **only when**
every changed component has a condition covering it. The [cut pool example](../tutorials/sddp-cut-pool.md)
updates one family with `update_when :ncuts`. Replacing an existing cut without
changing that count requires an explicit invalidation. An audit with
`safe_mode=true` checks only transitions actually visited.

The short constructor `LinearProblem(Dispatch, data, p1)` creates a definition
and associates it with the study arrays. For several problems sharing a
definition, prepare `study = ConstData(Dispatch, data)` once and use
`LinearProblem(study, p1)` or `similar(problem)`.

## Execution and safety modes

ReactiveModel separates **compile-time execution specialization**
([`execution_mode`](@ref), configured via `Preferences.jl` or `mode=`) from
**runtime condition checking** (`safe_mode` on [`LinearProblem`](@ref)):

| Stage | `execution_mode` | `safe_mode` | Behavior |
| :--- | :--- | :--- | :--- |
| **Model development & audit** | `"dev"` *(default)* | `true` | Fast compilation and `Revise` updates; reevaluates all formulas on every solve to catch missed `update_when` dependencies |
| **Standard runs & tests** | `"dev"` *(default)* | `false` *(default)* | Fast compilation; skips unchanged components using the point snapshot and `update_when` predicates |
| **Hot loops & `juliac` AOT** | `"trim_safe"` | `false` | Concrete per-family specialization and static `@cfunction` boundary; common warmed scalar updates can avoid Julia allocations |

Both `"dev"` and `"trim_safe"` enforce the exact same `isbits` parameter,
concrete-key and study-data contracts.

## Inferred dependencies

Start application development with `LinearProblem(...; safe_mode=true)`.
This mode reevaluates all numerical formulas on every solve, independently of
the inferred or explicit conditions below, and applies actual differences.
`update_report(problem)` records changes that a condition would have missed and
reevaluations without numerical change. The constructor default is `false` for
existing code. See [business functions and safe updates](../tutorials/business-functions.md)
for the recommended validation workflow and its limits.

The DSL examines each numerical formula and the setup assignments it uses.
`demand = data.demand[point.t]` makes a RHS using `demand` depend on `t`, including
through chains of aliases and tuple destructuring.

Analysis separates variable bounds, matrix coefficients, normalized RHS values
and the objective (including its constant). A component with no parameter
dependency stays invariant between rebuilds. Passing the whole point into a
helper uses a conservative whole-point comparison.

Helpers must depend on their explicit inputs. The analysis does not inspect
function bodies, detect global state changes or follow external mutations.
They can contain arbitrary deterministic calculations of `(study_data, point)`;
they do not need to be simple table accesses.
The [functional API](../tutorials/first-model-functional.md) has no syntax
analysis; its default predicates reevaluate components at distinct points.

## Affine normalization

Both sides of a constraint may contain scalar constants and variable terms.
For example, `point.a * (x + point.shift) >= point.rhs` is stored as
`point.a * x >= point.rhs - point.a * point.shift`. The matrix depends on `a`;
the normalized RHS depends on `a`, `shift` and `rhs`.

```@example affine_constants
using ReactiveModel

@model AffineConstantExample(data, point) begin
    demand = data.demand[point.t]
    @variable x in [0.0, 10.0]
    @constraint balance x + 1.0 == demand
    @objective Min x + data.fixed_cost[point.t]
end

data = (demand=[3.0, 6.0], fixed_cost=[5.0, 7.0])
problem = LinearProblem(AffineConstantExample, data, (t=1,))
first_value = objective_value(problem, (t=1,))
solution = solve(problem, (t=2,))
@assert isapprox(first_value, 7.0)
@assert isapprox(primal(solution, :x), 5.0)
@assert isapprox(objective_value(solution), 12.0)
@assert isapprox(activity(solution, :balance), 5.0)
(first_value, primal(solution, :x), objective_value(solution))
```

Objective constants are included in public objective values. `activity` reports
the normalized variable expression, excluding constants from the original
relation. Here the normalized balance is `x == demand - 1.0`, so its activity is
`5.0` at the second point. See [DSL grammar](dsl.md) for supported affine forms.

## Choosing a reactivity condition

Use inference first. If an explicit condition is needed, choose a field name,
a nonempty tuple of field names, or a predicate with two named arguments:

| Form | Meaning at a distinct point |
| :--- | :--- |
| `update_when :t` | Reevaluate when field `t` changes |
| `update_rhs_when (:t, :scenario)` | Reevaluate when either field changes |
| `update_when ((previous, current) -> rule(previous, current))` | Reevaluate when the predicate returns `true` |
| `update_when false` | Keep invariant between rebuilds |
| `update_when true` | Reevaluate at each distinct point |

Generated comparisons and the whole-point cache use `isequal`: two `NaN` values
compare equal; `0.0` differs from `-0.0`. A custom predicate chooses its own
comparison semantics. With `safe_mode=false`, the whole-point cache skips
predicates at an unchanged point, even for `update_when true`. Safe mode
reevaluates the formulas at an unchanged point too.

An explicit condition replaces inference for that component. It must cover all
dependencies, including affine constants after normalization. A missing dependency
can leave stale numbers in the solver with `safe_mode=false`. Safe mode
reevaluates the component, corrects detected differences and records the miss.

```@example reactivity_conditions
using ReactiveModel

@model ExplicitReactivity(data, point) begin
    @variable x in [0.0, point.limit] update_when :limit
    @constraint floor point.a * (x + point.shift) >= point.rhs update_lhs_when :a update_rhs_when (:a, :shift, :rhs)
    @objective Min point.cost * x + point.offset update_when ((previous, current) -> !isequal((previous.cost, previous.offset), (current.cost, current.offset)))
end

p = (limit=10.0, a=1.0, shift=1.0, rhs=3.0, cost=2.0, offset=7.0)
problem = LinearProblem(ExplicitReactivity, nothing, p)
@assert isapprox(objective_value(problem, p), 11.0)
q = (limit=9.0, a=2.0, shift=0.5, rhs=7.0, cost=4.0, offset=9.0)
solution = solve(problem, q)
@assert isapprox(primal(solution, :x), 3.0)
@assert isapprox(objective_value(solution), 21.0)
objective_value(solution)
```

`update_lhs_when` and `update_rhs_when` apply only to constraints. A general
`update_when` supplies both; a specific clause overrides it regardless of order.
Repeated clauses and malformed field tuples or predicates are rejected.

Compatibility forms include `when`, `changed_when`, `lhs_when`, `rhs_when`,
unquoted fields, and implicit `o`/`n` expressions. The older `changed(expr)`,
`δ(expr)` and `diff(expr)` compare inferred dependencies of `expr`, not its
computed result. Prefer the forms above in new code.

## Families and composition

Keys in one family must have a concrete, uniform type and be unique. Integers,
symbols and tuples are supported. Use stable equality and hashing for custom
keys. Typed empty key collections are allowed and contribute no rows or columns.

Definitions expose variable and constraint collections that can be combined
with `merge`. Duplicate family names are rejected. Cross-definition references
must be declared with `@external_variables` in the DSL and supplied by the final
definition. This composition changes the definition; it is not an operation for
adding families to an already-built solver model.
