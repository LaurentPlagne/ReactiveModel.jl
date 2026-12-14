# API reference

Use this page to look up constructors and callbacks after working through the
[first model](tutorials/first-model.md) or the
[functional tutorial](tutorials/first-model-functional.md). Names can be qualified
with `import ReactiveModel as RM`.

Numerical callbacks receive the study payload and parameter value. The public
contract is [data and dependencies](guide/concepts.md); result lifetime and
nonoptimal outcomes are described in [the solve cycle](guide/solve-cycle.md).
The API is experimental. Backend implementation details may change.
See [upgrading an existing client](installation.md#Upgrading-an-existing-client)
for the optional compatibility import and naming rules.

## Study, points and model

```@docs
ReactiveModel
ConstData
Parameters
ProblemDefinition
LinearProblem
ReactiveModel.Workspace
SolveError
execution_mode
set_execution_mode!
```

## Declarative DSL

`@model` supports standard Julia docstrings (`"""...""" @model Foo(data, point) begin ... end`).

```@docs
@model
ReactiveModel.@variable
ReactiveModel.@objective
ReactiveModel.@constraint
ReactiveModel.@external_variables
@coeff
```

## Mathematical families

```@docs
ReactiveModel.AbstractVariable
ReactiveModel.VariableTag
VariableBlock
ReactiveModel.lower_bound
ReactiveModel.upper_bound
ReactiveModel.variable_bounds
ReactiveModel.AbstractConstraint
ReactiveModel.ConstraintTag
ConstraintBlock
ReactiveModel.lhs_terms!
ReactiveModel.rhs_value
ReactiveModel.AbstractObjective
ReactiveModel.ObjectiveTag
Objective
compose_objectives
ReactiveModel.objective_terms!
```

## Change predicates

The DSL infers predicates from syntax unless an explicit condition replaces
inference. Function-based families use their supplied predicates. A predicate
that suppresses reevaluation must cover every dependency of its component.


```@docs
ReactiveModel.has_changed
ReactiveModel.lhs_has_changed
ReactiveModel.rhs_has_changed
```

## Safe update checks

Pass `safe_mode=true` when constructing a `LinearProblem` to reevaluate all
formulas independently of change predicates, including at identical points.
Actual numerical differences are applied and observations can be inspected
after a control-loop run. See the [business-function tutorial](tutorials/business-functions.md).
For composed objectives, predicates are combined with a short-circuit OR and
any requested update reevaluates every fragment. Safe mode compares and reports
the single aggregate objective; it does not identify a faulty fragment predicate.

```@docs
ReactiveModel.UpdateCheck
update_report
reset_update_report!
```

## Solving and results

`Solution` is a reused live view, not a retained record of one point. Copy values
you need before another solve. Failed solves and rebuilds invalidate live results.
`activity` uses normalized variable terms; LP duals are unavailable for MILPs.


```@docs
solve
rebuild!
invalidate!
invalidate_keys!
Base.close(lp::LinearProblem)
ReactiveModel.objective_value
termination_status
is_optimal
primal
primal_values
dual
activity
ReactiveModel.variable_bounds_values
ReactiveModel.Solution
snapshot
ReactiveModel.SolutionSnapshot
```

## Introspection and coefficients

```@docs
set_coeff!
ReactiveModel.iteration_space
ReactiveModel.constraint_sense
ReactiveModel.variable_block_names
ReactiveModel.constraint_block_names
ReactiveModel.variable_block_keys
ReactiveModel.variable_block_offset
ReactiveModel.constraint_block_keys
ReactiveModel.constraint_block_offset
ReactiveModel.variable_column
ReactiveModel.constraint_row
ReactiveModel.full_type_string
```

## Backends

Custom storage can override the qualified result methods below. These public
extension points are not exported into the user's namespace. See the
[design guide](guide/design.md).

```@docs
ReactiveModel.AbstractBackend
HiGHSBackend
TinyHiGHSBackend
ClpBackend
ClpJLBackend
CPLEXBackend
XpressBackend
set_backend_option!
ReactiveModel.backend_write_to_file
ReactiveModel.backend_status
ReactiveModel.backend_objective_value
ReactiveModel.backend_primal_value
ReactiveModel.backend_dual_value
```


### Implementing a backend

These operations use qualified names or explicit imports. The [backend
guide](backends.md) lists the supported capabilities of each adapter.

```@docs
ReactiveModel.initialize!
ReactiveModel.backend_set_verbose_flag!
ReactiveModel.backend_change_col_bounds!
ReactiveModel.backend_change_cols_bounds!
ReactiveModel.update_variable_block_bounds!
ReactiveModel.update_constraint_rhs!
ReactiveModel.update_constraint_variable_coefficients!
ReactiveModel.backend_update_objective_coefficients!
ReactiveModel.backend_set_objective_sense!
ReactiveModel.backend_solve!
ReactiveModel.backend_has_duals
ReactiveModel.backend_change_cols_bounds_scratch
ReactiveModel.backend_flush_row_bounds!
ReactiveModel.update_constraint_block_rhs!
ReactiveModel.backend_reset_basis!
```

## Migrating imports

```@docs
ReactiveModel.Legacy
```
