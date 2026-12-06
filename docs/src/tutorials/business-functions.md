# Business functions and safe updates

In an application, bounds and coefficients often come from functions of the
form `f(study_data, study_parameters)`. They can contain branches, physical
correlations and other calculations. They do not need to be table lookups.
They must be deterministic from these two explicit inputs; study data retains
its read-only contract between rebuilds.

This example minimizes the operating cost of an input supplying a requested
output. Temperature and availability affect its capacity; temperature and a
boost setting affect conversion efficiency. For each fixed point the constraint
is linear in the decision variable, even though the parameter formulas are
nonlinear. The coefficients below are illustrative, not a calibrated physical model.

## Write ordinary Julia functions

The complete runnable source is `examples/business_functions.jl`. The following
excerpts are read from that file when building this page.

```@eval
using Markdown, ReactiveModel
source=read(joinpath(pkgdir(ReactiveModel),"examples","business_functions.jl"),String)
fragment=split(split(source,"function available_capacity";limit=2)[2],"\n@model BusinessDispatch";limit=2)[1]
Markdown.parse("```julia\nfunction available_capacity"*fragment*"\n```")
```

The DSL does not analyze helper bodies. Passing the complete point to a helper
gives a conservative whole-point dependency. This supports complex functions
without reproducing their logic in the driver.

## Define the numerical formulas once

```@eval
using Markdown, ReactiveModel
source=read(joinpath(pkgdir(ReactiveModel),"examples","business_functions.jl"),String)
fragment=split(split(source,"@model BusinessDispatch";limit=2)[2],"\n# A deliberately";limit=2)[1]
Markdown.parse("```julia\n@model BusinessDispatch"*fragment*"\n```")
```

There is no separate implementation of capacity, efficiency or demand in an
update routine. A control loop only supplies the next point and requests a solve.

## Start with safe mode

Use `LinearProblem(...; safe_mode=true)` while developing and validating the
application. It can also remain enabled in production when exhaustive formula
evaluation is appropriate. It reevaluates every numerical component on every
solve call, including identical points, independently of inferred or explicit
change conditions. It compares against the current numerical model and sends
only actual differences to the solver. The solver workspace is retained.

```@example business_functions
using ReactiveModel
include(joinpath(pkgdir(ReactiveModel),"examples","business_functions.jl"))
using .BusinessFunctionsExample

result=BusinessFunctionsExample.run_study()
@assert length(result.values)==8
result.values
```

The driver contains nested loops, a skipped candidate and a boost branch. Each
visited point is checked against an analytically computable solution:
`input = requested_output / conversion_efficiency`. No numerical setter or
update ordering appears in the driver.

```@eval
using Markdown, ReactiveModel
source=read(joinpath(pkgdir(ReactiveModel),"examples","business_functions.jl"),String)
fragment=split(split(source,"function run_study";limit=2)[2],"\nfunction demonstrate_missed_update";limit=2)[1]
Markdown.parse("```julia\nfunction run_study"*fragment*"\n```")
```

## Read the report before optimizing conditions

[`update_report`](@ref) returns independent snapshots of cumulative observations,
one per family/component. Initial construction is excluded.

```@example business_functions
report=update_report(result.problem)
@assert all(c.missed==0 for c in report)
[(family=c.family,component=c.component,checks=c.checks,changes=c.changes,
  missed=c.missed,unnecessary=c.unnecessary) for c in report]
```

- `missed`: numerical values changed although the condition returned false.
  Safe mode applied the change. Investigate the condition before using the
  predicate-based path.
- `unnecessary`: the condition returned true but reevaluation found no numerical
  change. This identifies an observed evaluation cost, not a useless solver
  update: RM already suppresses unchanged numerical setters.

Here capacity changes once in seven comparisons, so six reevaluations find
unchanged bounds. Inspection of `available_capacity` suggests that a condition
depending on temperature and availability could avoid those evaluations.
An unchanged value can also be caused by clipping or a branch. Observations at
visited points do not prove that a dependency can be removed everywhere.

## An incomplete condition is corrected

Suppose a capacity condition only mentions `availability`, overlooking the
temperature calculation inside `available_capacity`. The source contains this
deliberately incomplete model:

```@eval
using Markdown, ReactiveModel
source=read(joinpath(pkgdir(ReactiveModel),"examples","business_functions.jl"),String)
fragment=split(split(source,"@model IncompleteCapacity";limit=2)[2],"\nstudy_data()";limit=2)[1]
demo=split(split(source,"function demonstrate_missed_update";limit=2)[2],"\nend\n\nif abspath";limit=2)[1]
Markdown.parse("```julia\n@model IncompleteCapacity"*fragment*"\n\nfunction demonstrate_missed_update"*demo*"\n```")
```

```@example business_functions
corrected=BusinessFunctionsExample.demonstrate_missed_update()
bounds_check=only(c for c in update_report(corrected) if c.component===:bounds)
@assert bounds_check.missed==1
@assert objective_value(corrected,(temperature=35.0,availability=1.0,
    load_factor=0.7,boost=false,price=1.0))==27.0
bounds_check
```

Temperature rises from 20 to 35, availability stays at 1, and capacity falls
from 30 to 27. Safe mode applies the updated bound despite the incomplete
condition and records `missed = 1` in the report so the condition can be fixed.

## Choose the execution policy

Keep `safe_mode=true` whenever exhaustive formula evaluation is inexpensive
relative to solving. Once conditions are validated (`missed == 0` on
representative points), create a selective workspace with
`similar(result.problem; safe_mode=false)`—sharing study data while owning
independent solver state and results. Use `reset_update_report!(problem)` to
start a fresh observation window.

For repeated-solve benchmarks, zero-allocation inner loops or `juliac --trim=safe`
binaries, combine `safe_mode=false` with `execution_mode = "trim_safe"` (see
[data and dependencies](../guide/concepts.md) and
[compilation and trimming](../guide/trimming.md)). Call `rebuild!` after any
study-data mutation and create a new definition if family keys change.

From the repository root:

```sh
julia --startup-file=no --project=. examples/business_functions.jl
```
