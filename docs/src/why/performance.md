# Measuring repeated solves

Performance is a property of a workload, implementation and environment.
ReactiveModel aims to reduce repeated model assembly and avoid unnecessary
numerical updates. The effect must be measured for the application in question.

## A decision criterion

The [serial/parallel protocol](../parallel-results.md) describes a comparison on
synthetic LPs with direct RM adapters and explicit JuMP implementations. The
[comparison code](../benchmarks-jump.md) identifies the formulation and update
policies; the [input specification](../benchmark-inputs.md) defines the generated
cases. Use these as a starting point for an experiment relevant to your workload.

To decide whether to adopt RM, measure your current approach first. Check whether
numerical updates and result handling are a material fraction of total time.
Then run a matched implementation on representative points, including setup,
rebuilds and required queries. Compare validated numerical outputs before timing.
Count how many solves are needed to amortize any extra setup time and weigh the
observed saving against adaptation effort and missing capabilities. Small
same-solver differences can be irrelevant when the application spends most of
its time elsewhere.

For SDDP, [the training example](../tutorials/sddp.md) distinguishes repeated
state/noise solves from cut updates requiring rebuilds. Fixed-cut LP timings
do not measure total training time.

## Separate the execution paths

| Measurement | What it includes |
| :--- | :--- |
| Process startup | Loading Julia, packages and any compilation reached by the program |
| Construction and first solve | Definition/workspace construction, numerical assembly and initial solve; state whether compilation is included |
| Update at a new point | Dependency checks, formula evaluation, numerical updates and reoptimization |
| Same-point cache | Predicate-based reuse of the previous outcome without another optimization |
| Result extraction | Scalar queries or collection materialization, stated separately |
| Parallel throughput | Total elapsed time divided by completed problem count, with worker count recorded |

A cache measurement does not estimate the cost of a changed problem. Parallel
time per LP is a throughput normalization; it is not the latency of an
individual solve. Result extraction can be part of the application cost even
when excluded from a solver-focused timing.

## What influences runtime

Changing only a few bounds may require different work from changing matrix
coefficients. A retained LP model lets a solver reuse state when appropriate,
but neither a fixed matrix nor a persistent backend guarantees a fixed number
of pivots or the absence of refactorization. Degeneracy, conditioning, presolve,
solver options and point order can affect the outcome and work performed.

The HiGHS backend uses a direct C interface. This design choice alone does not
establish a speed advantage. A timing of a native solver call includes work
inside the solver; it cannot be interpreted as a general cost of `ccall`.

## Memory and execution modes

Benchmark paths typically use `safe_mode=false` (selective predicate updates)
after the model has been validated with `safe_mode=true` (see the
[safe-updates tutorial](../tutorials/business-functions.md)). In addition,
distinguish the two compile-time execution modes:

- `execution_mode = "dev"` (default): minimizes compilation latency using
  homogeneous containers, at the cost of small per-solve dispatch allocations.
- `execution_mode = "trim_safe"`: specializes family plans statically, avoiding
  Julia heap allocations on warm bound/RHS/cost updates.

Julia `@allocated` counters measure Julia heap allocations only and exclude
native C solver allocations. Changed sparse matrix rows, user helper allocations
and materialized result collections can still allocate in both modes; measure
them on your application's actual query path after warmup.

## Comparing frontends and solvers

Hold the native solver and solver options fixed when isolating modeling-layer
update overhead; when the solver also differs, report the full frontend + solver
pair. Always verify objective agreement and primal feasibility first (distinct
primal or dual vectors can be optimal on degenerate LPs). See the
[benchmark method](../benchmarks.md) for scripts and reproduction steps.
