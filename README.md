# ReactiveModel.jl

[![CI](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LaurentPlagne/ReactiveModel.jl/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-manual-blue.svg)](https://laurentplagne.github.io/ReactiveModel.jl/)

**[Read the documentation](https://laurentplagne.github.io/ReactiveModel.jl/)** ·
[Getting started](https://laurentplagne.github.io/ReactiveModel.jl/tutorials/first-model/) ·
[API reference](https://laurentplagne.github.io/ReactiveModel.jl/api/)

ReactiveModel is an experimental Julia library for repeatedly solving a family
of linear programs. You describe how bounds, matrix coefficients, right-hand
sides and objective coefficients depend on study data and a parameter point.
ReactiveModel keeps a solver model and updates its numerical values between
solves.

The intended use is a sequence of related problems with the same variable and
constraint families, for example in simulation, rolling-horizon optimization
or dynamic programming. The formulation and its parameter dependencies stay
together in one definition.

## Why ReactiveModel?

- **One definition to maintain.** Bounds, equations and their parameter-dependent
  formulas serve both construction and subsequent updates, including business
  functions of `(study_data, study_parameters)`.
- **Checked updates.** Start with `safe_mode=true`: every numerical formula is
  reevaluated and actual changes are applied even if a condition misses them.
  The report identifies missed changes and reevaluations without numerical change.
- **Reusable numerical workspaces.** Persistent model and scratch storage serve
  successive solves. Measure callbacks, result handling and solver state reuse
  on the execution path your application needs.
- **Two execution modes via `Preferences.jl`.** Daily development defaults to
  `"dev"` mode for fast interactive compilation, `Revise` responsiveness and
  clean debugging. Switching to `"trim_safe"` enables zero-allocation warm
  solves and static `juliac --trim=safe` compilation (validated with HiGHS at
  runtime-selected sizes).

## Install and try it

Julia 1.12 or later is required. Install directly from GitHub into a Julia
project:

```julia
using Pkg
Pkg.add(url="https://github.com/LaurentPlagne/ReactiveModel.jl")
```

Or run the getting-started script directly from a repository checkout:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. examples/getting_started.jl
```

HiGHS and Clp are installed automatically via binary JLL packages; no external
solver checkout is needed.

```julia
using ReactiveModel

@model Dispatch(data, point) begin
    @variable production[g in 1:2] in [0.0, data.capacity[g]]
    @constraint balance sum(production[g] for g in 1:2) == data.demand[point.t]
    @objective Min sum(data.cost[g] * production[g] for g in 1:2)
end

data = (capacity=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
problem = LinearProblem(ConstData(Dispatch(data), data), (t=1,);
                        backend=HiGHSBackend(), safe_mode=true)

first_cost = objective_value(problem, (t=1,))
solution = solve(problem, (t=2,))
second_cost = objective_value(solution)
production = [primal(solution, :production, g) for g in 1:2]

@assert isapprox(first_cost, 4600.0)
@assert isapprox(second_cost, 5300.0)
@assert production ≈ [80.0, 30.0]
(first_cost, second_cost, production)
```

For realistic functions and a branching control loop, see
[business functions and safe updates](docs/src/tutorials/business-functions.md),
or run `examples/business_functions.jl`. `update_report(problem)` exposes the
checks; observed unchanged values are optimization leads, not proof that a
dependency can be removed. The constructor default is `safe_mode=false`.

## Usage contract

- Study data can contain arrays, dictionaries and mutable objects. Keep their
  contents constant between rebuilds. After mutation, call `rebuild!` on every
  problem sharing the data before solving again.
- Parameter points must be `isbits` values of the same concrete type for one
  problem, such as `(t=1,)`. Dependency inference follows their use in the DSL;
  helper functions must depend on explicit inputs.
- Changing family keys or dimensions requires a new definition and problem.
- A `Solution` is a reusable live view: a later solve updates it. Copy values
  you need to retain. A failed solve or rebuild invalidates earlier results.
- Use an independent `LinearProblem` for each concurrent task.

## Execution and safety modes

`execution_mode` (compile-time dispatch via `Preferences.jl`) and `safe_mode`
(runtime predicate verification on `LinearProblem`) are independent settings:

| Workflow stage | `execution_mode` | `safe_mode` | Purpose |
| :--- | :--- | :--- | :--- |
| **Daily development & debugging** | `"dev"` *(default)* | `true` | Fast compilation & `Revise` updates, clean stacktraces, and automatic verification of every `update_when` condition |
| **Standard runs & tests** | `"dev"` *(default)* | `false` *(default)* | Fast compilation with selective predicate-based updates |
| **High-frequency loops & AOT binaries** | `"trim_safe"` | `false` | Concrete family specialization, zero-allocation warm updates and static `juliac --trim=safe` reachability |

Both `execution_mode` settings enforce the exact same mathematical, `isbits`
parameter and concrete-key contracts. To switch a project (or a dedicated AOT
build directory) to `"trim_safe"`, call `set_execution_mode!(:trim_safe)` and
restart Julia, or add a `LocalPreferences.toml` file:

```toml
[ReactiveModel]
execution_mode = "trim_safe"
```

Individual `@model` constructors, `ProblemDefinition` and `LinearProblem` also
accept `mode=:dev` or `mode=:trim_safe` inside a `"dev"` session. See
[compilation and trimming](docs/src/guide/trimming.md) for details.

## Scope and related tools

The primary target is continuous LPs with fixed variable and constraint
families. HiGHS also supports integer and binary variables through
`domain=:integer` and `domain=:binary`. Backend capabilities are summarized in
the [backend guide](docs/src/backends.md). The HiGHS backend calls `HiGHS_jll`
directly.

[JuMP](https://jump.dev/JuMP.jl/stable/),
[MathOptInterface](https://jump.dev/MathOptInterface.jl/stable/) (MOI) and
[ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/)
(POI) form Julia's mature, general-purpose mathematical optimization ecosystem,
covering broad problem classes (LP, MILP, conic and nonlinear), dynamic
structural modifications and a wide range of solvers. ReactiveModel explores a
narrower, specialized contract where fixed-structure LP/MILP formulas of
`(data, point)` drive both initial construction and incremental updates. See
[modeling approaches](docs/src/why/ergonomics.md) for an overview and
[translating a JuMP model](docs/src/guide/from-jump.md) for a step-by-step
migration guide.

Performance depends on the model, update pattern, solver and requested results.
The [serial/parallel protocol](docs/src/parallel-results.md) describes comparisons
with explicit JuMP/Clp and JuMP/HiGHS implementations on generated inputs. The
[JuMP comparison code](docs/src/benchmarks-jump.md) explains the baseline, and the
[input specification](docs/src/benchmark-inputs.md) defines the synthetic presets.
Use the [benchmark method](docs/src/benchmarks.md) to collect validated numerical
outputs, timings and allocations for your checkout and machine. Julia allocation
counts exclude native solver memory.

The trimming workload has been compiled with Julia 1.13.2, JuliaC 0.3.9 and
HiGHS on macOS aarch64, then executed at several runtime sizes. This evidence
is specific to the tested application. See [compilation](docs/src/guide/trimming.md).
The [design guide](docs/src/guide/design.md) explains family specialization,
execution plans, numerical storage and backend interfaces. The
[compilation diagnostic](docs/src/compilation-results.md) separates first use
from warmed execution and examines reductions in business functions.

## Documentation and verification

The [online manual](https://laurentplagne.github.io/ReactiveModel.jl/) is built and
published from `main` after the CI tests and executable documentation pass.
Its [Markdown sources](docs/src/index.md) are also available in this repository.

Start with [installation](docs/src/installation.md) and
[your first model](docs/src/tutorials/first-model.md). The manual then covers
[business functions and safe updates](docs/src/tutorials/business-functions.md),
[indexed families](docs/src/tutorials/indexed-families.md),
[a reservoir stage problem](docs/src/tutorials/bellman-recursion.md),
[a small SDDP training loop](docs/src/tutorials/sddp.md),
[function-based construction](docs/src/tutorials/first-model-functional.md),
[translating from JuMP](docs/src/guide/from-jump.md),
[data and dependencies](docs/src/guide/concepts.md), and
[results and the solve cycle](docs/src/guide/solve-cycle.md).

From the repository root:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test(; allow_reresolve=false)'
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

The documentation build executes tutorial examples and writes `docs/build/`.
Open `docs/build/index.html` locally. See [contribution instructions](CONTRIBUTING.md).

## Author and license

Laurent Plagne — <laurent.plagne@gmail.com>. Released under the [MIT license](LICENSE).
