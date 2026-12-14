# Installation and reproduction

ReactiveModel requires **Julia 1.12 or later**. CI runs package tests on Julia 1.12 and the current stable Julia
release across Linux, macOS and Windows. It builds the manual on Linux.

## Install in a Julia project

Install directly from GitHub into your active Julia environment:

```julia
using Pkg
Pkg.add(url="https://github.com/LaurentPlagne/ReactiveModel.jl")
```

HiGHS and Clp are installed automatically through Julia binary (`_jll`)
packages; neither MathOptInterface nor a local solver build is required.
Optional solver extensions (`TinyHiGHS`, `ClpJL`, `CPLEX`, `Xpress`) are loaded
as package extensions when their respective Julia package is imported; see
[backends](backends.md).

To develop against a local clone instead:

```julia
using Pkg
Pkg.develop(path="/absolute/path/to/ReactiveModel.jl")
Pkg.instantiate()
```

## Upgrading an existing client

The default import now focuses on modeling and solving. Callback types, backend
operations and index helpers remain public under qualified names. To keep older
unqualified calls working, add one import in each affected module.

```@example migration
using ReactiveModel
using ReactiveModel.Legacy
@assert variable_column === ReactiveModel.variable_column
@assert AbstractBackend === ReactiveModel.AbstractBackend
nothing # hide
```

For new code, prefer explicit imports such as `using ReactiveModel: variable_column`
or `import ReactiveModel as RM` followed by `RM.variable_column`. See the
[API reference](api.md). Rename variables and constraints that share a name
or use the reserved name `objective`. Recreate problems when key order changes.

## Run the examples from a checkout

From the root of a repository clone:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. examples/getting_started.jl
```

The getting-started script verifies optimal costs `4600.0` and `5300.0` and
second-step production `[80.0, 30.0]`; see [your first model](tutorials/first-model.md)
for the step-by-step walkthrough. Additional standalone scripts include:

```sh
julia --startup-file=no --project=. examples/business_functions.jl
julia --startup-file=no --project=. examples/sddp.jl
```

## Run package checks

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test(; allow_reresolve=false)'
```

The test suite exercises both `"dev"` (default) and `"trim_safe"` execution
modes with HiGHS and Clp. Integration tests for optional third-party solvers are
skipped when those packages are not installed.

## Build and view the manual locally

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Documenter executes every `@example` block, checks numerical assertions, and
verifies exported docstrings. Open `docs/build/index.html` in a browser, or
serve it locally:

```sh
python3 -m http.server 8000 --directory docs/build
```

The tutorial and mechanism SVG figures are tracked in `docs/src/assets/` and can
be regenerated without external Python dependencies via
`python3 docs/draw_tutorials.py` and `python3 docs/draw_mechanisms.py`.

For benchmark reproduction in the separate `--project=benchmarks` environment,
see [benchmark method and reproduction](benchmarks.md). For native AOT
compilation with `juliac --trim=safe` and switching cleanly from `"dev"` (the
default) to `"trim_safe"` (`set_execution_mode!(:trim_safe)` or a dedicated
`build/` subproject with `LocalPreferences.toml`), see
[Switching modes in practice](guide/trimming.md#Switching-modes-in-practice).
