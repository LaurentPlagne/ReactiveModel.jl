# Compilation diagnostic protocol

`benchmarks/compilation_scaling.jl` separates model definition, problem
construction, first solve/update and warmed execution as a function of the
number of distinct mathematical families `N` and runtime keys per family `K`.
The [design guide](guide/design.md) explains the internal representations
involved.

## Effect of `execution_mode` (`"dev"` vs `"trim_safe"`)

`ReactiveModel` defaults to `execution_mode = "dev"`, which uses homogeneous
block vectors and direct Julia dispatch so `ProblemDefinition` and workspace
types stay independent of `N`. To measure the static tuple-plan specialization
required for `juliac --trim=safe` (and its zero-allocation warm sweep), set
`execution_mode = "trim_safe"` in `LocalPreferences.toml` before running the
script (note that `benchmarks/compilation_scaling.jl` asserts `warm_bytes == 0`,
which specifically tests the `"trim_safe"` specialized path):

```sh
rm_compile=$(mktemp -d)
# With [ReactiveModel] execution_mode = "trim_safe" in LocalPreferences.toml:
julia --startup-file=no --project=. benchmarks/compilation_scaling.jl "$rm_compile/families-4.toml" 4 1
julia --startup-file=no --project=. benchmarks/compilation_scaling.jl "$rm_compile/families-32.toml" 32 1
julia --startup-file=no --project=. benchmarks/compilation_scaling.jl "$rm_compile/keys-128.toml" 4 128
```

Run each configuration in a fresh Julia process so JIT compilation is captured
cleanly inside each phase's timer. Increasing `K` changes runtime loop lengths
within a fixed family; in `"trim_safe"` mode, increasing `N` adds distinct
`VariableTag` and `ConstraintTag` rules.

## Type spelling and diagnostics

After all timings complete, the script records full problem, workspace and
solution type spellings with compact formatting disabled (`ReactiveModel.full_type_string(problem)`
or `IOContext(..., :reactivemodel_full_types => true)`). See
[readable client diagnostics](guide/design.md#Readable-client-diagnostics) for
details.

## Numerical reductions in business helpers

`benchmarks/reduction_compilation.jl` compares a generator `sum` against an
explicit loop for a scalar helper over `Vector{Float64}`:

```sh
rm_reduction=$(mktemp -d)
julia --startup-file=no --project=. benchmarks/reduction_compilation.jl "$rm_reduction/sum.toml" sum 4096
julia --startup-file=no --project=. benchmarks/reduction_compilation.jl "$rm_reduction/loop.toml" loop 4096
```

Each helper is first called via `invokelatest` to measure cold compilation
separately from warmed execution. Note that scalar Julia reductions in helper
functions follow standard Julia compilation, whereas sums of decision variables
inside `@model` are lowered to coefficient-emission loops. See
[benchmark method](benchmarks.md) for reporting conventions.
