const _EXECUTION_MODE_PREF = Preferences.@load_preference("execution_mode", "dev")

const _DEFAULT_EXECUTION_MODE = if _EXECUTION_MODE_PREF == "dev"
    :dev
elseif _EXECUTION_MODE_PREF == "trim_safe"
    :trim_safe
else
    throw(
        ArgumentError(
            "Invalid ReactiveModel `execution_mode` preference $(repr(_EXECUTION_MODE_PREF)); " *
            "expected \"dev\" or \"trim_safe\"."
        ),
    )
end

const _ALLOW_DEV_RUNTIME = (_DEFAULT_EXECUTION_MODE === :dev)

"""
    execution_mode() -> Symbol

Return the compile-time default execution mode configured for `ReactiveModel` via
`Preferences.jl`:

- `:dev` (default): type-erased homogeneous family containers and direct Julia
  dispatch for fast interactive compilation, `Revise` responsiveness, and clean
  debugging, while enforcing the exact same mathematical and `isbits`/key contracts.
- `:trim_safe`: concrete per-family specialization, bounded tuple plans, and
  static `@cfunction` execution boundaries required for `juliac --trim=safe` AOT
  binaries. Warm scalar updates can avoid Julia heap allocations.
"""
@inline execution_mode() = _DEFAULT_EXECUTION_MODE
@inline _default_mode_val() = Val{_DEFAULT_EXECUTION_MODE}()

@inline _normalize_mode(::Val{:dev}) = Val(:dev)
@inline _normalize_mode(::Val{:trim_safe}) = Val(:trim_safe)
@inline function _normalize_mode(mode::Symbol)
    mode === :dev && return Val(:dev)
    mode === :trim_safe && return Val(:trim_safe)
    throw(ArgumentError("execution mode must be :dev or :trim_safe, got $(repr(mode))"))
end
function _normalize_mode(mode)
    throw(ArgumentError("execution mode must be :dev or :trim_safe, got $(repr(mode))"))
end

"""
    set_execution_mode!(mode::Union{Symbol,AbstractString}; export_prefs::Bool=false) -> Symbol

Record `"dev"` or `"trim_safe"` in the active project's `LocalPreferences.toml`
for `ReactiveModel`. Restart the Julia session (or compile in a fresh process,
such as `juliac --trim=safe`) for the compile-time preference to take effect.
Individual `@model` constructors, [`ProblemDefinition`](@ref), and
[`LinearProblem`](@ref) also accept `mode=:dev` or `mode=:trim_safe` inside a
`"dev"` session.
"""
function set_execution_mode!(mode::Union{Symbol,AbstractString}; export_prefs::Bool=false)
    s = String(mode)
    s in ("dev", "trim_safe") ||
        throw(ArgumentError("execution_mode must be \"dev\" or \"trim_safe\", got $(repr(mode))"))
    Preferences.set_preferences!(ReactiveModel, "execution_mode" => s; export_prefs, force=true)
    return Symbol(s)
end

function _instantiate_dsl_model end
