"""
    JClpBackend()

Persistent simplex backend for continuous LPs. Load `JClp` to activate the
extension. Compatible changes to bounds, right-hand sides and objective costs
reuse the previous simplex basis. To change the constraint matrix, rebuild the
problem with `rebuild!`. Model export raises `ArgumentError`.
"""
mutable struct JClpBackend{M,C} <: AbstractBackend
    model::M
    basis_cache::C
    status::Symbol
    warm_start::Bool
end

function JClpBackend(args...; kwargs...)
    throw(ArgumentError("JClpBackend requires `using JClp` or `import JClp`"))
end

function update_constraint_variable_coefficients!(::JClpBackend, ::Int, ::_BackendConstraint)
    throw(ArgumentError("JClpBackend requires rebuild! for matrix coefficient changes"))
end

function backend_write_to_file(::JClpBackend, filename)
    throw(ArgumentError("JClpBackend does not support model export"))
end
