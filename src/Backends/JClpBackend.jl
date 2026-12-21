"""
    JClpBackend()

Persistent simplex backend for continuous LPs. Load `JClp` to activate the
extension. Compatible changes to bounds, right-hand sides, objective costs and
constraint matrix coefficients reuse the previous simplex basis (updates within
the existing sparsity pattern are performed in-place). Model export raises
`ArgumentError`.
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

function backend_write_to_file(::JClpBackend, filename)
    throw(ArgumentError("JClpBackend does not support model export"))
end
