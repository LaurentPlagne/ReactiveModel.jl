"""Load complete variable blocks, constraint blocks and the objective into a persistent solver."""
function initialize! end
"""Set solver logging before initialization with the keyword `verbose`."""
function backend_set_verbose_flag! end
"""Set both bounds of one column at its one-based global index."""
function backend_change_col_bounds! end
"""Set lower and upper bounds at a vector of one-based column indices."""
function backend_change_cols_bounds! end
"""Return backend-specific scratch storage for batched column updates, or `nothing`."""
function backend_change_cols_bounds_scratch end
"""Apply all bounds of a variable block starting after the given zero-based offset."""
function update_variable_block_bounds! end
"""Apply the normalized RHS and sense of one row at its one-based global index."""
function update_constraint_rhs! end
"""Apply row bounds for a complete block. The fallback updates one row at a time."""
function update_constraint_block_rhs! end
"""Apply the changed coefficients in a row packet, including explicit zeros for removed terms. Copy any arrays retained beyond this call."""
function update_constraint_variable_coefficients! end
"""Apply changed costs at the supplied one-based column indices."""
function backend_update_objective_coefficients! end
"""Set the native objective direction to `:min` or `:max` on supporting backends."""
function backend_set_objective_sense! end
"""Optimize the loaded problem, populate result storage and return the solver outcome."""
function backend_solve! end
"""Return whether the current result provides row duals."""
function backend_has_duals end
function backend_write_to_file end
"""Flush deferred row bounds on supporting backends. The fallback does nothing."""
function backend_flush_row_bounds! end
function set_backend_option! end

"""
    set_backend_option!(backend, name, value)
    set_backend_option!(problem::LinearProblem, name, value)

Update a solver-specific option on `backend` or `problem.backend`. Backends that do
not support runtime option updates throw `ArgumentError`.
"""
function set_backend_option!(backend::AbstractBackend, name, value)
    throw(ArgumentError("$(typeof(backend)) does not support set_backend_option!"))
end

Base.close(::AbstractBackend) = nothing

backend_has_duals(::Any) = true
backend_change_cols_bounds_scratch(::Any) = nothing
function backend_change_cols_bounds!(backend, indices, lowers, uppers, ::Any)
    return backend_change_cols_bounds!(backend, indices, lowers, uppers)
end
backend_flush_row_bounds!(::Any) = nothing
function update_constraint_block_rhs!(
    backend::AbstractBackend, block::_BackendConstraintBlock, offset::Int
)
    for (i, constraint) in enumerate(block.constraints)
        update_constraint_rhs!(backend, constraint, offset + i)
    end
    return nothing
end
_backend_has_duals(backend::AbstractBackend) = backend_has_duals(backend)

function _backend_constraint_bounds(constraint::_BackendConstraint)
    constraint.op === :eq && return constraint.rhs, constraint.rhs
    constraint.op === :le && return -Inf, constraint.rhs
    return constraint.rhs, Inf
end

