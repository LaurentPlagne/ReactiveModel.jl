module ReactiveModelJClpExt

import JClp
import ReactiveModel: JClpBackend, _backend_data, _backend_constraint_bounds,
    _BackendVariableBlock, _BackendConstraintBlock, _BackendConstraint,
    _BackendObjective, _BackendObjectiveCoefficients, _similar_backend,
    initialize!, backend_set_verbose_flag!, backend_set_objective_sense!,
    backend_change_col_bounds!, backend_change_cols_bounds!, update_variable_block_bounds!,
    update_constraint_rhs!, update_constraint_variable_coefficients!,
    backend_update_objective_coefficients!, backend_solve!,
    backend_reset_basis!, backend_objective_value, backend_primal_value, backend_dual_value

JClpBackend() = JClpBackend(JClp.ClpSimplexModel(), JClp.BasisCache(), :not_solved, false)
_similar_backend(::JClpBackend) = JClpBackend()

backend_set_verbose_flag!(::JClpBackend; verbose::Bool) = nothing

function backend_reset_basis!(backend::JClpBackend)
    if backend.model.ncols > 0 || backend.model.nrows > 0
        JClp.reset_model!(backend.model)
    end
    JClp.reset_cache!(backend.basis_cache)
    backend.status = :not_solved
    backend.warm_start = false
    return nothing
end

_objective_sense(sense::Symbol) = sense === :max ? -1.0 : 1.0

function initialize!(backend::JClpBackend, variables::Vector{_BackendVariableBlock},
                     constraints::Vector{_BackendConstraintBlock}, objective::_BackendObjective)
    all(block -> block.domain === :continuous, variables) ||
        throw(ArgumentError("JClpBackend supports continuous variables only"))

    data = _backend_data(variables, constraints, objective)
    matrix = data.matrix
    JClp.load_problem!(backend.model, data.nrows, data.ncols,
        matrix.colptr, matrix.rowval, matrix.nzval, data.lower, data.upper, data.cost,
        data.row_lower, data.row_upper; obj_sense=_objective_sense(objective.op))
    backend.status = :not_solved
    backend.warm_start = false
    JClp.reset_cache!(backend.basis_cache)
    return nothing
end

# The warm-start driver retains the old bound side of nonbasic variables.
function _bound_type_changed(old_lower, old_upper, lower, upper)
    return isfinite(old_lower) != isfinite(lower) || isfinite(old_upper) != isfinite(upper)
end

function _reopened_bound(model, i, lower, upper)
    return lower != upper && JClp._sb_get_status(model.status[i]) == JClp.CLP_STATUS_IS_FIXED
end

function backend_change_col_bounds!(backend::JClpBackend, i::Int, lower::Float64, upper::Float64)
    model = backend.model
    if backend.warm_start && (_bound_type_changed(model.col_lower[i], model.col_upper[i], lower, upper) ||
                              _reopened_bound(model, i, lower, upper))
        backend.warm_start = false
    end
    return JClp.set_col_bounds!(model, i, lower, upper)
end

function backend_change_cols_bounds!(backend::JClpBackend, indices::Vector{Int},
                                     lowers::Vector{Float64}, uppers::Vector{Float64})
    for i in eachindex(indices, lowers, uppers)
        backend_change_col_bounds!(backend, indices[i], lowers[i], uppers[i])
    end
    return nothing
end

function update_variable_block_bounds!(backend::JClpBackend, block::_BackendVariableBlock, offset::Int)
    for i in eachindex(block.lower_bounds, block.upper_bounds)
        backend_change_col_bounds!(backend, offset + i, block.lower_bounds[i], block.upper_bounds[i])
    end
    return nothing
end

function update_constraint_rhs!(backend::JClpBackend, constraint::_BackendConstraint, row::Int)
    model = backend.model
    lower, upper = _backend_constraint_bounds(constraint)
    if backend.warm_start && _bound_type_changed(model.row_lower[row], model.row_upper[row], lower, upper)
        backend.warm_start = false
    end
    return JClp.set_row_bounds!(model, row, lower, upper)
end

function update_constraint_variable_coefficients!(backend::JClpBackend, row::Int, constraint::_BackendConstraint)
    model = backend.model
    for (column, coefficient) in zip(constraint.variable_indices, constraint.variable_coefficients)
        JClp.set_coefficient!(model, row, column, coefficient)
    end
    backend.status = :not_solved
    return nothing
end

function backend_update_objective_coefficients!(backend::JClpBackend, coefficients::_BackendObjectiveCoefficients)
    for (column, value) in zip(coefficients.variable_indices, coefficients.variable_coefficients)
        JClp.set_obj_coeff!(backend.model, column, value)
    end
    return nothing
end

function backend_set_objective_sense!(backend::JClpBackend, sense::Symbol)
    backend.model.obj_sense = _objective_sense(sense)
    return nothing
end

backend_objective_value(backend::JClpBackend) =
    backend.status === :optimal ? backend.model.objective_value : NaN
backend_primal_value(backend::JClpBackend, i::Int) = backend.model.col_activity[i]
backend_dual_value(backend::JClpBackend, i::Int) = backend.model.dual_row_sol[i]

function _status(status::Int)
    status == JClp.CLP_STATUS_OPTIMAL && return :optimal
    status == JClp.CLP_STATUS_PRIMAL_INFEAS && return :infeasible
    status == JClp.CLP_STATUS_DUAL_INFEAS && return :unbounded
    status == JClp.CLP_STATUS_MAX_ITERATIONS && return :iteration_limit
    return :other_error
end

function _inconsistent_bounds(lowers, uppers)
    for (lower, upper) in zip(lowers, uppers)
        (lower > upper || lower == Inf || upper == -Inf) && return true
    end
    return false
end

function _solve!(model, basis_cache, warm_start)
    if _inconsistent_bounds(model.col_lower, model.col_upper) ||
       _inconsistent_bounds(model.row_lower, model.row_upper)
        return JClp.CLP_STATUS_PRIMAL_INFEAS
    end
    max_iterations = model.max_iterations
    status = JClp.reoptimize!(model; warm_start, cold_presolve=false,
                               defer_warm_perturbation=true, basis_cache, max_iterations)
    if warm_start && status != JClp.CLP_STATUS_OPTIMAL
        return JClp.reoptimize!(model; warm_start=false, cold_presolve=false,
                                 defer_warm_perturbation=true, basis_cache, max_iterations)
    end
    return status
end

function backend_solve!(backend::JClpBackend, variables::Vector{_BackendVariableBlock},
                        ::Vector{Int}, constraints::Vector{_BackendConstraintBlock}, ::Vector{Int})
    model = backend.model
    backend.status = _status(_solve!(model, backend.basis_cache, backend.warm_start))
    backend.warm_start = backend.status === :optimal
    backend.warm_start || return false, NaN

    for block in variables
        copyto!(block.values, 1, model.col_activity, block.offset + 1, length(block.values))
    end
    for block in constraints
        copyto!(block.values, 1, model.dual_row_sol, block.offset + 1, length(block.values))
    end
    return true, model.objective_value
end

end # module ReactiveModelJClpExt
