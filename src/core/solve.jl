# Native backends share construction/update operations and the dispatched
# result protocol. Alternative backends may override result access without
# reproducing the included backends' storage fields.
function _build!(lp::LinearProblem, pp)
    lp.built && _invalidate_model!(lp)
    try
        lp.numerical_updates.state.current[] = _parameters(pp)
        _execute(lp.numerical_updates, _EXEC_BUILD)
        _clear_dirty_state!(lp.numerical_updates.state)
    catch
        _invalidate_model!(lp)
        rethrow()
    end
    return nothing
end

function _materialize_variable_group(backend, group::_SolutionGroup)
    blocks = map(group.blocks) do block
        values = [backend_primal_value(backend, block.offset+i) for i in eachindex(block.keys)]
        return SolutionVariableBlock(block.name, block.keys, block.positions, block.offset, values)
    end
    return _SolutionGroup(blocks)
end

function _materialize_constraint_group(backend, row_coefficients, group::_SolutionGroup)
    blocks = map(group.blocks) do block
        rows = (block.offset+1):(block.offset+length(block.keys))
        duals = [backend_dual_value(backend, index) for index in rows]
        activities = [
            sum(
                coefficient * backend_primal_value(backend, column) for
                (column, coefficient) in row_coefficients[index];
                init=0.0,
            ) for index in rows
        ]
        return SolutionConstraintBlock(block.name, block.keys, block.positions, block.offset, duals, activities)
    end
    return _SolutionGroup(blocks)
end

function _materialize_variables(solution::Solution)
    layout = getfield(solution, :layout).variables
    backend = getfield(solution, :backend)
    groups = map(group->_materialize_variable_group(backend, group), getfield(layout, :groups))
    return SolutionCollection(groups, getfield(layout, :names), getfield(layout, :positions))
end

function _materialize_constraints(solution::Solution)
    layout = getfield(solution, :layout).constraints
    backend = getfield(solution, :backend)
    rows = getfield(solution, :row_coefficients)
    groups = map(group->_materialize_constraint_group(backend, rows, group), getfield(layout, :groups))
    return SolutionCollection(groups, getfield(layout, :names), getfield(layout, :positions))
end

function _solution(
    lp::LinearProblem{CD,P,B,Workspace{P,B,V,C,I}}, status::Symbol
) where {CD,P,B,V,C,I}
    generation_token = lp.workspace.solution_generation
    objective = _current_objective(lp)
    return Solution{B,V,C,I}(
        _result_layout(lp),
        lp.backend,
        lp.variable_indices,
        lp.row_coefficients,
        lp.backend_variable_blocks,
        generation_token,
        generation_token[],
        objective,
        status,
        nothing,
        nothing,
    )
end

function _refresh_solution!(solution::Solution, objective::Float64, status::Symbol)
    setfield!(solution, :generation, getfield(solution, :generation_token)[])
    setfield!(solution, :objective_value, objective)
    setfield!(solution, :termination_status, status)
    setfield!(solution, :variables_cache, nothing)
    setfield!(solution, :constraints_cache, nothing)
    return nothing
end

function _optimize_backend!(lp::LinearProblem)
    return backend_solve!(
        lp.backend,
        lp.backend_variable_blocks,
        lp.variable_block_offsets,
        lp.backend_constraint_blocks,
        lp.constraint_block_offsets,
    )
end

_backend_status(lp::LinearProblem) = backend_status(lp.backend)

_checked_parameters(::LinearProblem{C,P}, parameters::Parameters{P}) where {C,P} = parameters
_checked_parameters(::LinearProblem{C,P}, parameters::P) where {C,P} = Parameters(parameters)
function _checked_parameters(::LinearProblem{C,P}, parameters) where {C,P}
    throw(ArgumentError("parameters must have type $P"))
end

function _current_objective(lp::LinearProblem)
    return backend_objective_value(lp.backend) + lp.objective_offset[]
end

# Failure policy:
#
# A solve that ends without an optimum (infeasible, unbounded, ...) raises
# `SolveError` but does NOT discard the numerical model: every update for the
# failed point was applied before the solve, so the backend holds exactly that
# point's LP, and the next point is diffed against it as usual. Rebuilding
# instead would require a full model load and cold solve for each infeasible
# probe, even though its complete numerical model is already available.
#
# Whether the *basis* left by the failed solve is reused is the backend's
# decision, because it is a numerical-fidelity question, not a bookkeeping one:
# on degenerate LPs a warm start from it may reach another optimal vertex, hence
# `HiGHSBackend` keeps it; a
# Clp backend restarts cold. Objectives are unaffected either way: the simplex
# certifies any optimum it returns.
#
# Only an exception raised while updating or solving — a backend error, not an
# infeasibility — leaves the model in an unknown state; that path rebuilds.
function _invalidate_solution!(lp::LinearProblem)
    lp.workspace.solution_generation[] += UInt(1)
    solution = lp.solution
    if solution !== nothing
        setfield!(solution, :variables_cache, nothing)
        setfield!(solution, :constraints_cache, nothing)
    end
    return nothing
end

# A partial assembly/update or native exception cannot leave a reusable model.
# Keep this policy shared by explicit rebuilds and the solve recovery path.
function _invalidate_model!(lp::LinearProblem)
    _invalidate_solution!(lp)
    _clear_dirty_state!(lp.numerical_updates.state)
    lp.parameter_snapshot = nothing
    lp.workspace.last_status = :not_solved
    lp.built = false
    return nothing
end

function _failed!(lp::LinearProblem, parameters)
    status = _backend_status(lp)
    status === :optimal && (status = :other_error)
    lp.parameter_snapshot = parameters
    lp.workspace.last_status = status
    throw(SolveError(status, "reactive model solve failed"))
end

function _prepare_backend!(lp::LinearProblem{C,P,B}, parameters::Parameters{P}) where {C,P,B}
    if !lp.update_safety.enabled &&
        lp.built &&
        lp.workspace.last_status !== :not_solved &&
        lp.parameter_snapshot !== nothing &&
        isequal(lp.parameter_snapshot, parameters)
        status = lp.workspace.last_status
        status === :optimal || throw(SolveError(status, "reactive model solve failed"))
        return :optimal
    end
    feasible = try
        needs_solve = true
        if lp.built
            snap = lp.parameter_snapshot
            if snap !== nothing
                snap_p = snap::Parameters{P}
                if lp.update_safety.enabled ||
                    lp.numerical_updates.state.force_full[] ||
                    lp.numerical_updates.state.has_dirty_blocks[] ||
                    !isequal(snap_p, parameters)
                    changed = _update_backend!(lp, snap_p, parameters, lp.backend)
                    if !changed && lp.workspace.last_status !== :not_solved
                        # The same LP as at the previous solved point: reuse its outcome.
                        # A prebuilt model still needs its first optimizer call.
                        lp.parameter_snapshot = parameters
                        lp.workspace.last_status === :optimal && return :optimal
                        needs_solve = false
                    end
                end
            end
        else
            _build!(lp, parameters)
        end
        needs_solve && first(_optimize_backend!(lp))
    catch
        # Any exception leaves unknown state, including a callback's SolveError.
        # Ordinary non-optimal solver outcomes are handled below this catch.
        _invalidate_model!(lp)
        rethrow()
    end
    _invalidate_solution!(lp)
    (feasible && _backend_status(lp) === :optimal) || _failed!(lp, parameters)
    lp.parameter_snapshot = parameters
    lp.workspace.last_status = :optimal
    solution = lp.solution
    solution === nothing || _refresh_solution!(solution, _current_objective(lp), :optimal)
    return :optimal
end

"""Return the optimal objective value of `lp` at its current parameter point."""
objective_value(lp::LinearProblem) = objective_value(lp, lp.numerical_updates.state.current[])

function objective_value(lp::LinearProblem{C,P,B}, parameters) where {C,P,B}
    parameters = _checked_parameters(lp, parameters)
    _prepare_backend!(lp, parameters)
    return _current_objective(lp)
end

"""
    solve(problem[, point])

Solve at the supplied point or the current point. Returns a reusable live
[`Solution`](@ref). Even a call to `objective_value(problem, point)` may change
its contents. Use `snapshot(solve(problem, point))` to retain one result.
Nonoptimal outcomes raise [`SolveError`](@ref).
"""
solve(lp::LinearProblem) = solve(lp, lp.numerical_updates.state.current[])

function solve(lp::LinearProblem{C,P,B}, parameters) where {C,P,B}
    parameters = _checked_parameters(lp, parameters)
    solution = lp.solution
    !lp.update_safety.enabled &&
        solution !== nothing &&
        isequal(lp.parameter_snapshot, parameters) &&
        lp.workspace.last_status === :optimal &&
        return solution
    status = _prepare_backend!(lp, parameters)
    solution = lp.solution
    solution === nothing || return solution
    solution = _solution(lp, status)
    lp.solution = solution
    return solution
end

"""
    variable_block_offset(lp::LinearProblem, name::Symbol) -> Int

Return the 0-based column offset of the variable block `name`.
"""
function variable_block_offset(lp::LinearProblem, name::Symbol)::Int
    return _result_layout(lp).variables[name].offset
end

"""
    constraint_block_offset(lp::LinearProblem, name::Symbol) -> Int

Return the 0-based row offset of the constraint block `name`.
"""
function constraint_block_offset(lp::LinearProblem, name::Symbol)::Int
    return _result_layout(lp).constraints[name].offset
end

"""
    variable_block_keys(lp::LinearProblem, name::Symbol)

Return the collection of keys for the variable block `name`.
"""
function variable_block_keys(lp::LinearProblem, name::Symbol)
    return _result_layout(lp).variables.by_name[name].keys
end

"""
    constraint_block_keys(lp::LinearProblem, name::Symbol)

Return the collection of keys for the constraint block `name`.
"""
function constraint_block_keys(lp::LinearProblem, name::Symbol)
    return _result_layout(lp).constraints.by_name[name].keys
end

function _invalidate_mark!(lp::LinearProblem)
    _invalidate_solution!(lp)
    lp.workspace.last_status = :not_solved
    return lp
end

"""
    invalidate!(lp::LinearProblem) -> lp
    invalidate!(lp::LinearProblem, name::Symbol) -> lp
    invalidate!(lp::LinearProblem, names::Union{Tuple,AbstractVector}) -> lp
    invalidate!(lp::LinearProblem, name::Symbol, key_or_keys) -> lp

Discard the cached solve outcome and force the next solve to reevaluate
formulas against the current backend model, even if `has_changed` returns
`false` or the same parameter point is solved again.

With no additional arguments, all variable, constraint and objective formulas
are reevaluated. Passing a family `name` (`:objective` or a declared
variable/constraint name), a collection of family `names`, or a specific `key`
(including tuple keys such as `(1, 2)`) or `AbstractRange`/`AbstractVector` of
keys forces reevaluation of those targets. Other changes in the point still
trigger their usual predicates. In safe mode all formulas are checked.
Include every affected target in each problem sharing the data. Use `rebuild!`
when uncertain and construct a new problem if the structure or key order changes.
"""
function invalidate!(lp::LinearProblem)
    _invalidate_mark!(lp)
    if lp.built
        lp.numerical_updates.state.force_full[] = true
    end
    return lp
end

function invalidate!(lp::LinearProblem, name::Symbol)
    state = lp.numerical_updates.state
    if name === :objective
        _invalidate_mark!(lp)
        lp.built || return lp
        state.dirty_objective[] = true
        state.has_dirty_blocks[] = true
        return lp
    end
    layout = _result_layout(lp)
    idx = get(layout.variable_block_indices, name, 0)
    if idx != 0
        _invalidate_mark!(lp)
        lp.built || return lp
        state.dirty_variables_all[idx] = true
        if state.dirty_variables_partial[idx]
            state.dirty_variables_partial[idx] = false
            empty!(state.dirty_variable_keys[idx])
        end
        state.has_dirty_blocks[] = true
        return lp
    end
    idx = get(layout.constraint_block_indices, name, 0)
    if idx != 0
        _invalidate_mark!(lp)
        lp.built || return lp
        state.dirty_constraints_all[idx] = true
        if state.dirty_constraints_partial[idx]
            state.dirty_constraints_partial[idx] = false
            empty!(state.dirty_constraint_keys[idx])
        end
        state.has_dirty_blocks[] = true
        return lp
    end
    throw(ArgumentError("unknown family name :" * String(name)))
end

function invalidate!(lp::LinearProblem, names::Union{Tuple,AbstractVector})
    for name in names
        invalidate!(lp, name)
    end
    return lp
end

function _invalidate_family_keys!(
    lp::LinearProblem, name::Symbol, key_or_keys, iter_mode::Val{F}
) where {F}
    layout = _result_layout(lp)
    state = lp.numerical_updates.state
    idx = get(layout.variable_block_indices, name, 0)
    if idx != 0
        dirty_keys = state.dirty_variable_keys[idx]
        dirty_all = lp.built && state.dirty_variables_all[idx]
        record = lp.built && !dirty_all
        prev_len = length(dirty_keys)
        try
            _collect_collection_dirty_keys!(
                dirty_keys, layout.variables, name, key_or_keys, iter_mode, record
            )
        catch
            record && resize!(dirty_keys, prev_len)
            rethrow()
        end
        _invalidate_mark!(lp)
        if record && !isempty(dirty_keys)
            state.dirty_variables_partial[idx] = true
            state.has_dirty_blocks[] = true
        end
        return lp
    end
    idx = get(layout.constraint_block_indices, name, 0)
    if idx != 0
        dirty_keys = state.dirty_constraint_keys[idx]
        dirty_all = lp.built && state.dirty_constraints_all[idx]
        record = lp.built && !dirty_all
        prev_len = length(dirty_keys)
        try
            _collect_collection_dirty_keys!(
                dirty_keys, layout.constraints, name, key_or_keys, iter_mode, record
            )
        catch
            record && resize!(dirty_keys, prev_len)
            rethrow()
        end
        _invalidate_mark!(lp)
        if record && !isempty(dirty_keys)
            state.dirty_constraints_partial[idx] = true
            state.has_dirty_blocks[] = true
        end
        return lp
    end
    throw(ArgumentError("unknown family name :" * String(name)))
end

function invalidate!(lp::LinearProblem, name::Symbol, key_or_keys)
    return _invalidate_family_keys!(lp, name, key_or_keys, Val(false))
end

"""
    invalidate_keys!(lp::LinearProblem, name::Symbol, keys) -> lp

Invalidate multiple keys `k in keys` in variable or constraint family `name`.
Useful when keys themselves are `Tuple`s (e.g., `invalidate_keys!(lp, :flow, ((1, 2), (2, 3)))`).
"""
function invalidate_keys!(lp::LinearProblem, name::Symbol, keys)
    return _invalidate_family_keys!(lp, name, keys, Val(true))
end

"""
    primal_values(lp::LinearProblem, name::Symbol)
    primal_values(sol::Solution, name::Symbol)
    primal_values(saved::SolutionSnapshot, name::Symbol)

Return a zero-allocation contiguous view of the solved primal values for the
variable family `name`. A live view can be overwritten by the next solve.
Use `copy(primal_values(sol, name))` to keep one family or [`snapshot`](@ref)
to keep the entire solution. Treat these views as read-only.
"""
function primal_values(lp::LinearProblem, name::Symbol)
    (lp.built && lp.workspace.last_status === :optimal) ||
        throw(ArgumentError("primal_values requires a solved optimal LinearProblem"))
    idx = _result_layout(lp).variable_block_indices[name]
    vals = lp.backend_variable_blocks[idx].values
    return @view vals[1:length(vals)]
end

function primal_values(sol::Solution, name::Symbol)
    _check_current(sol)
    getfield(sol, :termination_status) === :optimal ||
        throw(ArgumentError("primal_values requires an optimal Solution"))
    idx = getfield(sol, :layout).variable_block_indices[name]
    vals = getfield(sol, :backend_variable_blocks)[idx].values
    return @view vals[1:length(vals)]
end

"""
    variable_bounds_values(lp::LinearProblem, name::Symbol) -> (lower_view, upper_view)

Return zero-allocation views of the current `(lower, upper)` bound arrays for
the variable family `name`. Requires a built problem (`solve` first).
"""
function variable_bounds_values(lp::LinearProblem, name::Symbol)
    lp.built || throw(ArgumentError("LinearProblem is not built yet; call solve first"))
    idx = _result_layout(lp).variable_block_indices[name]
    blk = lp.backend_variable_blocks[idx]
    r = (blk.offset + 1):(blk.offset + length(blk.lower_bounds))
    return (@view(lp.lower_values[r]), @view(lp.upper_values[r]))
end

"""
    variable_column(lp::LinearProblem, name::Symbol, key=nothing) -> Int

Return the 1-based global column index of variable `(name, key)`.
"""
function variable_column(lp::LinearProblem, name::Symbol, key=nothing)::Int
    return _column_position(lp.variable_indices, name, key; normalize=(key === nothing))
end

"""
    constraint_row(lp::LinearProblem, name::Symbol, key=nothing) -> Int

Return the 1-based global row index of constraint `(name, key)`.
"""
function constraint_row(lp::LinearProblem, name::Symbol, key=nothing)::Int
    return _family_position(_result_layout(lp).constraints, name, key)
end

"""
    variable_block_names(lp::LinearProblem) -> Vector{Symbol}

Return the variable family names in declaration / column order.
"""
function variable_block_names(lp::LinearProblem)::Vector{Symbol}
    return copy(getfield(_result_layout(lp).variables, :names))
end

"""
    constraint_block_names(lp::LinearProblem) -> Vector{Symbol}

Return the constraint family names in declaration / row order.
"""
function constraint_block_names(lp::LinearProblem)::Vector{Symbol}
    return copy(getfield(_result_layout(lp).constraints, :names))
end

"""
    backend_write_to_file(lp::LinearProblem, filename)

Assemble `lp` at its current parameter point if needed, then export the model
via `backend_write_to_file(lp.backend, filename)`.
"""
function backend_write_to_file(lp::LinearProblem, filename)
    if !lp.built
        _build!(lp, lp.numerical_updates.state.current[])
    end
    return backend_write_to_file(lp.backend, filename)
end

"""
    close(lp::LinearProblem)

Invalidate `lp` and release native solver resources held by its backend.
Subsequent solves transparently rebuild and reinitialize the backend.
"""
function Base.close(lp::LinearProblem)
    _invalidate_model!(lp)
    close(lp.backend)
    return nothing
end
