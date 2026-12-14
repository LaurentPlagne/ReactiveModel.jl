"""Updater inputs independent of the complete mathematical definition type."""
struct _UpdateContext{B,S}
    backend::B
    scratch::S
    buffers::_AssemblyBuffers
    objective_offset::Base.RefValue{Float64}
end

"""
Compute sparse coefficient changes into reusable buffers. Missing entries mean
numerical zero; removed nonzero entries therefore produce explicit zero setters.
The dictionaries remain complete rows/objectives and are not replaced by deltas.
"""
function _coefficient_changes!(
    indices, values, previous::Dict{Int,Float64}, current::Dict{Int,Float64}
)
    empty!(indices)
    empty!(values)
    for (column, value) in current
        isequal(get(previous, column, 0.0), value) && continue
        push!(indices, column)
        push!(values, value)
    end
    for (column, value) in previous
        (haskey(current, column) || isequal(value, 0.0)) && continue
        push!(indices, column)
        push!(values, 0.0)
    end
    return nothing
end

"""Stage one changed bound pair in owned model buffers and reusable setter scratch."""
@noinline function _stage_bounds!(
    native, column, local_index, lower_values, upper_values, domain, lower, upper, scratch
)
    lower, upper=_domain_bounds(domain, lower, upper)
    isequal(lower, lower_values[column]) && isequal(upper, upper_values[column]) && return false
    native.lower_bounds[local_index]=lower
    native.upper_bounds[local_index]=upper
    lower_values[column]=lower
    upper_values[column]=upper
    push!(scratch.columns, column)
    push!(scratch.lowers, lower)
    push!(scratch.uppers, upper)
    return true
end

"""Forward staged bounds through scalar or block setters, independently of callback types."""
@noinline function _commit_bounds!(backend, native, scratch)
    isempty(scratch.columns) && return nothing
    if length(scratch.columns)<=3
        for i in eachindex(scratch.columns)
            backend_change_col_bounds!(
                backend, scratch.columns[i], scratch.lowers[i], scratch.uppers[i]
            )
        end
    else
        update_variable_block_bounds!(backend, native, native.offset)
    end
    return nothing
end

"""
Apply one sparse row difference. Native row packets own their delta arrays:
shared scratch cannot be retained because evaluating the next row overwrites it.
The complete current row remains in `previous` for queries and future diffs.
"""
@noinline function _apply_matrix_row!(backend, native, row, previous, current, scratch)
    indices, values=scratch.changed_coefficients, scratch.changed_coefficient_values
    _coefficient_changes!(indices, values, previous, current)
    changed=!isempty(indices)
    if changed
        copyto!(resize!(native.variable_indices, length(indices)), indices)
        copyto!(resize!(native.variable_coefficients, length(values)), values)
        update_constraint_variable_coefficients!(backend, row, native)
    end
    empty!(previous)
    merge!(previous, current)
    return changed
end

"""Forward only staged RHS rows, preserving the backend's batching policy."""
@noinline function _commit_rhs!(backend, native, first_row, rows)
    if length(rows)<=3
        for i in rows
            update_constraint_rhs!(backend, native.constraints[i], first_row+i-1)
        end
    else
        update_constraint_block_rhs!(backend, native, native.offset)
    end
    return nothing
end

struct VariableUpdater{P,K,V,CD,B,S} <: AbstractBlockUpdater
    backend::B
    data::CD
    block::VariableBlock{K,V}
    backend_blocks::Vector{_BackendVariableBlock}
    block_index::Int
    columns::UnitRange{Int}
    lower_values::Vector{Float64}
    upper_values::Vector{Float64}
    scratch::S
    updates::_UpdateState{P}
end

@inline function _prepare_dirty_keys!(dirty_keys::Vector{Int}, dirty_part::Bool)::Int
    dirty_part || return 0
    length(dirty_keys) > 1 && sort!(dirty_keys)
    return length(dirty_keys)
end

@inline function _advance_dirty_cursor(
    dirty_keys::Vector{Int}, d_idx::Int, n_dirty::Int, i::Int
)::Tuple{Int,Bool}
    n_dirty == 0 && return d_idx, false
    while d_idx <= n_dirty && dirty_keys[d_idx] < i
        d_idx += 1
    end
    return d_idx, (d_idx <= n_dirty && dirty_keys[d_idx] == i)
end

# Both engines use the same per-family numerical rules. Erase point types
# once per dev sweep, while keeping the static path concrete and allocation-free.
struct _UpdatePoints{P}
    previous::P
    current::P
end
_UpdatePoints(s::_UpdateState{P}) where {P} = _UpdatePoints{P}(s.previous[].value, s.current[].value)

@noinline function _update_variables!(
    u, points::_UpdatePoints,
    safety::_UpdateSafety,
    force::Bool,
    dirty_all::Bool,
    dirty_part::Bool,
    dirty_keys::Vector{Int},
)
    block = u.block
    backend_block = u.backend_blocks[u.block_index]
    predicted = has_changed(block.variable, points.previous, points.current)::Bool
    safe = safety.enabled
    (safe || force || dirty_all || dirty_part || predicted) || return false
    scratch = u.scratch
    empty!(scratch.columns)
    empty!(scratch.lowers)
    empty!(scratch.uppers)

    if !safe && !force && !dirty_all && !predicted
        length(dirty_keys) > 1 && sort!(dirty_keys)
        first_col = first(u.columns)
        prev_pos = 0
        numerical_change = false
        for pos in dirty_keys
            pos == prev_pos && continue
            prev_pos = pos
            key = block.keys[pos]
            column = first_col + pos - 1
            lower, upper = variable_bounds(block.variable, u.data, points.current, key)
            numerical_change |= _stage_bounds!(
                backend_block,
                column,
                pos,
                u.lower_values,
                u.upper_values,
                block.domain,
                lower,
                upper,
                scratch,
            )
        end
        _commit_bounds!(u.backend, backend_block, scratch)
        return numerical_change
    end

    n_dirty = _prepare_dirty_keys!(dirty_keys, dirty_part)
    d_idx = 1
    numerical_change = false
    uninvalidated_change = false
    for (i, (key, column)) in enumerate(zip(block.keys, u.columns))
        d_idx, key_dirty = _advance_dirty_cursor(dirty_keys, d_idx, n_dirty, i)
        lower, upper = variable_bounds(block.variable, u.data, points.current, key)
        changed_i = _stage_bounds!(
            backend_block,
            column,
            i,
            u.lower_values,
            u.upper_values,
            block.domain,
            lower,
            upper,
            scratch,
        )
        numerical_change |= changed_i
        if !dirty_all && !key_dirty
            uninvalidated_change |= changed_i
        end
    end
    _record_dirty_update_check!(
        safety,
        block.name,
        :bounds,
        predicted,
        force,
        dirty_all,
        dirty_part,
        numerical_change,
        uninvalidated_change,
    )
    _commit_bounds!(u.backend, backend_block, scratch)
    return numerical_change
end

@inline function _run_variable_update!(u::VariableUpdater)
    s = u.updates
    idx = u.block_index
    dirty = s.has_dirty_blocks[]
    all = dirty && s.dirty_variables_all[idx]
    partial = !all && dirty && s.dirty_variables_partial[idx]
    s.changed[] |= _update_variables!(
        u, _UpdatePoints(s), s.safety, s.force_full[], all, partial, s.dirty_variable_keys[idx],
    )
    return nothing
end

@inline (u::VariableUpdater)() = _run_variable_update!(u)

function _direct_variable_update(
    data, context, block::VariableBlock{K,V}, index::Int, first_column::Int, state::_UpdateState{P}
) where {K,V,P}
    columns = first_column:(first_column + length(block.keys) - 1)
    return VariableUpdater{P,K,V,typeof(data),typeof(context.backend),typeof(context.scratch)}(
        context.backend,
        data,
        block,
        context.buffers.backend_variable_blocks,
        index,
        columns,
        context.buffers.lower_values,
        context.buffers.upper_values,
        context.scratch,
        state,
    )
end

struct ConstraintUpdater{P,K,C,D,B,S} <: AbstractBlockUpdater
    backend::B
    data::D
    block::ConstraintBlock{K,C}
    backend_blocks::Vector{_BackendConstraintBlock}
    block_index::Int
    first_row::Int
    row_coefficients::Vector{Dict{Int,Float64}}
    row_rhs::Vector{Float64}
    scratch::S
    updates::_UpdateState{P}
end

@noinline function _update_constraints!(
    u, points::_UpdatePoints,
    safety::_UpdateSafety,
    force::Bool,
    dirty_all::Bool,
    dirty_part::Bool,
    dirty_keys::Vector{Int},
)
    block = u.block
    backend_block = u.backend_blocks[u.block_index]
    first_row = u.first_row
    lhs_changed = lhs_has_changed(block.constraint, points.previous, points.current)::Bool
    rhs_changed = rhs_has_changed(block.constraint, points.previous, points.current)::Bool
    safe = safety.enabled
    (safe || force || dirty_all || dirty_part || lhs_changed || rhs_changed) || return false
    numerical_lhs_change = false
    numerical_rhs_change = false
    emit = u.scratch.emitter
    changed_rows = u.scratch.rows
    empty!(changed_rows)

    if !safe && !force && !dirty_all && !lhs_changed && !rhs_changed
        length(dirty_keys) > 1 && sort!(dirty_keys)
        prev_pos = 0
        for pos in dirty_keys
            pos == prev_pos && continue
            prev_pos = pos
            key = block.keys[pos]
            row = first_row + pos - 1
            empty!(emit.coefficients)
            lhs_terms!(block.constraint, emit, u.data, points.current, key)
            numerical_lhs_change |= _apply_matrix_row!(
                u.backend,
                backend_block.constraints[pos],
                row,
                u.row_coefficients[row],
                emit.coefficients,
                u.scratch,
            )
            rhs = Float64(rhs_value(block.constraint, u.data, points.current, key))
            if !isequal(rhs, u.row_rhs[row])
                backend_constraint = backend_block.constraints[pos]
                backend_constraint.rhs = rhs
                u.row_rhs[row] = rhs
                push!(changed_rows, pos)
                numerical_rhs_change = true
            end
        end
        _commit_rhs!(u.backend, backend_block, first_row, changed_rows)
        return numerical_lhs_change || numerical_rhs_change
    end

    n_dirty = _prepare_dirty_keys!(dirty_keys, dirty_part)
    d_idx = 1
    uninvalidated_lhs_change = false
    uninvalidated_rhs_change = false
    for (i, key) in enumerate(block.keys)
        row = first_row + i - 1
        d_idx, key_dirty = _advance_dirty_cursor(dirty_keys, d_idx, n_dirty, i)
        if safe || force || dirty_all || lhs_changed || (dirty_part && key_dirty)
            empty!(emit.coefficients)
            lhs_terms!(block.constraint, emit, u.data, points.current, key)
            changed_lhs_i = _apply_matrix_row!(
                u.backend,
                backend_block.constraints[i],
                row,
                u.row_coefficients[row],
                emit.coefficients,
                u.scratch,
            )
            numerical_lhs_change |= changed_lhs_i
            if !dirty_all && !key_dirty
                uninvalidated_lhs_change |= changed_lhs_i
            end
        end
        if safe || force || dirty_all || rhs_changed || (dirty_part && key_dirty)
            rhs = Float64(rhs_value(block.constraint, u.data, points.current, key))
            if !isequal(rhs, u.row_rhs[row])
                backend_constraint = backend_block.constraints[i]
                backend_constraint.rhs = rhs
                u.row_rhs[row] = rhs
                push!(changed_rows, i)
                numerical_rhs_change = true
                if !dirty_all && !key_dirty
                    uninvalidated_rhs_change = true
                end
            end
        end
    end
    _record_dirty_update_check!(
        safety,
        block.name,
        :coefficients,
        lhs_changed,
        force,
        dirty_all,
        dirty_part,
        numerical_lhs_change,
        uninvalidated_lhs_change,
    )
    _record_dirty_update_check!(
        safety,
        block.name,
        :rhs,
        rhs_changed,
        force,
        dirty_all,
        dirty_part,
        numerical_rhs_change,
        uninvalidated_rhs_change,
    )
    _commit_rhs!(u.backend, backend_block, first_row, changed_rows)
    return numerical_lhs_change || numerical_rhs_change
end

@inline function _run_constraint_update!(u::ConstraintUpdater)
    s = u.updates
    idx = u.block_index
    dirty = s.has_dirty_blocks[]
    all = dirty && s.dirty_constraints_all[idx]
    partial = !all && dirty && s.dirty_constraints_partial[idx]
    s.changed[] |= _update_constraints!(
        u, _UpdatePoints(s), s.safety, s.force_full[], all, partial, s.dirty_constraint_keys[idx],
    )
    return nothing
end

@inline (u::ConstraintUpdater)() = _run_constraint_update!(u)

function _direct_constraint_update(
    data, context, block::ConstraintBlock{K,C}, index::Int, first_row::Int, state::_UpdateState{P}
) where {K,C,P}
    return ConstraintUpdater{P,K,C,typeof(data),typeof(context.backend),typeof(context.scratch)}(
        context.backend,
        data,
        block,
        context.buffers.backend_constraint_blocks,
        index,
        first_row,
        context.buffers.row_coefficients,
        context.buffers.row_rhs,
        context.scratch,
        state,
    )
end

struct ObjectiveUpdater{P,O,D,B,S} <: AbstractBlockUpdater
    backend::B
    data::D
    objective::Objective{O}
    objective_coefficients::Dict{Int,Float64}
    objective_offset::Base.RefValue{Float64}
    scratch::S
    updates::_UpdateState{P}
end

@noinline function _update_objective!(
    u, points::_UpdatePoints,
    safety::_UpdateSafety,
    force::Bool,
    dirty_obj::Bool,
)
    objective = u.objective
    predicted = has_changed(objective.objective, points.previous, points.current)::Bool
    (safety.enabled || force || dirty_obj || predicted) || return false
    numerical_change = false
    emit = u.scratch.emitter
    empty!(emit.coefficients)
    emit.constant = 0.0
    _emit_objective_fragment!(objective.objective, emit, u.data, points.current)
    if !isequal(u.objective_offset[], emit.constant)
        u.objective_offset[] = emit.constant
        numerical_change = true
    end
    coefficients = emit.coefficients
    old_coefficients = u.objective_coefficients
    changed_indices = u.scratch.changed_columns
    changed_values = u.scratch.changed_costs
    _coefficient_changes!(changed_indices, changed_values, old_coefficients, coefficients)
    if !isempty(changed_indices)
        numerical_change = true
        backend_update_objective_coefficients!(u.backend, u.scratch.objective_coefficients)
    end
    empty!(old_coefficients)
    merge!(old_coefficients, coefficients)
    _record_dirty_update_check!(
        safety,
        :objective,
        :objective,
        predicted,
        force,
        dirty_obj,
        false,
        numerical_change,
        !dirty_obj && numerical_change,
    )
    return numerical_change
end

@inline function _run_objective_update!(u::ObjectiveUpdater)
    s = u.updates
    dirty = s.has_dirty_blocks[] && s.dirty_objective[]
    s.changed[] |= _update_objective!(u, _UpdatePoints(s), s.safety, s.force_full[], dirty)
    return nothing
end

@inline (u::ObjectiveUpdater)() = _run_objective_update!(u)

function _direct_objective_update(
    data, context, objective::Objective{O}, state::_UpdateState{P}
) where {O,P}
    return ObjectiveUpdater{P,O,typeof(data),typeof(context.backend),typeof(context.scratch)}(
        context.backend,
        data,
        objective,
        context.buffers.objective_coefficients,
        context.objective_offset,
        context.scratch,
        state,
    )
end

function _direct_numerical_updates(
    const_data::ConstData, workspace::Workspace, parameters::Parameters{P};
    state::_UpdateState{P}=_UpdateState(
        parameters,
        workspace.update_safety,
        length(const_data.definition.variables.blocks),
        length(const_data.definition.constraints.blocks),
    ),
) where {P}
    return _make_numerical_updates(const_data, workspace, state)
end

# Keep plan construction out of the static execution adapter and its callers.
# Resolve keyword defaults above, so initial construction and rebuilds share
# this positional factory. Numerical update kernels keep their call boundaries.
@noinline function _make_numerical_updates(
    const_data::ConstData, workspace::Workspace, state::_UpdateState,
)
    context=_UpdateContext(
        workspace.backend,
        workspace.update_scratch,
        _assembly_buffers(workspace),
        workspace.objective_offset,
    )
    data=const_data.data
    variable_index = Ref(0)
    variable_offset = Ref(1)
    variables = _family_plan(const_data.definition.variables.blocks) do block
        variable_index[] += 1
        first_column = variable_offset[]
        variable_offset[] += length(block.keys)
        return _direct_variable_update(data, context, block, variable_index[], first_column, state)
    end
    constraint_index = Ref(0)
    constraint_offset = Ref(1)
    constraints = _family_plan(const_data.definition.constraints.blocks) do block
        constraint_index[] += 1
        first_row = constraint_offset[]
        constraint_offset[] += length(block.keys)
        return _direct_constraint_update(data, context, block, constraint_index[], first_row, state)
    end
    objective = _direct_objective_update(data, context, const_data.definition.objective, state)
    return _NumericalUpdates(state, variables, constraints, objective)
end

function _update_backend!(
    lp::LinearProblem{C,P,B}, old::Parameters{P}, new::Parameters{P}, ::B
) where {C,P,B<:AbstractBackend}
    updates = lp.numerical_updates
    state = updates.state
    state.previous[] = old
    state.current[] = new
    state.changed[] = false
    try
        _execute(updates, _EXEC_UPDATE)
    finally
        _clear_dirty_state!(state)
    end
    return state.changed[]
end
