# Homogeneous execution engine for `:dev` mode.
#
# Reuses 100% of ReactiveModel's numerical kernels (`_stage_bounds!`,
# `_commit_bounds!`, `_apply_matrix_row!`, `_commit_rhs!`, `_coefficient_changes!`,
# `_UpdateSafety`, `Workspace`, `Solution`, `_ResultLayout`) while keeping family
# containers, workspace key indices, and updater lists free of per-family type
# parameters. This compiles once in `ReactiveModel` rather than specializing O(N)
# plan/tuple/cfunction machinery per client `@model`.

const _DevVarSolutionGroup = Tuple{_SolutionGroup{SolutionVariableBlock{Any}}}
const _DevCtrSolutionGroup = Tuple{_SolutionGroup{SolutionConstraintBlock{Any}}}
const _DevSolutionVarCollection = SolutionCollection{_DevVarSolutionGroup}
const _DevSolutionCtrCollection = SolutionCollection{_DevCtrSolutionGroup}
const _DevKeyGroups = Tuple{_KeyIndex{Any}}

struct _DevSchemaSignature
    objective_sense::Symbol
    objective_type::DataType
    var_names::Vector{Symbol}
    var_domains::Vector{Symbol}
    var_key_types::Vector{DataType}
    var_types::Vector{DataType}
    ctr_names::Vector{Symbol}
    ctr_senses::Vector{Symbol}
    ctr_key_types::Vector{DataType}
    ctr_types::Vector{DataType}
end

function _same_dev_schema(a::_DevSchemaSignature, b::_DevSchemaSignature)
    return a.objective_sense === b.objective_sense &&
           a.objective_type === b.objective_type &&
           a.var_names == b.var_names &&
           a.var_domains == b.var_domains &&
           a.var_key_types == b.var_key_types &&
           a.var_types == b.var_types &&
           a.ctr_names == b.ctr_names &&
           a.ctr_senses == b.ctr_senses &&
           a.ctr_key_types == b.ctr_key_types &&
           a.ctr_types == b.ctr_types
end

@noinline function _extract_dev_blocks(@nospecialize(definition::ProblemDefinition))
    var_col = _dev_collection(VariableCollection, definition.variables)
    ctr_col = _dev_collection(ConstraintCollection, definition.constraints)
    return var_col.blocks, ctr_col.blocks
end

@noinline function _dev_schema_signature(
    var_blocks::Vector{_DevVariableBlock},
    ctr_blocks::Vector{_DevConstraintBlock},
    @nospecialize(objective::Objective),
)
    return _DevSchemaSignature(
        objective.sense,
        typeof(objective.objective),
        Symbol[b.name for b in var_blocks],
        Symbol[b.domain for b in var_blocks],
        DataType[b.key_type for b in var_blocks],
        DataType[typeof(b.variable) for b in var_blocks],
        Symbol[b.name for b in ctr_blocks],
        Symbol[b.sense for b in ctr_blocks],
        DataType[b.key_type for b in ctr_blocks],
        DataType[typeof(b.constraint) for b in ctr_blocks],
    )
end

mutable struct _DevVariableUpdater
    backend::Any
    data::Any
    block::_DevVariableBlock
    backend_blocks::Vector{_BackendVariableBlock}
    block_index::Int
    columns::UnitRange{Int}
    lower_values::Vector{Float64}
    upper_values::Vector{Float64}
    scratch::_UpdateScratch{_DevKeyGroups}
end

mutable struct _DevConstraintUpdater
    backend::Any
    data::Any
    block::_DevConstraintBlock
    backend_blocks::Vector{_BackendConstraintBlock}
    block_index::Int
    first_row::Int
    row_coefficients::Vector{Dict{Int,Float64}}
    row_rhs::Vector{Float64}
    scratch::_UpdateScratch{_DevKeyGroups}
end

mutable struct _DevObjectiveUpdater
    backend::Any
    data::Any
    objective::Any
    objective_coefficients::Dict{Int,Float64}
    objective_offset::Base.RefValue{Float64}
    scratch::_UpdateScratch{_DevKeyGroups}
end

struct _DevNumericalUpdates
    variables::Vector{_DevVariableUpdater}
    constraints::Vector{_DevConstraintUpdater}
    objective::_DevObjectiveUpdater
end

mutable struct _DevPayload
    const_data::Any
    data_type::DataType
    var_blocks::Vector{_DevVariableBlock}
    ctr_blocks::Vector{_DevConstraintBlock}
    schema::_DevSchemaSignature
    updates::_DevNumericalUpdates
    workspace::Any
    state::Any
    clone_fn::Any
end

@noinline function _populate_dev_variable_indices(var_blocks::Vector{_DevVariableBlock})
    group = _KeyIndex(Any)
    offset = 0
    for b in var_blocks
        ks = b.keys
        for (i, key) in enumerate(ks)
            group.positions[VarKey{Any}(b.name, key)] = offset + i
        end
        length(ks) == 1 && (group.scalar_keys[b.name] = only(ks))
        offset += length(ks)
    end
    return _VariableIndices((group,), offset)
end

function _dev_workspace(
    backend::B, ::Type{P}, var_blocks::Vector{_DevVariableBlock}; safe_mode::Bool=false
) where {P,B}
    variable_indices = _populate_dev_variable_indices(var_blocks)
    return Workspace{P,B,_DevSolutionVarCollection,_DevSolutionCtrCollection,_DevKeyGroups}(
        backend,
        variable_indices,
        Float64[],
        Float64[],
        Dict{Int,Float64}[],
        Float64[],
        Dict{Int,Float64}(),
        Ref(0.0),
        _BackendVariableBlock[],
        Int[],
        _BackendConstraintBlock[],
        Int[],
        nothing,
        nothing,
        nothing,
        nothing,
        Ref(UInt(0)),
        _UpdateScratch(variable_indices),
        _UpdateSafety(safe_mode),
        false,
        :not_solved,
    )
end

@noinline function _make_dev_numerical_updates(
    var_blocks::Vector{_DevVariableBlock},
    ctr_blocks::Vector{_DevConstraintBlock},
    @nospecialize(objective::Objective),
    @nospecialize(data),
    @nospecialize(backend),
    scratch::_UpdateScratch{_DevKeyGroups},
    buffers::_AssemblyBuffers,
    objective_offset::Base.RefValue{Float64},
)
    var_updaters = Vector{_DevVariableUpdater}(undef, length(var_blocks))
    first_col = 1
    for (idx, block) in enumerate(var_blocks)
        cols = first_col:(first_col + length(block.keys) - 1)
        first_col += length(block.keys)
        var_updaters[idx] = _DevVariableUpdater(
            backend,
            data,
            block,
            buffers.backend_variable_blocks,
            idx,
            cols,
            buffers.lower_values,
            buffers.upper_values,
            scratch,
        )
    end

    ctr_updaters = Vector{_DevConstraintUpdater}(undef, length(ctr_blocks))
    first_row = 1
    for (idx, block) in enumerate(ctr_blocks)
        ctr_updaters[idx] = _DevConstraintUpdater(
            backend,
            data,
            block,
            buffers.backend_constraint_blocks,
            idx,
            first_row,
            buffers.row_coefficients,
            buffers.row_rhs,
            scratch,
        )
        first_row += length(block.keys)
    end

    obj_updater = _DevObjectiveUpdater(
        backend,
        data,
        objective,
        buffers.objective_coefficients,
        objective_offset,
        scratch,
    )
    return _DevNumericalUpdates(var_updaters, ctr_updaters, obj_updater)
end

@noinline function _build_dev_direct_data!(
    var_blocks::Vector{_DevVariableBlock},
    ctr_blocks::Vector{_DevConstraintBlock},
    @nospecialize(objective::Objective),
    @nospecialize(data),
    @nospecialize(workspace),
    @nospecialize(point_val),
    @nospecialize(pp),
)
    buffers = _assembly_buffers(workspace)
    empty!(buffers.lower_values)
    empty!(buffers.upper_values)
    empty!(buffers.row_coefficients)
    empty!(buffers.row_rhs)
    empty!(buffers.objective_coefficients)
    empty!(buffers.backend_variable_blocks)
    empty!(buffers.variable_block_offsets)
    empty!(buffers.backend_constraint_blocks)
    empty!(buffers.constraint_block_offsets)
    workspace.backend_objective = nothing

    for block in var_blocks
        lower_bounds = Float64[]
        upper_bounds = Float64[]
        sizehint!(lower_bounds, length(block.keys))
        sizehint!(upper_bounds, length(block.keys))
        for key in block.keys
            lower, upper = variable_bounds(block.variable, data, point_val, key)
            lower, upper = _domain_bounds(block.domain, lower, upper)
            push!(lower_bounds, lower)
            push!(upper_bounds, upper)
            push!(buffers.lower_values, lower)
            push!(buffers.upper_values, upper)
        end
        offset = length(buffers.lower_values) - length(lower_bounds)
        push!(
            buffers.backend_variable_blocks,
            _BackendVariableBlock(
                block.domain, offset, lower_bounds, upper_bounds, zeros(length(lower_bounds))
            ),
        )
        push!(buffers.variable_block_offsets, offset)
    end

    emit = _Emitter(workspace.variable_indices::_VariableIndices{_DevKeyGroups}, Dict{Int,Float64}())
    for block in ctr_blocks
        constraints = _BackendConstraint[]
        sizehint!(constraints, length(block.keys))
        for key in block.keys
            empty!(emit.coefficients)
            lhs_terms!(block.constraint, emit, data, point_val, key)
            coefficients = copy(emit.coefficients)
            rhs = Float64(rhs_value(block.constraint, data, point_val, key))
            push!(buffers.row_coefficients, coefficients)
            push!(buffers.row_rhs, rhs)
            push!(constraints, _backend_row(coefficients, rhs, block.sense))
        end
        offset = length(buffers.row_rhs) - length(constraints)
        push!(
            buffers.backend_constraint_blocks,
            _BackendConstraintBlock(offset, constraints, zeros(length(constraints))),
        )
        push!(buffers.constraint_block_offsets, offset)
    end

    empty!(emit.coefficients)
    emit.constant = 0.0
    objective_terms!(objective.objective, emit, data, point_val)
    workspace.objective_offset[] = emit.constant
    merge!(workspace.objective_coefficients, emit.coefficients)
    indices = sort!(collect(keys(workspace.objective_coefficients)))
    backend_obj = _BackendObjective(
        _BackendObjectiveCoefficients(
            indices, Float64[workspace.objective_coefficients[i] for i in indices]
        ),
        objective.sense,
    )
    workspace.backend_objective = backend_obj
    backend_set_verbose_flag!(workspace.backend; verbose=false)
    initialize!(
        workspace.backend,
        workspace.backend_variable_blocks,
        workspace.backend_constraint_blocks,
        backend_obj,
    )
    workspace.built = true
    workspace.parameter_snapshot = pp
    return nothing
end

@noinline function _run_dev_variable_update!(
    u::_DevVariableUpdater,
    @nospecialize(prev_val),
    @nospecialize(curr_val),
    safety::_UpdateSafety,
    force::Bool,
    dirty_all::Bool,
    dirty_part::Bool,
    dirty_keys::Vector{Int},
)
    block = u.block
    backend_block = u.backend_blocks[u.block_index]
    predicted = has_changed(block.variable, prev_val, curr_val)::Bool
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
            lower, upper = variable_bounds(block.variable, u.data, curr_val, key)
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
        lower, upper = variable_bounds(block.variable, u.data, curr_val, key)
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

@noinline function _run_dev_constraint_update!(
    u::_DevConstraintUpdater,
    @nospecialize(prev_val),
    @nospecialize(curr_val),
    safety::_UpdateSafety,
    force::Bool,
    dirty_all::Bool,
    dirty_part::Bool,
    dirty_keys::Vector{Int},
    changed_ref::Base.RefValue{Bool},
)
    block = u.block
    backend_block = u.backend_blocks[u.block_index]
    first_row = u.first_row
    lhs_changed = lhs_has_changed(block.constraint, prev_val, curr_val)::Bool
    rhs_changed = rhs_has_changed(block.constraint, prev_val, curr_val)::Bool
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
            lhs_terms!(block.constraint, emit, u.data, curr_val, key)
            numerical_lhs_change |= _apply_matrix_row!(
                u.backend,
                backend_block.constraints[pos],
                row,
                u.row_coefficients[row],
                emit.coefficients,
                u.scratch,
            )
            rhs = Float64(rhs_value(block.constraint, u.data, curr_val, key))
            if !isequal(rhs, u.row_rhs[row])
                backend_constraint = backend_block.constraints[pos]
                backend_constraint.rhs = rhs
                u.row_rhs[row] = rhs
                push!(changed_rows, pos)
                changed_ref[] = true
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
            lhs_terms!(block.constraint, emit, u.data, curr_val, key)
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
            rhs = Float64(rhs_value(block.constraint, u.data, curr_val, key))
            if !isequal(rhs, u.row_rhs[row])
                backend_constraint = backend_block.constraints[i]
                backend_constraint.rhs = rhs
                u.row_rhs[row] = rhs
                push!(changed_rows, i)
                changed_ref[] = true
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

@noinline function _run_dev_objective_update!(
    u::_DevObjectiveUpdater,
    @nospecialize(prev_val),
    @nospecialize(curr_val),
    safety::_UpdateSafety,
    force::Bool,
    dirty_obj::Bool,
)
    objective = u.objective
    predicted = has_changed(objective.objective, prev_val, curr_val)::Bool
    (safety.enabled || force || dirty_obj || predicted) || return false
    numerical_change = false
    emit = u.scratch.emitter
    empty!(emit.coefficients)
    emit.constant = 0.0
    objective_terms!(objective.objective, emit, u.data, curr_val)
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

@noinline function _dev_result_layout(
    var_blocks::Vector{_DevVariableBlock}, ctr_blocks::Vector{_DevConstraintBlock}
)
    var_group = _SolutionGroup(SolutionVariableBlock{Any})
    var_names = Symbol[]
    var_positions = Dict{Symbol,Tuple{Int,Int}}()
    var_offset = 0
    for (i, b) in enumerate(var_blocks)
        ks = Any[k for k in b.keys]
        push!(
            var_group.blocks,
            SolutionVariableBlock{Any}(b.name, ks, b.positions, var_offset, Float64[]),
        )
        push!(var_names, b.name)
        var_positions[b.name] = (1, i)
        var_offset += length(ks)
    end
    variables = SolutionCollection((var_group,), var_names, var_positions)

    ctr_group = _SolutionGroup(SolutionConstraintBlock{Any})
    ctr_names = Symbol[]
    ctr_positions = Dict{Symbol,Tuple{Int,Int}}()
    ctr_offset = 0
    for (i, b) in enumerate(ctr_blocks)
        ks = Any[k for k in b.keys]
        push!(
            ctr_group.blocks,
            SolutionConstraintBlock{Any}(
                b.name, ks, b.positions, ctr_offset, Float64[], Float64[]
            ),
        )
        push!(ctr_names, b.name)
        ctr_positions[b.name] = (1, i)
        ctr_offset += length(ks)
    end
    constraints = SolutionCollection((ctr_group,), ctr_names, ctr_positions)
    return _ResultLayout(variables, constraints)
end

@noinline function _dev_execute(
    payload::_DevPayload, command::UInt8, slot::_ExecutionArgument
)
    argument = slot.value
    if command == _EXEC_UPDATE
        state = payload.state
        prev_val = state.previous[].value
        curr_val = state.current[].value
        safety = state.safety::_UpdateSafety
        force = state.force_full[]::Bool
        has_dirty = state.has_dirty_blocks[]::Bool
        dirty_obj = has_dirty && (state.dirty_objective[]::Bool)
        dirty_v_all = state.dirty_variables_all::BitVector
        dirty_v_part = state.dirty_variables_partial::BitVector
        dirty_v_keys = state.dirty_variable_keys::Vector{Vector{Int}}
        dirty_c_all = state.dirty_constraints_all::BitVector
        dirty_c_part = state.dirty_constraints_partial::BitVector
        dirty_c_keys = state.dirty_constraint_keys::Vector{Vector{Int}}
        changed_ref = state.changed::Base.RefValue{Bool}
        any_changed = false
        for u in payload.updates.variables
            idx = u.block_index
            v_all = has_dirty && dirty_v_all[idx]
            v_part = !v_all && has_dirty && dirty_v_part[idx]
            any_changed |= _run_dev_variable_update!(
                u, prev_val, curr_val, safety, force, v_all, v_part, dirty_v_keys[idx]
            )
        end
        for u in payload.updates.constraints
            idx = u.block_index
            c_all = has_dirty && dirty_c_all[idx]
            c_part = !c_all && has_dirty && dirty_c_part[idx]
            any_changed |= _run_dev_constraint_update!(
                u, prev_val, curr_val, safety, force, c_all, c_part, dirty_c_keys[idx], changed_ref
            )
        end
        any_changed |= _run_dev_objective_update!(
            payload.updates.objective, prev_val, curr_val, safety, force, dirty_obj
        )
        changed_ref[] |= any_changed
    elseif command == _EXEC_BUILD
        pp = payload.state.current[]
        point_val = pp.value
        const_data = payload.const_data
        ws = payload.workspace
        _build_dev_direct_data!(
            payload.var_blocks,
            payload.ctr_blocks,
            const_data.definition.objective,
            const_data.data,
            ws,
            point_val,
            pp,
        )
        payload.updates = _make_dev_numerical_updates(
            payload.var_blocks,
            payload.ctr_blocks,
            const_data.definition.objective,
            const_data.data,
            ws.backend,
            ws.update_scratch::_UpdateScratch{_DevKeyGroups},
            _assembly_buffers(ws),
            ws.objective_offset::Base.RefValue{Float64},
        )
    elseif command == _EXEC_REBIND
        argument isa ConstData && typeof(argument.data) === payload.data_type ||
            throw(ArgumentError("replacement study must retain the mathematical schema and data type"))
        new_vars, new_ctrs = _extract_dev_blocks(argument.definition)
        new_schema = _dev_schema_signature(new_vars, new_ctrs, argument.definition.objective)
        _same_dev_schema(payload.schema, new_schema) ||
            throw(ArgumentError("replacement study must retain the mathematical schema and data type"))
        payload.const_data = argument
        payload.var_blocks = new_vars
        payload.ctr_blocks = new_ctrs
    elseif command == _EXEC_DATA
        typeof(argument) === payload.data_type ||
            throw(ArgumentError("replacement study data must retain type $(payload.data_type)"))
        return ConstData(payload.const_data.definition, argument)
    elseif command == _EXEC_LAYOUT
        return _dev_result_layout(payload.var_blocks, payload.ctr_blocks)
    elseif command == _EXEC_CLONE
        return payload.clone_fn(payload, argument)
    else
        throw(ArgumentError("invalid execution operation"))
    end
    return nothing
end

struct _DevCloneFactory{P,B,D} end

function (::_DevCloneFactory{P,B,D})(payload::_DevPayload, @nospecialize(argument)) where {P,B,D}
    backend, parameters, safe_mode, data = argument::Tuple{B,Parameters{P},Bool,D}
    source = payload.const_data
    const_data = data === source.data ? source : ConstData(source.definition, data)
    cloned = LinearProblem(const_data, parameters; backend, safe_mode, mode=Val(:dev))
    payload.workspace.built && _build!(cloned, parameters)
    return cloned
end

function _dev_execution_handle(
    @nospecialize(const_data::ConstData{D}),
    workspace::Workspace{P,B,_DevSolutionVarCollection,_DevSolutionCtrCollection,_DevKeyGroups},
    parameters::Parameters{P},
    var_blocks::Vector{_DevVariableBlock},
    ctr_blocks::Vector{_DevConstraintBlock},
) where {D,P,B}
    state = _UpdateState(parameters, workspace.update_safety, length(var_blocks), length(ctr_blocks))
    updates = _make_dev_numerical_updates(
        var_blocks,
        ctr_blocks,
        const_data.definition.objective,
        const_data.data,
        workspace.backend,
        workspace.update_scratch,
        _assembly_buffers(workspace),
        workspace.objective_offset,
    )
    schema = _dev_schema_signature(var_blocks, ctr_blocks, const_data.definition.objective)
    payload = _DevPayload(
        const_data,
        D,
        var_blocks,
        ctr_blocks,
        schema,
        updates,
        workspace,
        state,
        _DevCloneFactory{P,B,D}(),
    )
    return _ExecutionHandle(
        C_NULL,
        C_NULL,
        payload,
        _ExecutionArgument(nothing),
        state,
        length(var_blocks),
        length(ctr_blocks),
        _formula_display_name(typeof(const_data.definition.objective.objective)),
    )
end
