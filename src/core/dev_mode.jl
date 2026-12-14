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

@noinline function _extract_dev_blocks(@nospecialize(definition::ProblemDefinition))
    var_col = _dev_collection(VariableCollection, definition.variables)
    ctr_col = _dev_collection(ConstraintCollection, definition.constraints)
    return var_col.blocks, ctr_col.blocks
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
    _reset_assembly!(buffers)
    workspace.backend_objective = nothing
    foreach(_BuildVariables{Any,Any}(buffers, data, point_val), var_blocks)
    emit = _Emitter(workspace.variable_indices::_VariableIndices{_DevKeyGroups}, Dict{Int,Float64}())
    foreach(_BuildConstraints{Any,Any,typeof(emit)}(buffers, data, point_val, emit), ctr_blocks)
    empty!(emit.coefficients)
    emit.constant = 0.0
    objective_terms!(objective.objective, emit, data, point_val)
    return _finish_assembly!(workspace, emit, objective.sense, pp)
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
        points = _UpdatePoints{Any}(state.previous[].value, state.current[].value)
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
            any_changed |= _update_variables!(
                u, points, safety, force, v_all, v_part, dirty_v_keys[idx]
            )
        end
        for u in payload.updates.constraints
            idx = u.block_index
            c_all = has_dirty && dirty_c_all[idx]
            c_part = !c_all && has_dirty && dirty_c_part[idx]
            any_changed |= _update_constraints!(
                u, points, safety, force, c_all, c_part, dirty_c_keys[idx]
            )
        end
        any_changed |= _update_objective!(
            payload.updates.objective, points, safety, force, dirty_obj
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
        _check_replacement(payload.var_blocks, payload.ctr_blocks, payload.const_data.definition.objective,
                           new_vars, new_ctrs, argument.definition.objective)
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
    payload = _DevPayload(
        const_data,
        D,
        var_blocks,
        ctr_blocks,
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
