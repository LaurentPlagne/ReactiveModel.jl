# The C-callable adapter is a statically generated Julia entry point, not an
# external solver callback. No foreign code runs between its Julia caller and
# callee, so Julia exceptions retain their original type and backtrace.
const _EXEC_UPDATE = UInt8(0)
const _EXEC_BUILD = UInt8(1)
const _EXEC_REBIND = UInt8(2)
const _EXEC_DATA = UInt8(3)
const _EXEC_LAYOUT = UInt8(4)
const _EXEC_CLONE = UInt8(5)

mutable struct _ExecutionPayload{C,U,W}
    const_data::C
    updates::U
    workspace::W
end

# Rebinding preserves the original workspace indices and result layout. Types
# alone cannot prove that the ordered row and column keys still match.
_block_rule(b::Union{VariableBlock,_DevVariableBlock}) = (b.domain, typeof(b.variable))
_block_rule(b::Union{ConstraintBlock,_DevConstraintBlock}) = (b.sense, typeof(b.constraint))

function _check_block(old, new)
    old.name === new.name && _block_rule(old) === _block_rule(new) &&
        eltype(old.keys) === eltype(new.keys) && isequal(old.keys, new.keys) ||
        throw(ArgumentError("replacement must preserve schema and ordered keys of " * String(old.name)))
    return nothing
end

function _check_blocks(old::Vector, new::Vector)
    length(old) == length(new) || throw(ArgumentError("replacement must preserve family count"))
    foreach(_check_block, old, new)
end

# The static adapter has already established that the tuples share a type.
@generated function _check_blocks(old::T, new::T) where {T<:Tuple}
    checks = [:(_check_block(getfield(old, $i), getfield(new, $i))) for i in 1:fieldcount(T)]
    return Expr(:block, checks..., nothing)
end

function _check_replacement(vars, rows, obj, new_vars, new_rows, new_obj)
    obj.sense === new_obj.sense && typeof(obj.objective) === typeof(new_obj.objective) ||
        throw(ArgumentError("replacement must preserve objective sense and callback type"))
    vars === new_vars || _check_blocks(vars, new_vars)
    rows === new_rows || _check_blocks(rows, new_rows)
    return nothing
end

struct _ExecutionThunk end

function (::_ExecutionThunk)(payload::_ExecutionPayload{C}, command::UInt8, slot::_ExecutionArgument) where {C}
    argument = slot.value
    if command == _EXEC_UPDATE
        updates = payload.updates
        _foreach_family(update -> update(), updates.variables)
        _foreach_family(update -> update(), updates.constraints)
        updates.objective()
    elseif command == _EXEC_BUILD
        parameters = payload.updates.state.current[]
        _build_direct_data!(payload.const_data, payload.workspace, parameters)
        payload.updates = _direct_numerical_updates(
            payload.const_data, payload.workspace, parameters; state=payload.updates.state
        )
    elseif command == _EXEC_REBIND
        argument isa C || throw(ArgumentError("replacement study must retain the mathematical schema and data type"))
        old = payload.const_data.definition
        new = (argument::C).definition
        _check_replacement(old.variables.blocks, old.constraints.blocks, old.objective,
                           new.variables.blocks, new.constraints.blocks, new.objective)
        payload.const_data = argument::C
    elseif command == _EXEC_DATA
        return _replace_execution_data(payload, argument, payload.const_data)
    elseif command == _EXEC_LAYOUT
        return _ResultLayout(payload.const_data.definition)
    elseif command == _EXEC_CLONE
        return _clone_execution(payload, argument, payload.workspace.backend, payload.updates.state, payload.const_data)
    else
        throw(ArgumentError("invalid execution operation"))
    end
    return nothing
end

function _replace_execution_data(payload, argument, const_data::ConstData{D}) where {D}
    return ConstData(const_data.definition, argument::D)
end

function _clone_execution(payload, argument, ::B, ::_UpdateState{P}, source::ConstData{D}) where {B,P,D}
    backend, parameters, safe_mode, data = argument::Tuple{B,Parameters{P},Bool,D}
    const_data = data === source.data ? source : ConstData(source.definition, data)
    cloned = LinearProblem(const_data, parameters; backend, safe_mode)
    payload.workspace.built && _build!(cloned, parameters)
    return cloned
end

@generated function _execution_pointer(::Type{T}) where {T}
    return :(@cfunction($(_ExecutionThunk()), Any, (Ref{$T}, UInt8, Ref{_ExecutionArgument})))
end

function _execution_handle(const_data, workspace, updates)
    payload = _ExecutionPayload(const_data, updates, workspace)
    T = typeof(payload)
    root = Base.cconvert(Ref{T}, payload)
    return _ExecutionHandle(
        _execution_pointer(T), Ptr{Cvoid}(Base.unsafe_convert(Ref{T}, root)), root,
        _ExecutionArgument(nothing), updates.state,
        length(updates.variables), length(updates.constraints), _definition_display_name(typeof(const_data)),
    )
end

function _execute(handle::_ExecutionHandle, command::UInt8, argument=nothing)
    @nospecialize argument
    # A reusable, concrete Ref argument keeps the adapter ABI statically known.
    # Clear it even on exceptions so a clone's backend or a rejected replacement
    # study cannot be retained by the source problem after the call.
    slot = handle.argument
    slot.value = argument
    GC.@preserve handle begin
        try
            if _ALLOW_DEV_RUNTIME && handle.function_pointer == C_NULL
                return _dev_execute(handle.payload::_DevPayload, command, slot)
            else
                return ccall(
                    handle.function_pointer, Any, (Ptr{Cvoid}, UInt8, Ref{_ExecutionArgument}),
                    handle.object_pointer, command, slot,
                )
            end
        finally
            slot.value = nothing
        end
    end
end

function _result_layout(lp::LinearProblem{CD,P,B,Workspace{P,B,V,C,I}}) where {CD,P,B,V,C,I}
    layout = lp.workspace.result_layout
    layout === nothing || return layout
    layout = _execute(lp.numerical_updates, _EXEC_LAYOUT)::_ResultLayout{V,C}
    lp.workspace.result_layout = layout
    return layout
end
