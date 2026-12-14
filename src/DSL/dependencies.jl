function _extract_param_deps(expr, param_sym::Symbol)
    deps = Set{Symbol}()
    is_opaque = false
    recognized_syms = Set([param_sym])

    function walk(e)
        is_opaque && return
        if e in recognized_syms
            is_opaque = true
            return
        elseif e isa Expr
            if e.head === :. && e.args[1] in recognized_syms
                field = e.args[2] isa QuoteNode ? e.args[2].value : e.args[2]
                if field isa Symbol
                    push!(deps, field)
                    return
                else
                    is_opaque = true
                    return
                end
            else
                for a in e.args
                    walk(a)
                end
            end
        end
    end

    walk(expr)
    return is_opaque ? :opaque : deps
end

function _formula_param_deps(expr, setup_stmts, param_sym)
    setup = [_stmt_expr(s) for s in _filter_setup_stmts(setup_stmts, expr)]
    _extract_param_deps(Expr(:block, setup..., expr), param_sym)
end

"""
    _deps_to_condition(deps)

Compare dependencies with `isequal`, consistently with parameter snapshots.
Compare the whole point if opaque, or return `false` if invariant.
"""
function _deps_to_condition(deps)
    if deps === :opaque
        return :(!$(GlobalRef(Base, :isequal))(o, n))
    elseif isempty(deps)
        return false
    else
        fields = sort(collect(deps))
        expr = :(!$(GlobalRef(Base, :isequal))(o.$(fields[1]), n.$(fields[1])))
        for f in fields[2:end]
            expr = Expr(:||, expr, :(!$(GlobalRef(Base, :isequal))(o.$f, n.$f)))
        end
        return expr
    end
end

"""
    _normalize_when_cond(cond, param_sym::Symbol, setup_stmts=[])

Normalize user-supplied `when` conditions supporting:
- Symbol `:t` or nonempty tuple `(:t, :scenario)` -> compare fields with `isequal`
- Lambda `(old, new) -> expr`
- `changed(param.t)` or `δ(param.t)`
- Standard boolean literals or legacy `(o, n)` expressions
"""
function _normalize_when_cond(cond, param_sym::Symbol, setup_stmts=[])
    cond === false && return false
    cond === true && return true

    if cond isa QuoteNode && cond.value isa Symbol
        return _deps_to_condition(Set([cond.value]))
    end
    if cond isa Symbol && cond !== :false && cond !== :true
        return _deps_to_condition(Set([cond]))
    end
    if cond isa Expr && cond.head === :tuple
        syms = Symbol[]
        for a in cond.args
            if a isa QuoteNode && a.value isa Symbol
                push!(syms, a.value)
            elseif a isa Symbol
                push!(syms, a)
            else
                throw(ArgumentError("update field tuples must contain only field names, for example (:t, :scenario)"))
            end
        end
        isempty(syms) && throw(ArgumentError("update field tuples must not be empty; use false for an invariant component"))
        return _deps_to_condition(Set(syms))
    end
    if cond isa Expr && cond.head === :->
        args_node = cond.args[1]
        args_node isa Expr && args_node.head === :tuple && length(args_node.args) == 2 &&
            all(a -> a isa Symbol, args_node.args) && args_node.args[1] !== args_node.args[2] ||
            throw(ArgumentError("update predicates must declare two distinct arguments: (previous, current) -> condition"))
        return :(($cond)(o, n))
    end
    if cond isa Expr && cond.head === :call && cond.args[1] in (:changed, :δ, :diff)
        length(cond.args) == 2 || throw(ArgumentError("$(cond.args[1]) expects one dependency expression"))
        deps = _formula_param_deps(cond.args[2], setup_stmts, param_sym)
        return _deps_to_condition(deps)
    end
    cond isa Expr || throw(ArgumentError("expected a field name, field tuple, Boolean or two-argument update predicate"))
    # Keep legacy expressions using the implicit o/n bindings compatible.
    return cond
end

function _extract_symbols(expr, syms=Set{Symbol}())
    if expr isa Symbol
        push!(syms, expr)
    elseif expr isa Expr
        if expr.head === :. && length(expr.args) == 2 && expr.args[2] isa QuoteNode
            _extract_symbols(expr.args[1], syms)
        else
            for arg in expr.args
                _extract_symbols(arg, syms)
            end
        end
    end
    return syms
end

function _extract_lhs_symbols!(lhs, syms=Set{Symbol}())
    if lhs isa Symbol
        push!(syms, lhs)
    elseif lhs isa Expr
        if lhs.head in (:tuple, :vect, :parameters)
            for a in lhs.args
                _extract_lhs_symbols!(a, syms)
            end
        elseif lhs.head === :(::)
            _extract_lhs_symbols!(lhs.args[1], syms)
        end
    end
    return syms
end

function _assigned_symbols(stmt)
    syms = Set{Symbol}()
    if stmt isa Expr && stmt.head === :(=)
        _extract_lhs_symbols!(stmt.args[1], syms)
    end
    return syms
end

function _stmt_expr(s)
    return s isa Tuple ? s[2] : s
end

function _filter_setup_stmts(setup_stmts, expr)
    isempty(setup_stmts) && return setup_stmts
    used_in_expr = _extract_symbols(expr)
    stmt_info = []
    for item in setup_stmts
        s = _stmt_expr(item)
        defs = _assigned_symbols(s)
        uses = _extract_symbols(s isa Expr && s.head === :(=) ? s.args[2] : s)
        push!(stmt_info, (item, defs, uses))
    end
    needed_syms = copy(used_in_expr)
    needed_indices = Set{Int}()
    changed = true
    while changed
        changed = false
        for (idx, (item, defs, uses)) in reverse(collect(enumerate(stmt_info)))
            if idx ∉ needed_indices
                if isempty(defs) || !isempty(intersect(defs, needed_syms))
                    push!(needed_indices, idx)
                    union!(needed_syms, uses)
                    changed = true
                end
            end
        end
    end
    return [stmt_info[idx][1] for idx in 1:length(stmt_info) if idx in needed_indices]
end
