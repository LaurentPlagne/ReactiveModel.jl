function _parse_when_args(args; allow_domain=false, context=:constraint)
    when_cond = nothing
    lhs_cond = nothing
    rhs_cond = nothing
    seen = Set{Symbol}()
    idx = 1
    while idx <= length(args)
        tok = args[idx]
        if allow_domain && tok isa Expr && tok.head in (:(=), :kw) && tok.args[1] === :domain
            idx += 1
            continue
        end
        target = if tok in (:update_when, :when, :changed_when)
            :all
        elseif tok in (:update_lhs_when, :lhs_when)
            :lhs
        elseif tok in (:update_rhs_when, :rhs_when)
            :rhs
        else
            throw(ArgumentError("unknown update clause: $tok"))
        end
        idx < length(args) || throw(ArgumentError("missing condition after $tok"))
        context === :constraint || target === :all ||
            throw(ArgumentError("$tok is only valid on constraints; use update_when on $context declarations"))
        target in seen && throw(ArgumentError("duplicate update clause for $target"))
        push!(seen, target)
        cond = args[idx+1]
        cond === nothing && throw(ArgumentError("missing condition after $tok"))
        if target === :all
            when_cond = cond
        elseif target === :lhs
            lhs_cond = cond
        else
            rhs_cond = cond
        end
        idx += 2
    end
    # Component-specific conditions override the general condition in either order.
    :lhs in seen || (lhs_cond = when_cond)
    :rhs in seen || (rhs_cond = when_cond)
    return when_cond, lhs_cond, rhs_cond
end

function _parse_variable_domain(args)
    domain = QuoteNode(:continuous)
    seen = false
    for arg in args
        if arg isa Expr && arg.head in (:(=), :kw) && arg.args[1] === :domain
            seen && throw(ArgumentError("duplicate variable domain"))
            domain = arg.args[2]
            seen = true
            if domain isa QuoteNode && domain.value ∉ (:continuous, :integer, :binary)
                throw(ArgumentError("variable domain must be :continuous, :integer or :binary"))
            end
        end
    end
    domain
end

"""
    _extract_param_deps(expr, param_sym::Symbol)

Inspect an AST expression to identify which fields of `param_sym` are accessed (e.g. `param.t`).
Returns a `Set{Symbol}` of field names, `Set{Symbol}()` if `param_sym` does not appear,
or `:opaque` if `param_sym` is passed to an arbitrary function or indexed dynamically.
"""
function _validate_setup_target(lhs)
    lhs isa Symbol && return [lhs]
    if lhs isa Expr && lhs.head === :tuple && !isempty(lhs.args)
        return reduce(vcat, (_validate_setup_target(a) for a in lhs.args))
    end
    throw(ArgumentError("setup assignments must bind names or tuples of names; define helpers outside @model"))
end

function _validate_dsl_value(expr)
    expr isa Expr || return nothing
    expr.head in (:(=), :+=, :-=, :*=, :/=, :block, :let, :for, :while, :try,
                  :function, :->, :return, :global, :local, :macrocall, :quote) &&
        throw(ArgumentError("unsupported statement in a DSL value: $expr; use a pure helper defined outside @model"))
    for arg in expr.args
        # Generator bindings are syntax, not assignments to model setup names.
        if expr.head in (:generator, :filter) && arg isa Expr && arg.head === :(=)
            length(arg.args) == 2 || throw(ArgumentError("invalid generator binding"))
            _validate_dsl_value(arg.args[2])
        else
            _validate_dsl_value(arg)
        end
    end
    nothing
end

function _validate_model_structure(variables, constraints, setup, known_vars, data_sym, param_sym)
    for families in (variables, constraints)
        names = first.(families)
        length(unique(names)) == length(names) || throw(ArgumentError("duplicate family name in @model"))
    end
    _check_family_names(first.(variables), first.(constraints))
    bindings = Set([data_sym, param_sym])
    definitions = [_validate_setup_target(_stmt_expr(s).args[1]) for s in setup]
    pending = Set(Iterators.flatten(definitions))
    for (item, names) in zip(setup, definitions)
        stmt = _stmt_expr(item)
        length(unique(names)) == length(names) || throw(ArgumentError("duplicate name in setup assignment"))
        any(n -> n in bindings || n in known_vars, names) &&
            throw(ArgumentError("setup names cannot be reassigned or shadow model arguments or variables"))
        rhs = stmt.args[2]
        isempty(intersect(_extract_symbols(rhs), pending)) ||
            throw(ArgumentError("setup assignments must use earlier bindings; forward or recursive aliases are unsupported"))
        _contains_variable(rhs, known_vars) && throw(ArgumentError("setup aliases must be scalar data or parameters, not decision-variable expressions"))
        _validate_dsl_value(rhs)
        union!(bindings, names)
        setdiff!(pending, names)
    end
    for variable in variables
        _, _, _, lower, upper, _, domain = variable[1:7]
        for value in (lower, upper, domain)
            _contains_variable(value, known_vars) && throw(ArgumentError("variable bounds and domains cannot depend on decision variables"))
            _validate_dsl_value(value)
        end
        deps = _formula_param_deps(domain, setup, param_sym)
        (deps !== :opaque && isempty(deps)) ||
            throw(ArgumentError("variable domains must be independent of parameters"))
    end
    for family in (variables..., constraints...)
        name, iters, filter = family[1:3]
        name in bindings && throw(ArgumentError("family names cannot shadow setup names or model arguments: $name"))
        for (index, space) in iters
            (index in bindings || index in known_vars) && throw(ArgumentError("iterator names cannot shadow setup, model arguments or variables: $index"))
            _validate_dsl_value(space)
        end
        _validate_dsl_value(filter)
        structure = Expr(:tuple, (i[2] for i in iters)..., filter)
        _contains_variable(structure, known_vars) && throw(ArgumentError("family indices and filters cannot depend on decision variables"))
        deps = _formula_param_deps(structure, setup, param_sym)
        (deps !== :opaque && isempty(deps)) ||
            throw(ArgumentError("family indices and filters must be independent of parameters; create a new definition for new keys"))
    end
end

function _macro_lnn(expr::Expr, fallback::LineNumberNode)
    return (length(expr.args) >= 2 && expr.args[2] isa LineNumberNode) ? expr.args[2] : fallback
end

function _declaration_body(expr, location, message)
    expr isa Expr && expr.head === :block || return expr, location
    terms = Any[]
    for item in expr.args
        if item isa LineNumberNode
            location = item
        else
            push!(terms, item)
        end
    end
    length(terms) == 1 || throw(ArgumentError(message))
    return only(terms), location
end

function _parse_model(body, data_sym, param_sym, source)
    body.head === :block || throw(ArgumentError("@model requires a begin/end block"))
    data_sym !== param_sym || throw(ArgumentError("data and parameter argument names must differ"))
    setup_stmts = []
    variables = []
    constraints = []
    objective = nothing
    known_vars = Set{Symbol}()

    current_lnn = source
    for line in body.args
        if line isa LineNumberNode
            current_lnn = line
            continue
        end
        if line isa Expr && line.head === :macrocall
            mname = line.args[1]
            decl_lnn = _macro_lnn(line, current_lnn)
            if mname === Symbol("@variable")
                length(line.args) >= 3 || throw(ArgumentError("@variable requires a declaration"))
                decl = line.args[3]
                ref_expr, l_expr, u_expr = parse_variable_bounds(decl)
                vname, iters, filter_cond = parse_domain_ref(ref_expr)
                when_cond, _, _ = _parse_when_args(line.args[4:end]; allow_domain=true, context=:variable)
                domain = _parse_variable_domain(line.args[4:end])
                push!(known_vars, vname)
                push!(variables, (vname, iters, filter_cond, l_expr, u_expr, when_cond, domain, decl_lnn))
            elseif mname in (Symbol("@external_variables"), Symbol("@known_variables"))
                length(line.args) >= 3 || throw(ArgumentError("external variables require at least one name"))
                for v in line.args[3:end]
                    if v isa Symbol
                        push!(known_vars, v)
                    elseif v isa Expr && v.head === :tuple
                        isempty(v.args) && throw(ArgumentError("external variables require at least one name"))
                        for sub_v in v.args
                            sub_v isa Symbol || throw(ArgumentError("external variables must be names"))
                            push!(known_vars, sub_v)
                        end
                    else
                        throw(ArgumentError("external variables must be names"))
                    end
                end
            elseif mname === Symbol("@constraint")
                length(line.args) >= 4 || throw(ArgumentError("@constraint requires a name and one relation"))
                # @constraint Name[domain] equation
                # or @constraint Name begin equation end
                ref_expr = line.args[3]
                cname, iters, filter_cond = parse_domain_ref(ref_expr)
                eq_expr, decl_lnn = _declaration_body(
                    line.args[4], decl_lnn, "@constraint expects exactly one relation",
                )
                sense, lhs, rhs = split_relation(eq_expr)
                _, lhs_cond, rhs_cond = _parse_when_args(line.args[5:end])
                push!(constraints, (cname, iters, filter_cond, sense, lhs, rhs, lhs_cond, rhs_cond, decl_lnn))
            elseif mname === Symbol("@objective")
                length(line.args) >= 4 || throw(ArgumentError("@objective requires a sense and one expression"))
                # @objective Min / Max expr
                sense = line.args[3]
                sense in (:Min, :min, :minimize, :Max, :max, :maximize) ||
                    throw(ArgumentError("objective sense must be Min or Max, got: $sense"))
                objective === nothing || throw(ArgumentError("duplicate @objective declaration"))
                obj_sense = (sense in (:Min, :min, :minimize)) ? :min : :max
                obj_expr, decl_lnn = _declaration_body(
                    line.args[4], decl_lnn, "@objective expects exactly one affine expression",
                )
                when_cond, _, _ = _parse_when_args(line.args[5:end]; context=:objective)
                objective = (obj_sense, obj_expr, when_cond, decl_lnn)
            else
                throw(ArgumentError("unsupported macro inside @model: $mname"))
            end
        else
            line isa Expr && line.head === :(=) && length(line.args) == 2 ||
                throw(ArgumentError("@model accepts declarations and setup assignments; loops, statements and conditional declarations are unsupported"))
            push!(setup_stmts, (current_lnn, line))
        end
    end

    _validate_model_structure(variables, constraints, setup_stmts, known_vars, data_sym, param_sym)
    for (_, _, _, _, lhs, rhs, _, _, _) in constraints
        _validate_dsl_value(lhs)
        _validate_dsl_value(rhs)
    end
    if objective !== nothing
        _validate_dsl_value(objective[2])
    end
    return (; variables, constraints, objective, setup_stmts, known_vars)
end
