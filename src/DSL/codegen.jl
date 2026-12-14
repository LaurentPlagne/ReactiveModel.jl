function _build_nested_comprehension(key_tuple, iters, filter_cond)
    if isempty(iters)
        return :([$key_tuple])
    end
    inner = if filter_cond !== nothing
        Expr(:generator, key_tuple, Expr(:filter, filter_cond, Expr(:(=), iters[end][1], iters[end][2])))
    else
        Expr(:generator, key_tuple, Expr(:(=), iters[end][1], iters[end][2]))
    end
    for i in reverse(iters[1:end-1])
        inner = Expr(:flatten, Expr(:generator, inner, Expr(:(=), i[1], i[2])))
    end
    return Expr(:comprehension, inner)
end

function _emit_setup_stmts(filtered)
    out = Any[]
    for item in filtered
        if item isa Tuple
            push!(out, item[1])
            push!(out, item[2])
        else
            push!(out, item)
        end
    end
    return out
end

function _function_with_lnn(sig::Expr, lnn::LineNumberNode, stmts::Vector)
    return Expr(:function, sig, Expr(:block, lnn, stmts...))
end

function _iteration_space_method(struct_expr, data_sym, iters, filter_cond, setup_stmts, lnn::LineNumberNode)
    if isempty(iters)
        return _function_with_lnn(
            :(ReactiveModel.iteration_space(::$struct_expr, $data_sym)),
            lnn,
            [:(return [0])],
        )
    end

    iter_vars = [i[1] for i in iters]
    key_tuple = length(iter_vars) == 1 ? iter_vars[1] : Expr(:tuple, iter_vars...)
    comp_expr = _build_nested_comprehension(key_tuple, iters, filter_cond)
    setup_iter = _emit_setup_stmts(_filter_setup_stmts(setup_stmts, comp_expr))
    return _function_with_lnn(
        :(ReactiveModel.iteration_space(::$struct_expr, $data_sym)),
        lnn,
        Any[setup_iter..., lnn, :(return $comp_expr)],
    )
end

function _key_argument(iters, scalar_key)
    isempty(iters) && return scalar_key
    names = first.(iters)
    return length(names) == 1 ? only(names) : Expr(:tuple, names...)
end

function _emit_variables!(emitted_code, model_identity, model, data_sym, param_sym, scalar_key)
    (; variables, setup_stmts) = model
    var_block_fields = []
    for (vname, iters, filter_cond, l_expr, u_expr, when_cond, domain, v_lnn) in variables
        struct_expr = :(ReactiveModel.VariableTag{$model_identity, $(QuoteNode(vname))})

        # iteration_space
        push!(
            emitted_code,
            _iteration_space_method(struct_expr, data_sym, iters, filter_cond, setup_stmts, v_lnn),
        )

        # variable_bounds (canonical 4-arg form so interactive edits always overwrite in-place)
        return_bounds_expr = (u_expr === nothing) ? :($l_expr) : :(Float64($l_expr), Float64($u_expr))
        key_arg = _key_argument(iters, scalar_key)
        setup_bounds = _emit_setup_stmts(_filter_setup_stmts(setup_stmts, return_bounds_expr))
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.variable_bounds(::$struct_expr, $data_sym, $param_sym, $key_arg)),
                v_lnn,
                Any[setup_bounds..., v_lnn, :(return $return_bounds_expr)],
            ),
        )

        final_when_cond = if when_cond !== nothing
            _normalize_when_cond(when_cond, param_sym, setup_stmts)
        else
            _deps_to_condition(_formula_param_deps(Expr(:tuple, l_expr, u_expr), setup_stmts, param_sym))
        end
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.has_changed(::$struct_expr, o, n)),
                v_lnn,
                Any[:(return $final_when_cond)],
            ),
        )

        push!(var_block_fields, (vname, struct_expr, domain))
    end
    return var_block_fields
end

function _normalize_relation(lhs, rhs, known_vars, emitter)
    terms, left = lower_affine_expr(lhs, known_vars, emitter)
    rhs_terms, right = lower_affine_expr(rhs, known_vars, emitter, -1.0)
    append!(terms, rhs_terms)
    # The RHS has already been negated during affine lowering.
    return terms, :(-($right) - ($left)), left == 0.0 && right == 0.0
end

function _emit_constraints!(emitted_code, model_identity, model, data_sym, param_sym, scalar_key, emitter)
    (; constraints, setup_stmts, known_vars) = model
    ctr_block_fields = []
    for (cname, iters, filter_cond, sense, lhs, rhs, lhs_cond, rhs_cond, c_lnn) in constraints
        struct_expr = :(ReactiveModel.ConstraintTag{$model_identity, $(QuoteNode(cname))})

        # iteration_space
        push!(
            emitted_code,
            _iteration_space_method(struct_expr, data_sym, iters, filter_cond, setup_stmts, c_lnn),
        )

        # constraint_sense
        push!(emitted_code, :(ReactiveModel.constraint_sense(::$struct_expr) = $(QuoteNode(sense))))

        # lhs_terms!
        lhs_stmts, normalized_rhs, zero_rhs = _normalize_relation(lhs, rhs, known_vars, emitter)
        key_arg = _key_argument(iters, scalar_key)
        setup_lhs = _emit_setup_stmts(_filter_setup_stmts(setup_stmts, Expr(:block, lhs_stmts...)))
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.lhs_terms!(::$struct_expr, $emitter, $data_sym, $param_sym, $key_arg)),
                c_lnn,
                Any[setup_lhs..., c_lnn, lhs_stmts..., :(return nothing)],
            ),
        )

        # rhs_value (canonical 4-arg form so interactive edits always overwrite in-place)
        if zero_rhs
            push!(
                emitted_code,
                _function_with_lnn(
                    :(ReactiveModel.rhs_value(::$struct_expr, $data_sym, $param_sym, $key_arg)),
                    c_lnn,
                    Any[:(return 0.0)],
                ),
            )
        else
            setup_rhs = _emit_setup_stmts(_filter_setup_stmts(setup_stmts, normalized_rhs))
            push!(
                emitted_code,
                _function_with_lnn(
                    :(ReactiveModel.rhs_value(::$struct_expr, $data_sym, $param_sym, $key_arg)),
                    c_lnn,
                    Any[setup_rhs..., c_lnn, :(return Float64($normalized_rhs))],
                ),
            )
        end

        final_lhs_cond = if lhs_cond !== nothing
            _normalize_when_cond(lhs_cond, param_sym, setup_stmts)
        else
            _deps_to_condition(_formula_param_deps(Expr(:block, lhs_stmts...), setup_stmts, param_sym))
        end

        final_rhs_cond = if rhs_cond !== nothing
            _normalize_when_cond(rhs_cond, param_sym, setup_stmts)
        else
            _deps_to_condition(_formula_param_deps(normalized_rhs, setup_stmts, param_sym))
        end

        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.lhs_has_changed(::$struct_expr, o, n)),
                c_lnn,
                Any[:(return $final_lhs_cond)],
            ),
        )
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.rhs_has_changed(::$struct_expr, o, n)),
                c_lnn,
                Any[:(return $final_rhs_cond)],
            ),
        )

        push!(ctr_block_fields, (cname, struct_expr))
    end
    return ctr_block_fields
end

function _emit_objective_methods!(emitted_code, model_identity, model, data_sym, param_sym, source, emitter)
    (; objective, setup_stmts, known_vars) = model
    obj_struct_expr = :(ReactiveModel.ObjectiveTag{$model_identity})
    obj_sense = :min
    if objective !== nothing
        obj_sense, expr, obj_when_cond, obj_lnn = objective
        obj_stmts = []
        terms, constant = lower_affine_expr(expr, known_vars, emitter)
        append!(obj_stmts, terms)
        constant == 0.0 || push!(obj_stmts, :(ReactiveModel._add_constant!($emitter, $constant)))
        setup_obj = _emit_setup_stmts(_filter_setup_stmts(setup_stmts, Expr(:block, obj_stmts...)))
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.objective_terms!(::$obj_struct_expr, $emitter, $data_sym, $param_sym)),
                obj_lnn,
                Any[setup_obj..., obj_lnn, obj_stmts..., :(return nothing)],
            ),
        )

        final_obj_when = if obj_when_cond !== nothing
            _normalize_when_cond(obj_when_cond, param_sym, setup_stmts)
        else
            _deps_to_condition(_formula_param_deps(Expr(:block, obj_stmts...), setup_stmts, param_sym))
        end
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.has_changed(::$obj_struct_expr, o, n)),
                obj_lnn,
                Any[:(return $final_obj_when)],
            ),
        )
    else
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.objective_terms!(::$obj_struct_expr, $emitter, $data_sym, $param_sym)),
                source,
                Any[:(return nothing)],
            ),
        )
        push!(
            emitted_code,
            _function_with_lnn(
                :(ReactiveModel.has_changed(::$obj_struct_expr, o, n)),
                source,
                Any[:(return false)],
            ),
        )
    end
    return :(ReactiveModel.Objective($(QuoteNode(obj_sense)), $obj_struct_expr()))
end

function _emit_constructors!(
    emitted_code, model_identity, model_name, data_sym, source, default_nothing_data,
    setup_stmts, var_block_fields, ctr_block_fields, obj_expr_val,
)
    # Model constructor functions (separate :dev and :trim_safe instantiators so
    # Julia never infers the heterogeneous NamedTuple/Tuple branch in :dev mode, and
    # dead-code-eliminates :dev completely when compiled with execution_mode="trim_safe").
    var_symbols = [QuoteNode(v[1]) for v in var_block_fields]
    var_calls = [
        :(ReactiveModel.VariableBlock($(QuoteNode(v[1])), $(v[2])(), $data_sym; domain=$(v[3])))
        for v in var_block_fields
    ]
    ctr_symbols = [QuoteNode(c[1]) for c in ctr_block_fields]
    ctr_calls = [
        :(ReactiveModel.ConstraintBlock($(QuoteNode(c[1])), $(c[2])(), $data_sym))
        for c in ctr_block_fields
    ]

    dev_var_calls = [
        :(ReactiveModel._dev_variable_block_from_space(
            $(QuoteNode(v[1])), $(v[2])(), $data_sym; domain=$(v[3])
        ))
        for v in var_block_fields
    ]
    dev_ctr_calls = [
        :(ReactiveModel._dev_constraint_block_from_space(
            $(QuoteNode(c[1])), $(c[2])(), $data_sym
        ))
        for c in ctr_block_fields
    ]

    setup_ctor = _emit_setup_stmts(_filter_setup_stmts(setup_stmts, Expr(:block, var_calls..., ctr_calls...)))
    push!(
        emitted_code,
        _function_with_lnn(
            :(ReactiveModel._instantiate_dsl_model(::Type{$model_identity}, $data_sym, ::Val{:dev})),
            source,
            Any[
                setup_ctor...,
                :(var_blocks = ReactiveModel._DevVariableBlock[$(dev_var_calls...)]),
                :(ctr_blocks = ReactiveModel._DevConstraintBlock[$(dev_ctr_calls...)]),
                :(return ReactiveModel.ProblemDefinition(
                    ReactiveModel._dev_variable_collection(var_blocks),
                    ReactiveModel._dev_constraint_collection(ctr_blocks),
                    $obj_expr_val,
                )),
            ],
        ),
    )
    push!(
        emitted_code,
        _function_with_lnn(
            :(ReactiveModel._instantiate_dsl_model(::Type{$model_identity}, $data_sym, ::Val{:trim_safe})),
            source,
            Any[
                setup_ctor...,
                :(variables_nt = NamedTuple{($(var_symbols...),)}(($(var_calls...),))),
                :(constraints_nt = NamedTuple{($(ctr_symbols...),)}(($(ctr_calls...),))),
                :(return ReactiveModel.ProblemDefinition(
                    ReactiveModel._collection(ReactiveModel.VariableCollection, variables_nt),
                    ReactiveModel._collection(ReactiveModel.ConstraintCollection, constraints_nt),
                    $obj_expr_val,
                )),
            ],
        ),
    )
    model_sig = if default_nothing_data
        Expr(
            :call,
            model_name,
            Expr(:parameters, Expr(:kw, :mode, :(ReactiveModel._default_mode_val()))),
            Expr(:kw, data_sym, :nothing),
        )
    else
        :($model_name($data_sym; mode=ReactiveModel._default_mode_val()))
    end
    model_fn = _function_with_lnn(
        model_sig,
        source,
        Any[
            :(return ReactiveModel._instantiate_dsl_model(
                $model_identity, $data_sym, ReactiveModel._normalize_mode(mode)
            )),
        ],
    )
    push!(emitted_code, Expr(:macrocall, GlobalRef(Core, Symbol("@__doc__")), source, model_fn))
    return nothing
end

function _build_model_expr(
    model_name::Symbol,
    data_sym::Symbol,
    param_sym::Symbol,
    body::Expr,
    source::LineNumberNode=LineNumberNode(1);
    default_nothing_data::Bool=false,
)
    model = _parse_model(body, data_sym, param_sym, source)
    emitter = gensym(:emit)
    scalar_key = gensym(:key)

    # Deterministic module-scoped identity preserves incremental Revise/REPL edits
    # without invalidating unchanged VariableTag/ConstraintTag specializations.
    model_identity = Symbol("##ReactiveModel_Identity_", model_name)
    emitted_code = Any[:(struct $model_identity end)]
    push!(emitted_code, :(ReactiveModel._model_display_name(::Type{$model_identity}) = $(QuoteNode(model_name))))

    variables = _emit_variables!(emitted_code, model_identity, model, data_sym, param_sym, scalar_key)
    constraints = _emit_constraints!(emitted_code, model_identity, model, data_sym, param_sym, scalar_key, emitter)
    objective = _emit_objective_methods!(emitted_code, model_identity, model, data_sym, param_sym, source, emitter)
    _emit_constructors!(
        emitted_code, model_identity, model_name, data_sym, source, default_nothing_data,
        model.setup_stmts, variables, constraints, objective,
    )
    return Expr(:block, emitted_code...)
end

"""
    @model ModelName(data, param) begin ... end
    @model ModelName(data) begin ... end
    @model ModelName() begin ... end
    @model ModelName begin ... end

Define a reactive linear optimization model with a JuMP-like declarative syntax
and compile-time lowering to typed Julia callbacks.

With `@model ModelName begin ... end`, argument names default to `(data, param)`.
With `@model ModelName(data)` or `@model ModelName()`, the model is declared
without a per-solve parameter argument.
Variables accept `domain=:continuous` (default), `domain=:integer` or
`domain=:binary`, for example `@variable x in [0, 1] domain=:binary`.
The domain is fixed when the definition is constructed. The selected backend
must support it; HiGHS supports integer and binary variables, Clp does not.
Reactivity conditions (`update_when`, `update_lhs_when`, `update_rhs_when`) are
**automatically inferred** by AST inspection with conservative whole-point fallback.
For explicit dependencies, use `update_when :t` or `update_rhs_when (:t, :scenario)`.
Inferred dependencies and field lists compare values with `isequal`.
For a custom rule, use `update_when ((previous, current) -> condition)` returning
a Boolean. Explicit conditions replace inference for their component and must
cover all its dependencies, including normalized affine constants.
`update_lhs_when` and `update_rhs_when` apply only to constraints; a specific
condition overrides `update_when` regardless of clause order. Use `false` for
an invariant component. Legacy expressions using implicit `o`/`n` remain accepted.
"""
macro model(sig, body)
    model_name, data_sym, param_sym, default_nothing_data = if sig isa Symbol
        sig, :data, :param, false
    elseif sig isa Expr && sig.head === :call
        1 <= length(sig.args) <= 3 && all(a -> a isa Symbol, sig.args) ||
            throw(ArgumentError("@model signature must name the model and at most two distinct argument names"))
        name = sig.args[1]
        if length(sig.args) == 1
            name, :_rm_unused_data, :_rm_unused_param, true
        elseif length(sig.args) == 2
            d = sig.args[2]
            p = d === :_rm_unused_param ? :_rm_unused_param2 : :_rm_unused_param
            name, d, p, false
        else
            d = sig.args[2]
            p = sig.args[3]
            d !== p || throw(ArgumentError("@model data and parameter argument names must be distinct"))
            name, d, p, false
        end
    else
        throw(ArgumentError("Expected `@model ModelName(data, param) begin ... end`, got: $sig"))
    end

    return esc(_build_model_expr(model_name, data_sym, param_sym, body, __source__; default_nothing_data))
end

"""
Declare a scalar or indexed variable family with optional bounds and domain, e.g. `@variable x[i in 1:3] in [0, 10]`.
Use this declaration inside [`@model`](@ref).
"""
macro variable(args...)
    throw(ArgumentError("@variable must appear inside @model"))
end

"""
Declare a named affine relation, e.g. `@constraint demand sum(x[i] for i in 1:3) >= point.d`.
Use this declaration inside [`@model`](@ref).
"""
macro constraint(args...)
    throw(ArgumentError("@constraint must appear inside @model"))
end

"""
Declare the affine objective and direction, e.g. `@objective Min x + 2y`.
Use this declaration inside [`@model`](@ref).
"""
macro objective(args...)
    throw(ArgumentError("@objective must appear inside @model"))
end

"""
Declare variable families supplied by another definition, e.g. `@external_variables x y`.
Use this declaration inside [`@model`](@ref).
"""
macro external_variables(args...)
    throw(ArgumentError("@external_variables must appear inside @model"))
end
