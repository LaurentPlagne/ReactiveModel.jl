"""
    using ReactiveModel.Legacy

Restore the former unqualified callback, backend and introspection names
alongside `using ReactiveModel`. New code can import individual names or
qualify them with `ReactiveModel.`. These are the original bindings.
"""
module Legacy
using ..ReactiveModel: AbstractBackend, initialize!, backend_set_verbose_flag!,
    backend_change_col_bounds!, backend_change_cols_bounds!, update_variable_block_bounds!,
    update_constraint_rhs!, update_constraint_variable_coefficients!,
    backend_update_objective_coefficients!, backend_set_objective_sense!, backend_solve!,
    backend_has_duals, backend_write_to_file, backend_change_cols_bounds_scratch,
    backend_flush_row_bounds!, update_constraint_block_rhs!, backend_reset_basis!,
    AbstractVariable, AbstractConstraint, AbstractObjective, VariableTag, ConstraintTag,
    ObjectiveTag, lower_bound, upper_bound, variable_bounds, has_changed, lhs_has_changed,
    rhs_has_changed, lhs_terms!, rhs_value, objective_terms!, Workspace, UpdateCheck,
    iteration_space, constraint_sense, variable_block_offset, constraint_block_offset,
    variable_block_keys, constraint_block_keys, variable_bounds_values, variable_column,
    constraint_row, variable_block_names, constraint_block_names
export AbstractBackend, initialize!, backend_set_verbose_flag!, backend_change_col_bounds!,
    backend_change_cols_bounds!, update_variable_block_bounds!, update_constraint_rhs!,
    update_constraint_variable_coefficients!, backend_update_objective_coefficients!,
    backend_set_objective_sense!, backend_solve!, backend_has_duals, backend_write_to_file,
    backend_change_cols_bounds_scratch, backend_flush_row_bounds!,
    update_constraint_block_rhs!, backend_reset_basis!, AbstractVariable, AbstractConstraint,
    AbstractObjective, VariableTag, ConstraintTag, ObjectiveTag, lower_bound, upper_bound,
    variable_bounds, has_changed, lhs_has_changed, rhs_has_changed, lhs_terms!, rhs_value,
    objective_terms!, Workspace, UpdateCheck, iteration_space, constraint_sense,
    variable_block_offset, constraint_block_offset, variable_block_keys, constraint_block_keys,
    variable_bounds_values, variable_column, constraint_row, variable_block_names,
    constraint_block_names
end
