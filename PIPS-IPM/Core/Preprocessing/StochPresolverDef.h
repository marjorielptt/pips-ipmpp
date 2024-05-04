#pragma once

#define presol_ineq_get_rhs(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->inequality_upper_bounds), (row)))
#define presol_ineq_get_lhs(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->inequality_lower_bounds), (row)))

#define presol_ineq_get_rhs_ind(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->inequality_upper_bound_indicators), (row)))
#define presol_ineq_get_lhs_ind(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->inequality_lower_bound_indicators), (row)))

#define presol_ineq_has_rhs(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->inequality_upper_bound_indicators), (row)))
#define presol_ineq_has_lhs(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->inequality_lower_bound_indicators), (row)))

#define presol_eq_get_rhs(presProb, row) (getSimpleVecFromRowStochVec(*((presProb)->equality_rhs), (row)))

#define presol_column_get_lb(presProb, col) (getSimpleVecFromColStochVec(*((presProb)->primal_lower_bounds), col))
#define presol_column_get_ub(presProb, col) (getSimpleVecFromColStochVec(*((presProb)->primal_upper_bounds), col))

#define presol_column_has_lb(presProb, col) (getSimpleVecFromColStochVec(*((presProb)->primal_lower_bound_indicators), col))
#define presol_column_has_ub(presProb, col) (getSimpleVecFromColStochVec(*((presProb)->primal_upper_bound_indicators), col))