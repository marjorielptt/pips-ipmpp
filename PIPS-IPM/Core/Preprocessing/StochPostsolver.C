/*
 * StochPostsolver.C
 *
 *  Created on: 02.05.2019
 *      Author: Nils-Christian Kempke
 */

#include "StochPostsolver.h"
#include "Vector.hpp"
#include "PIPSIPMppOptions.h"
#include "DistributedVectorUtilities.h"
#include <limits>
#include <memory>
#include <stdexcept>
#include <iostream>
#include <iterator>
#include <numeric>

StochPostsolver::StochPostsolver(const DistributedProblem& original_problem) : Postsolver(original_problem),
   postsolve_tol(pipsipmpp_options::get_double_parameter("POSTSOLVE_TOLERANCE")),
   INF_NEG(-pipsipmpp_options::get_double_parameter("PRESOLVE_INFINITY")),
   INF_POS(pipsipmpp_options::get_double_parameter("PRESOLVE_INFINITY")),
   n_rows_original(original_problem.my + original_problem.mz),
   n_cols_original(original_problem.nx), padding_origcol{cloneStochVector<double, int>(*original_problem.objective_gradient)},
   padding_origrow_equality{cloneStochVector<double, int>(*original_problem.equality_rhs)},
   padding_origrow_inequality{cloneStochVector<double, int>(*original_problem.inequality_upper_bounds)},
   eq_row_marked_modified{dynamic_cast<DistributedVector<int>*>(padding_origrow_equality->clone())},
   ineq_row_marked_modified{dynamic_cast<DistributedVector<int>*>(padding_origrow_inequality->clone())},
   column_marked_modified{dynamic_cast<DistributedVector<int>*>(padding_origcol->clone())},
   row_storage(dynamic_cast<const DistributedMatrix&>(*original_problem.equality_jacobian)),
   col_storage(dynamic_cast<const DistributedMatrix&>(*original_problem.equality_jacobian),
      dynamic_cast<const DistributedMatrix&>(*original_problem.inequality_jacobian)),
   eq_row_stored_last_at{dynamic_cast<DistributedVector<int>*>(padding_origrow_equality->clone())},
   ineq_row_stored_last_at{dynamic_cast<DistributedVector<int>*>(padding_origrow_inequality->clone())},
   col_stored_last_at{dynamic_cast<DistributedVector<int>*>(padding_origcol->clone())},
   last_upper_bound_tightened{dynamic_cast<DistributedVector<int>*>(col_stored_last_at->clone())},
   last_lower_bound_tightened{dynamic_cast<DistributedVector<int>*>(col_stored_last_at->clone())},
   length_array_outdated_indicators(3),
   array_outdated_indicators(new bool[length_array_outdated_indicators]),
   outdated_linking_vars(array_outdated_indicators[0]),
   outdated_equality_linking_rows(array_outdated_indicators[1]),
   outdated_inequality_linking_rows(array_outdated_indicators[2]) {
   std::memset(array_outdated_indicators, 0, length_array_outdated_indicators * sizeof(bool));

   const int n_linking_vars = (padding_origcol->first) ? padding_origcol->first->length() : 0;

   const int n_linking_A = (padding_origrow_equality->last) ? padding_origrow_equality->last->length() : 0;
   const int n_linking_C = (padding_origrow_inequality->last) ? padding_origrow_inequality->last->length() : 0;

   assert(5.0 * n_linking_vars < std::numeric_limits<int>::max());

   const int length_array_linking_var_changes = 5 * n_linking_vars;
   array_linking_var_changes.resize(length_array_linking_var_changes, 0.0);

   x_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data(), n_linking_vars);
   v_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + n_linking_vars,
      n_linking_vars);
   w_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + 2 * n_linking_vars,
      n_linking_vars);
   gamma_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + 3 * n_linking_vars,
      n_linking_vars);
   phi_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + 4 * n_linking_vars,
      n_linking_vars);

   const int length_array_eq_linking_row_changes = n_linking_A;
   array_eq_linking_row_changes.resize(length_array_eq_linking_row_changes, 0.0);

   y_changes = std::make_unique<DenseVector<double>>(array_eq_linking_row_changes.data(), n_linking_A);

   assert(4.0 * n_linking_C < std::numeric_limits<int>::max());

   const int length_array_ineq_linking_row_changes = 4 * n_linking_C;
   array_ineq_linking_row_changes.resize(length_array_ineq_linking_row_changes, 0.0);

   z_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data(), n_linking_C);
   s_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data() + n_linking_C, n_linking_C);
   t_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data() + 2 * n_linking_C,
      n_linking_C);
   u_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data() + 3 * n_linking_C,
      n_linking_C);

   padding_origcol->setToConstant(1);
   padding_origrow_equality->setToConstant(1);
   padding_origrow_inequality->setToConstant(1);

   eq_row_marked_modified->setToConstant(1);
   ineq_row_marked_modified->setToConstant(1);
   column_marked_modified->setToConstant(1);

   eq_row_stored_last_at->setToConstant(-1);
   ineq_row_stored_last_at->setToConstant(-1);
   col_stored_last_at->setToConstant(-1);

   last_upper_bound_tightened->setToConstant(-1);
   last_lower_bound_tightened->setToConstant(-1);

   start_idx_float_values.push_back(0);
   start_idx_int_values.push_back(0);
   start_idx_row_indices.push_back(0);
   start_idx_col_indices.push_back(0);

   /// stuff for synchronization
}

StochPostsolver::~StochPostsolver() {
   delete[] array_outdated_indicators;
}

void StochPostsolver::notifyRowModified(const ROW_INDEX& row) {
   assert(!row.is_empty());
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*eq_row_marked_modified, row) = 1;
   else
      getSimpleVecFromRowStochVec(*ineq_row_marked_modified, row) = 1;
}

void StochPostsolver::notifyColModified(const COL_INDEX& col) {
   assert(!col.is_empty());
   getSimpleVecFromColStochVec(*column_marked_modified, col) = 1;
}

bool StochPostsolver::isRowModified(const ROW_INDEX& row) const {
   assert(!row.is_empty());
   if (row.is_equality())
      return getSimpleVecFromRowStochVec(*eq_row_marked_modified, row) == 1;
   else
      return getSimpleVecFromRowStochVec(*ineq_row_marked_modified, row) == 1;
}

void StochPostsolver::markRowClean(const ROW_INDEX& row) {
   assert(!row.is_empty());
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*eq_row_marked_modified, row) = -1;
   else
      getSimpleVecFromRowStochVec(*ineq_row_marked_modified, row) = -1;
}

void StochPostsolver::markColClean(const COL_INDEX& col) {
   assert(!col.is_empty());
   getSimpleVecFromColStochVec(*col_stored_last_at, col) = -1;
}

bool StochPostsolver::isColModified(const COL_INDEX& col) const {
   assert(!col.is_empty());
   return getSimpleVecFromColStochVec(*column_marked_modified, col) == 1;
}

int StochPostsolver::storeRow(const ROW_INDEX& row, const DistributedMatrix& matrix_row) {
   assert(!row.is_empty());

   if (isRowModified(row)) {
      markRowClean(row);

      const int stored_at = row_storage.storeRow(row, matrix_row);

      if (row.is_equality())
         getSimpleVecFromRowStochVec(*eq_row_stored_last_at, row) = stored_at;
      else
         getSimpleVecFromRowStochVec(*ineq_row_stored_last_at, row) = stored_at;

      return stored_at;
   } else {
      if (row.is_equality()) {
         assert(getSimpleVecFromRowStochVec(*eq_row_stored_last_at, row) != -1);
         return getSimpleVecFromRowStochVec(*eq_row_stored_last_at, row);
      } else {
         assert(getSimpleVecFromRowStochVec(*ineq_row_stored_last_at, row) != -1);
         return getSimpleVecFromRowStochVec(*ineq_row_stored_last_at, row);
      }
   }
}

int StochPostsolver::storeColumn(const COL_INDEX& col, const DistributedMatrix& matrix_col_eq,
   const DistributedMatrix& matrix_col_ineq) {
   assert(!col.is_empty());

   if (isColModified(col)) {
      markColClean(col);
      const int stored_at = col_storage.storeCol(col, matrix_col_eq, matrix_col_ineq);

      getSimpleVecFromColStochVec(*col_stored_last_at, col) = stored_at;

      return stored_at;
   } else {
      assert(getSimpleVecFromColStochVec(*col_stored_last_at, col) != -1);
      return getSimpleVecFromColStochVec(*col_stored_last_at, col);
   }
}

void StochPostsolver::notifyFixedSingletonFromInequalityColumn(const COL_INDEX& col, const ROW_INDEX& row, double value,
   double coeff, double xlow_old, double xupp_old) {
   assert(!col.is_empty());
   assert(!was_removed(col));

   reductions.emplace_back(FIXED_COLUMN_SINGLETON_FROM_INEQUALITY);

   col_indices.push_back(col);
   row_indices.push_back(row);

   float_values.push_back(value);
   float_values.push_back(coeff);
   float_values.push_back(xlow_old);
   float_values.push_back(xupp_old);

   finishNotify();
}

void
StochPostsolver::notifyFreeColumnSingletonInequalityRow(const ROW_INDEX& row, const COL_INDEX& col, double rhs, double coeff,
   double xlow, double xupp,
   const DistributedMatrix& matrix_row) {
   assert(!row.is_empty());
   assert_if_then(col.is_empty(), row.is_linking_row());

   markRowRemoved(row);

   reductions.push_back(FREE_COLUMN_SINGLETON_INEQUALITY_ROW);

   row_indices.push_back(row);
   col_indices.push_back(col);

   const int index_stored_row = row_storage.storeRow(row, matrix_row);

   int_values.push_back(index_stored_row);

   float_values.push_back(rhs);
   float_values.push_back(coeff);
   float_values.push_back(xlow);
   float_values.push_back(xupp);

   finishNotify();
}

void StochPostsolver::putBoundTighteningLinkingRowSyncEvent() {
   reductions.push_back(BOUND_TIGHTENING_LINKING_ROW_SYNC_EVENT);

   finishNotify();
}

void StochPostsolver::notify_reduce_linking_vars() {
   reductions.push_back(REDUCE_LINKING_VARS);
   finishNotify();
}

void StochPostsolver::putLinkingVarsSyncEvent() {
   reductions.push_back(LINKING_VARS_SYNC_EVENT);
   finishNotify();
}

void StochPostsolver::putLinkingRowIneqSyncEvent() {
   reductions.push_back(LINKING_INEQ_ROW_SYNC_EVENT);
   finishNotify();
}

void StochPostsolver::putLinkingRowEqSyncEvent() {
   reductions.push_back(LINKIN_EQ_ROW_SYNC_EVENT);
   finishNotify();
}

void
StochPostsolver::notifyFreeColumnSingletonEquality(const ROW_INDEX& row, const COL_INDEX& col, double rhs, double obj_coeff,
   double col_coeff, double xlow, double xupp, const DistributedMatrix& matrix_row) {

   assert(!row.is_empty());
   assert_if_then(!col.is_empty(), !was_removed(col));
   assert(!was_removed(row));

   markRowRemoved(row);

   const int stored_row_idx = storeRow(row, matrix_row);

   reductions.push_back(FREE_COLUMN_SINGLETON_EQUALITY);

   col_indices.push_back(col);
   row_indices.push_back(row);

   float_values.push_back(rhs);
   float_values.push_back(obj_coeff);
   float_values.push_back(col_coeff);
   float_values.push_back(xlow);
   float_values.push_back(xupp);
   int_values.push_back(stored_row_idx);

   finishNotify();
}

/* substitute col2 with scalar * col1 + translation
 *
 * this happens for:
 *    two equality rows - coeff_col2 != 0
 *    two inequality rows (lot's of prerequisites)
 *
 */
void StochPostsolver::notifyNearlyParallelRowSubstitution(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1,
   const COL_INDEX& col2, double scalar,
   double translation, double obj_col1, double obj_col2, double xlow_col2, double xupp_col2, double coeff_col1,
   double coeff_col2,
   double parallel_factor) {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.node() == row2.node());

   /* both rows must be in the same system */
   assert_iff(row1.is_equality(), row2.is_equality());
   assert(!col2.is_empty());
   assert_if_then(row1.is_inequality(), !col1.is_empty());
   assert(!PIPSisZero(coeff_col2));
   assert_if_then(row2.is_inequality(), !PIPSisZero(coeff_col1) && PIPSisLT(0.0, coeff_col1 * coeff_col2) && PIPSisZero(translation));
   // todo : linking rows are not possible yet
   assert(!row1.is_linking_row() && !row2.is_linking_row());
   assert_if_then(!col1.is_empty(), !was_removed(col1));
   assert_if_then(col1.is_empty(), PIPSisZero(coeff_col1));
   assert(!was_removed(col2));
   assert(!was_removed(row1));
   assert(!was_removed(row2));

   reductions.push_back(NEARLY_PARALLEL_ROW_SUBSTITUTION);

   col_indices.push_back(col1);
   col_indices.push_back(col2);
   row_indices.push_back(row1);
   row_indices.push_back(row2);

   float_values.push_back(scalar);
   float_values.push_back(translation);
   float_values.push_back(obj_col1);
   float_values.push_back(obj_col2);

   float_values.push_back(xlow_col2);
   float_values.push_back(xupp_col2);

   float_values.push_back(coeff_col1);
   float_values.push_back(coeff_col2);

   float_values.push_back(parallel_factor);
   finishNotify();
}

/* bounds on col1 get tightened by col2 with col1 = parallelity_factor * col2 */
void
StochPostsolver::notifyNearlyParallelRowBoundsTightened(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1,
   const COL_INDEX& col2, double xlow_col1,
   double xupp_col1, double xlow_col2, double xupp_col2, double coeff_col1, double coeff_col2, double scalar,
   double translation,
   double parallel_factor, double rhs, double clow, double cupp) {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_equality());
   assert(!col1.is_empty());
   assert_if_then(row2.is_equality(), !col2.is_empty());
   assert_if_then(row2.is_inequality(), col2.is_empty());
   assert(!was_removed(row1));
   assert(!was_removed(row1));
   assert(!was_removed(col1));
   assert_if_then(!col2.is_empty(), !was_removed(col2));
   assert_if_then(col2.is_empty(), PIPSisZero(coeff_col2) && (xlow_col2 == INF_NEG) && (xupp_col2 == INF_POS));
   assert(!PIPSisZero(scalar));

   reductions.push_back(NEARLY_PARALLEL_ROW_BOUNDS_TIGHTENED);

   row_indices.push_back(row1);
   row_indices.push_back(row2);
   col_indices.push_back(col1);
   col_indices.push_back(col2);

   float_values.push_back(xlow_col1);
   float_values.push_back(xupp_col1);
   float_values.push_back(xlow_col2);
   float_values.push_back(xupp_col2);

   float_values.push_back(coeff_col1);
   float_values.push_back(coeff_col2);

   float_values.push_back(scalar);
   float_values.push_back(translation);
   float_values.push_back(parallel_factor);

   float_values.push_back(rhs);
   float_values.push_back(clow);
   float_values.push_back(cupp);

   finishNotify();
}

/* tighten row1 bounds with row2 bounds - row1 = s * row2 */
void StochPostsolver::notifyParallelRowsBoundsTightened(const ROW_INDEX& row1, const ROW_INDEX& row2, double clow_old,
   double cupp_old, double clow_new,
   double cupp_new, double factor) {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());
   assert(!was_removed(row1));
   assert(!was_removed(row2));

   reductions.push_back(PARALLEL_ROWS_BOUNDS_TIGHTENED);

   row_indices.push_back(row1);
   row_indices.push_back(row2);

   float_values.push_back(clow_old);
   float_values.push_back(cupp_old);
   float_values.push_back(clow_new);
   float_values.push_back(cupp_new);
   float_values.push_back(factor);

   finishNotify();
}

void StochPostsolver::notifyTransformedInequalitiesIntoEqualties() {
   transformed_inequalities_to_equalities = true;
}

void StochPostsolver::notify_col_bound_removed(const COL_INDEX& col, double bound_old, bool is_upper_bound) {
   assert(!col.is_empty());

   reductions.push_back(COLUMN_BOUND_REMOVED);

   col_indices.push_back(col);
   float_values.push_back(bound_old);
   int_values.push_back(is_upper_bound);

   finishNotify();
}

/* bounds got tightened by propagating a singleton row - not necessary to store whole row */
void
StochPostsolver::notifySingletonRowBoundsTightened(const ROW_INDEX& row, const COL_INDEX& col, double xlow_old, double xupp_old,
   double xlow_new,
   double xupp_new, double coeff) {
   assert(!col.is_empty());
   assert_if_then(row.is_empty(), col.is_linking_col());
   assert(PIPSisLE(xlow_new, xupp_new));
   assert(xupp_new != INF_POS || xlow_new != INF_NEG);
   assert(!PIPSisZero(coeff) || coeff == NAN);
   assert_if_then(coeff == NAN, !col.is_empty() && row.is_empty());
   assert_if_then(!row.is_empty(), !was_removed(row));
   assert(!was_removed(col));

   ReductionType red = row.is_equality() ? SINGLETON_EQUALITY_ROW : SINGLETON_INEQUALITY_ROW;

   if (red == SINGLETON_EQUALITY_ROW)
      assert(xupp_new == xlow_new);

   reductions.push_back(red);

   row_indices.push_back(row);
   col_indices.push_back(col);

   float_values.push_back(xlow_old);
   float_values.push_back(xupp_old);
   float_values.push_back(xlow_new);
   float_values.push_back(xupp_new);
   float_values.push_back(coeff);

   finishNotify();
}

/** Notifies the postsolver, that a column bound has changed.
 * In postsolve, this will only recompute the slack. A different postsolve operation has to take care of the bound dual adjustment! */
void
StochPostsolver::notify_column_bound_changed(const COL_INDEX& col, double bound_old, int is_upper_bound)
{
   assert(!col.is_empty());

   reductions.push_back(COLUMN_BOUND_CHANGED);

   col_indices.push_back(col);
   float_values.push_back(bound_old);
   int_values.push_back(is_upper_bound);

   finishNotify();
}

void
StochPostsolver::notify_fixed_column(const COL_INDEX& col, double old_lb, double old_ub, double value, double obj_coeff, const DistributedMatrix& eq_mat,
   const DistributedMatrix& ineq_mat) {
   assert(!col.is_empty());
   assert(!was_removed(col));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   markColumnRemoved(col);

   /* Neet to store the column's values to be able to compute its multiplier later on. */
   const int col_index = col_storage.storeCol(col, eq_mat, ineq_mat);

   reductions.push_back(FIXED_COLUMN);

   col_indices.push_back(col);

   int_values.push_back(col_index);

   float_values.push_back(old_lb);
   float_values.push_back(old_ub);
   float_values.push_back(value);
   float_values.push_back(obj_coeff);

   finishNotify();
}

void
StochPostsolver::notifyFixedEmptyColumn(const COL_INDEX& col, double value, double obj_coeff, double xlow, double xupp) {
   assert(!col.is_empty());
   assert(!was_removed(col));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.node()));
   assert(PIPSisLEFeas(xlow, value));
   assert(PIPSisLEFeas(value, xupp));

   markColumnRemoved(col);

   reductions.push_back(FIXED_EMPTY_COLUMN);
   col_indices.push_back(col);
   float_values.push_back(value);
   float_values.push_back(obj_coeff);
   float_values.push_back(xlow);
   float_values.push_back(xupp);

   finishNotify();
}

void StochPostsolver::notify_dual_fixed_column(const COL_INDEX& col, double xlow, double xupp, bool fixed_to_upper_bound, double objective, const std::vector<ROW_INDEX>& removed_rows,
   const DistributedMatrix& eq_mat, const DistributedMatrix& ineq_mat, const DistributedVector<double>& clow, const DistributedVector<double>& cupp )
{
   assert( !col.is_empty() );
   assert( !was_removed(col) );
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.node()) );

   markColumnRemoved(col);

   assert_if_then (fixed_to_upper_bound && xupp != INF_POS, removed_rows.empty());
   assert_if_then(!fixed_to_upper_bound && xlow != INF_NEG, removed_rows.empty() );

   reductions.push_back(ReductionType::DUAL_FIXED_COLUMN);
   col_indices.push_back(col);
   float_values.push_back(xlow);
   float_values.push_back(xupp);
   float_values.push_back(objective);

   const int index_stored_col = storeColumn(col, eq_mat, ineq_mat);
   int_values.push_back(index_stored_col);

   int_values.push_back(fixed_to_upper_bound);
   int_values.push_back(removed_rows.size());

   for( const auto& row : removed_rows )
   {
      assert(!was_removed(row));
      assert(row.is_inequality());

      markRowRemoved(row);

      const int index_stored_row = storeRow(row, ineq_mat);

      row_indices.push_back(row);
      int_values.push_back(index_stored_row);
      float_values.push_back(getSimpleVecFromRowStochVec(clow, row));
      float_values.push_back(getSimpleVecFromRowStochVec(cupp, row));
   }

   finishNotify();
}

void StochPostsolver::notifyRedundantSide(const ROW_INDEX& row, bool is_upper_side, double lhs, double rhs) {
   assert(!row.is_empty());
   assert(row.is_inequality());
   assert(!was_removed(row));
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));

   reductions.push_back(REDUNDANT_SIDE);
   row_indices.push_back(row);

   int_values.push_back(is_upper_side);
   float_values.push_back(lhs);
   float_values.push_back(rhs);

   finishNotify();
}

void StochPostsolver::notifyRedundantRow(const ROW_INDEX& row, int iclow, int icupp, double lhs, double rhs,
   const DistributedMatrix& matrix_row) {
   assert(!row.is_empty());
   assert(iclow == 1 || iclow == 0);
   assert(icupp == 1 || icupp == 0);
   assert_if_then(row.system_type() == SystemType::INEQUALITY_SYSTEM, iclow + icupp > 0);
   assert(!was_removed(row));
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));

   markRowRemoved(row);

   /* save row for postsolve */
   reductions.push_back(REDUNDANT_ROW);
   row_indices.push_back(row);

   const int index_stored_row = storeRow(row, matrix_row);

   float_values.push_back(lhs);
   float_values.push_back(rhs);
   int_values.push_back(index_stored_row);
   int_values.push_back(iclow);
   int_values.push_back(icupp);

   finishNotify();
}

void StochPostsolver::notify_forcing_row(const ROW_INDEX& row, double lhs, double rhs, int has_lhs, int has_rhs, int towards_max_activity,
  const DistributedMatrix& matrix_row)
{
   assert(!row.is_empty());
   assert_if_then (row.system_type() == SystemType::INEQUALITY_SYSTEM, has_lhs + has_rhs > 0);
   assert(!was_removed(row));
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));

   reductions.push_back(FORCING_ROW);

   row_indices.push_back(row);

   float_values.push_back(lhs);
   float_values.push_back(rhs);

   const int index_stored_row = storeRow(row, matrix_row);
   int_values.push_back(index_stored_row);

   int_values.push_back(has_lhs);
   int_values.push_back(has_rhs);
   int_values.push_back(towards_max_activity);

   finishNotify();
}

void StochPostsolver::beginBoundTightening() {
   putBoundTighteningLinkingRowSyncEvent();
   putLinkingVarsSyncEvent();
}

void StochPostsolver::endBoundTightening(const std::vector<int>& store_linking_rows_A,
   const std::vector<int>& store_linking_rows_C,
   const DistributedMatrix& mat_A, const DistributedMatrix& mat_C) {
   reductions.push_back(STORE_BOUND_TIGHTENING_LINKING_ROWS);
   for (unsigned int i = 0; i < store_linking_rows_A.size(); ++i) {
      if (store_linking_rows_A[i] != 0) {
         const ROW_INDEX row(SystemType::EQUALITY_SYSTEM, -1, i, true);
         const int index = row_storage.storeRow(row, mat_A);

         row_indices.push_back(row);
         int_values.push_back(index);
      }
   }
   for (unsigned int i = 0; i < store_linking_rows_C.size(); ++i) {
      if (store_linking_rows_C[i] != 0) {
         const ROW_INDEX row(SystemType::INEQUALITY_SYSTEM, -1, i, true);
         const int index = row_storage.storeRow(row, mat_C);

         row_indices.push_back(row);
         int_values.push_back(index);
      }
   }

   finishNotify();
}

void StochPostsolver::notifyRowPropagatedBound(const ROW_INDEX& row, const COL_INDEX& col, double old_bound, double new_bound,
   bool is_upper_bound,
   const DistributedMatrix& matrix_row) {
   assert(!PIPSisEQ(old_bound, new_bound));
   assert(!col.is_empty());
   assert_if_then_else(is_upper_bound, PIPSisLT(new_bound, old_bound), PIPSisLT(old_bound, new_bound));

   // TODO : check!
   int& index_last = is_upper_bound ? getSimpleVecFromColStochVec(*last_upper_bound_tightened, col)
      : getSimpleVecFromColStochVec(*last_lower_bound_tightened, col);
   if (index_last != -1) {
      reductions.at(index_last) = DELETED;
      /* copy old old_bounds */
      assert(int_values.at(start_idx_int_values.at(index_last)) == is_upper_bound);
      old_bound = float_values.at(start_idx_float_values.at(index_last));
      if (is_upper_bound)
         assert(PIPSisLT(new_bound, float_values.at(start_idx_float_values.at(index_last) + 1)));
      else
         assert(PIPSisLT(float_values.at(start_idx_float_values.at(index_last) + 1), new_bound));
   }
   index_last = reductions.size();

   reductions.push_back(BOUNDS_TIGHTENED);

   row_indices.push_back(row);
   col_indices.push_back(col);

   const int index_stored_row = row.is_empty() ? -1 : storeRow(row, matrix_row);

   int_values.push_back(is_upper_bound);
   int_values.push_back(index_stored_row);

   float_values.push_back(old_bound);
   float_values.push_back(new_bound);

   finishNotify();
}

void StochPostsolver::notifyDeletedRow(SystemType, int, int, bool) {
   throw std::runtime_error("Not yet implemented");
}

void StochPostsolver::notifyParallelColumns() {
   throw std::runtime_error("Not yet implemented");
}

void StochPostsolver::finishNotify() {
   assert(reductions.size() == start_idx_float_values.size());
   assert(reductions.size() == start_idx_int_values.size());
   assert(reductions.size() == start_idx_row_indices.size());

   start_idx_int_values.push_back(int_values.size());
   start_idx_float_values.push_back(float_values.size());
   start_idx_row_indices.push_back(row_indices.size());
   start_idx_col_indices.push_back(col_indices.size());
}

bool StochPostsolver::was_removed(const COL_INDEX& col) const {
   assert(!col.is_empty());
   return getSimpleVecFromColStochVec(*padding_origcol, col) == -1;
}

void StochPostsolver::markColumnRemoved(const COL_INDEX& col) {
   assert(!col.is_empty());
   assert(!was_removed(col));
   getSimpleVecFromColStochVec(*padding_origcol, col) = -1;
}

void StochPostsolver::markColumnAdded(const COL_INDEX& col) {
   assert(!col.is_empty());
   assert(was_removed(col));
   getSimpleVecFromColStochVec(*padding_origcol, col) = 1;
}

bool StochPostsolver::was_removed(const ROW_INDEX& row) const {
   assert(!row.is_empty());
   if (row.is_equality())
      return getSimpleVecFromRowStochVec(*padding_origrow_equality, row) == -1;
   else
      return getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) == -1;
}

void StochPostsolver::markRowRemoved(const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(!was_removed(row));
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*padding_origrow_equality, row) = -1;
   else
      getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) = -1;
}

// todo use somehow?
void StochPostsolver::markRowAdded(const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(was_removed(row));
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*padding_origrow_equality, row) = 1;
   else
      getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) = 1;
}

// todo : usage and check of padding origrow - can already be done - even without any dual postsolve stuff
// todo : sort reductions by nodes ? and then reverse ?
PostsolveStatus
StochPostsolver::postsolve(const Variables& reduced_solution, Variables& original_solution, TerminationStatus result_code) {
   if (my_rank == 0)
      std::cout << "start postsolving...\n";

   if (result_code != TerminationStatus::SUCCESSFUL_TERMINATION) {
      if (my_rank == 0)
         std::cout << "postsolving non-optimal solution - will not check tolerances\n";

      postsolve_tol = std::numeric_limits<double>::max();
   }

   const auto& stoch_reduced_sol = dynamic_cast<const DistributedVariables&>(reduced_solution);
   auto& stoch_original_sol = dynamic_cast<DistributedVariables&>(original_solution);

   /* original variables are now reduced vars padded with zeros */
   setOriginalVarsFromReduced(stoch_reduced_sol, stoch_original_sol);

   bool postsolve_success = true;
   /* post-solve the reductions in reverse order */
   /* shift the postsolve of bound tightenings to the very end since they are numerically unstable */
   for (int i = reductions.size() - 1; i >= 0; --i) {
      const ReductionType type = reductions.at(i);

      switch (type) {
         case DELETED: {
            break;
         }
         case COLUMN_BOUND_CHANGED: {
            const bool success = postsolve_change_column_bound(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;

         }
         case COLUMN_BOUND_REMOVED: {
            const bool success = postsolve_reset_column_bound(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case REDUNDANT_SIDE: {
            const bool success = postsolveRedundantSide(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case REDUNDANT_ROW: {
            const bool success = postsolveRedundantRow(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FORCING_ROW: {
            const bool success = postsolveForcingRow(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case BOUNDS_TIGHTENED: {
            const bool success = postsolveBoundsTightened(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FIXED_COLUMN: {
            const bool success = postsolveFixedColumn(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FIXED_EMPTY_COLUMN: {
            const bool success = postsolveFixedEmptyColumn(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FIXED_COLUMN_SINGLETON_FROM_INEQUALITY: {
            const bool success = postsolveFixedColumnSingletonFromInequality(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case SINGLETON_EQUALITY_ROW: {
            const bool success = postsolveSingletonEqualityRow(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case SINGLETON_INEQUALITY_ROW: {
            const bool success = postsolveSingletonInequalityRow(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FREE_COLUMN_SINGLETON_EQUALITY: {
            const bool success = postsolveFreeColumnSingletonEquality(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case NEARLY_PARALLEL_ROW_SUBSTITUTION: {
            const bool success = postsolveNearlyParallelRowSubstitution(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case NEARLY_PARALLEL_ROW_BOUNDS_TIGHTENED: {
            const bool success = postsolveNearlyParallelRowBoundsTightened(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FREE_COLUMN_SINGLETON_INEQUALITY_ROW: {
            const bool success = postsolveFreeColumnSingletonInequalityRow(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case PARALLEL_ROWS_BOUNDS_TIGHTENED: {
            const bool success = postsolveParallelRowsBoundsTightened(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case DUAL_FIXED_COLUMN:
         {
            const bool success = postsolveDualFixedColumn(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case LINKING_VARS_SYNC_EVENT: {
            const bool success = syncLinkingVarChanges(stoch_original_sol);
            postsolve_success = postsolve_success && success;
            break;
         }
         case LINKING_INEQ_ROW_SYNC_EVENT: {
            const bool success = syncIneqLinkingRowChanges(stoch_original_sol);
            postsolve_success = postsolve_success && success;
            break;
         }
         case LINKIN_EQ_ROW_SYNC_EVENT: {
            const bool success = syncEqLinkingRowChanges(stoch_original_sol);
            postsolve_success = postsolve_success && success;
            break;
         }
         case BOUND_TIGHTENING_LINKING_ROW_SYNC_EVENT: {
            const bool success = syncLinkingRowsAfterBoundTightening(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case REDUCE_LINKING_VARS: {
            const bool success = reduce_linking_vars(stoch_original_sol);
            postsolve_success = postsolve_success && success;
            break;
         }
         case STORE_BOUND_TIGHTENING_LINKING_ROWS: {
            break;
         }
         default: {
            throw std::runtime_error("Tried to postsolve not supported reduction type");
            break;
         }
      }
   }

   /* compute all s, t and u that have not yet been computed */

   /* assert that all variables have been set */
   assert(stoch_original_sol.isRootNodeInSync());
   assert(allVariablesSet(stoch_original_sol));
   if (my_rank == 0)
      std::cout << "finished postsolving...\n";

   if (postsolve_success)
      return PRESOLVE_OK;
   else
      return PRESOLVE_FAIL;
}

/** Postsolve operation for notify_col_bound_removed.
 * Reintroduces a column bound which is assumed to be implied by the problem indirectly.
 * Adding a column bound forces the computation of the column's slacks and setting its dual to zero.
 */
bool StochPostsolver::postsolve_reset_column_bound(DistributedVariables& original_vars, int reduction_idx) const {
   assert(reductions.at(reduction_idx) == COLUMN_BOUND_REMOVED);

   const auto [old_bound] = get_double_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [upper_bound] = get_int_values<1>(reduction_idx);

   auto& primal = get_primal(original_vars, col);
   auto [slack_lower, slack_upper] = get_primal_slacks(original_vars, col);
   auto [dual_lower, dual_upper] = get_varbound_duals(original_vars, col);

   if (upper_bound) {
      assert(PIPSisLTFeas(primal, old_bound));
      slack_upper.get() = (old_bound == INF_POS) ? 0.0 : old_bound - primal;
      dual_upper.get() = 0.0;
   } else {
      assert(PIPSisLTFeas(old_bound, primal));
      slack_lower.get() = (old_bound == INF_NEG) ? 0.0 : primal - old_bound;
      dual_lower.get() = 0.0;
   }

   return true;
}

/** Changes a column bound by adjusting the column's slack.
 *
 * Does not modify the dual of the column!
 */
bool StochPostsolver::postsolve_change_column_bound(DistributedVariables& original_vars, int reduction_idx) const {
   assert(reductions.at(reduction_idx) == COLUMN_BOUND_CHANGED);

   const auto [old_bound] = get_double_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [upper_bound] = get_int_values<1>(reduction_idx);

   auto& primal = get_primal(original_vars, col);
   auto [slack_lower, slack_upper] = get_primal_slacks(original_vars, col);

   if (upper_bound) {
      assert(PIPSisLTFeas(primal, old_bound));
      slack_upper.get() = (old_bound == INF_POS) ? 0.0 : old_bound - primal;
   } else {
      assert(PIPSisLTFeas(old_bound, primal));
      slack_lower.get() = (old_bound == INF_NEG) ? 0.0 : primal - old_bound;
   }

   return true;
}

bool StochPostsolver::postsolveRedundantSide(DistributedVariables& original_vars, int reduction_idx) const {
   assert(reductions.at(reduction_idx) == REDUNDANT_SIDE);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [lhs, rhs] = get_double_values<2>(reduction_idx);
   const auto [is_upper_side] = get_int_values<1>(reduction_idx);

   assert(row.is_inequality());

   if (is_upper_side) {
      assert(getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) == 0);
      double value_row = lhs + getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row);

      assert(PIPSisLTFeas(value_row, rhs));
      getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = rhs - value_row;
   } else {
      assert(getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) == 0);
      double value_row = rhs - getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row);

      assert(PIPSisLTFeas(lhs, value_row));
      getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = value_row - lhs;
   }

   return true;
}

/** Postsolve a redundant row.
 * Set its dual zero and compute the slacks.
 * For linking rows:
 *   - all processes should have removed all linking rows in the same order
 *       -> assert in place to check this
 *   - the current activity needs to be synchronized for slack computation
 *
 * TODO: this could be optimized (should it prove too slow). All linking rows will removed after each other.
 * We could compute partial activities and allreduce them at the end.
 */
bool StochPostsolver::postsolveRedundantRow(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == REDUNDANT_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [lhs, rhs] = get_double_values<2>(reduction_idx);
   const auto [index_stored_row, iclow, icupp] = get_int_values<3>(reduction_idx);

   /* redundant linking rows have to lie on the stack in the same order for each process */
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert(!row.is_empty());
   assert(iclow + icupp >= 1);

   const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, row.node(), index_stored_row, row.is_linking_row());

   /* primal values */
   auto& x_vec = dynamic_cast<DistributedVector<double>&>(*original_vars.primals);
   const double value_row = row_storage.multRowTimesVec(stored_row, x_vec);

   markRowAdded(row);

   if (row.is_equality()) {
      assert(PIPSisEQ(lhs, rhs));
      if (!PIPSisEQ(value_row, rhs, postsolve_tol))
         PIPSdebugMessage(
               "Postsolve Warning: when reintroducing a redundant equality row it did not meet its rhs with feastol: %f != %f\n",
               value_row,
               rhs);
      assert(PIPSisEQ(value_row, rhs, postsolve_tol * 10));

      /* set dual multiplier to zero and mark row as added */
      getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) = 0.0;
   } else {
      /* set dual multipliers to zero and mark row as added */
      /* dual of row is zero */
      getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row) = 0.0;
      getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row) = 0.0;
      getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row) = 0.0;
      getSimpleVecFromRowStochVec(*original_vars.slacks, row) = value_row;

      if (iclow == 1) {
         if (!PIPSisLEFeas(lhs, value_row))
            PIPSdebugMessage(
                  "Postsolve Warning: when reintroducing a redundant inequality row it did not meet its lhs with feastol: %f > %f",
                  lhs,
                  value_row);
         assert(PIPSisLE(lhs, value_row, postsolve_tol));
      }

      if (icupp == 1) {
         if (!PIPSisLEFeas(value_row, rhs))
            PIPSdebugMessage(
                  "Postsolve Warning: when reintroducing a redundant inequality row it did not meet its rhs with feastol: %f > %f",
                  value_row, rhs);
         assert(PIPSisLE(value_row, rhs, postsolve_tol));
      }

      /* set correct slacks */
      if (iclow == 1)
         getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = value_row - lhs;
      else
         getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = 0;

      if (icupp == 1)
         getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = rhs - value_row;
      else
         getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = 0;

      assert(complementarySlackRowMet(original_vars, row, postsolve_tol));
   }


   return true;
}

/** Postsolve operation for notify_forcing row.
 *
 * When reintroducing a forcing row, we are lifting bound restrictions on columns with potentially non-zero dual values. The forcing row needs
 * to compensate for this. All columns in the row are, depending on the forcing direction and their coefficient, either at their upper or at their
 * lower bound, so the column bound duals are zero.
 * We also know that the given forcing row is tight, and its dual can be changed. Thus, we increase its dual so much, that every column it contains
 * has a zero dual value in its non-tight column direction (we will overcompensate for some columns as we need to compenate the max dual).
 */
bool StochPostsolver::postsolveForcingRow(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == FORCING_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [lhs, rhs] = get_double_values<2>(reduction_idx);
   const auto [index_stored_row, iclow, icupp, towards_max_activity] = get_int_values<4>(reduction_idx);

   assert(!row.is_empty());
   assert(!was_removed(row));
   /* A forcing linking row must be removed and added at the same time by all MPI processes. */
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert(iclow + icupp >= 1);

   const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, row.node(), index_stored_row, row.is_linking_row());

   /* Determine the row's dual; it is set to the maximum column dual in non-forcing direction divided by the column's coefficient. */
   auto& gamma = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
   auto& phi = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);
   double row_dual = row_storage.get_forcing_row_dual(stored_row, gamma, &(*gamma_changes), phi, &(*phi_changes), towards_max_activity);

   if (!towards_max_activity)
      row_dual = -row_dual;

   if (row.node() == -1)
      row_storage.axpyAtRowPosNeg(1.0, &phi, nullptr, &gamma, nullptr, row_dual, stored_row);
   else
   {
      row_storage.axpyAtRowPosNeg(1.0, &phi, &(*phi_changes), &gamma, &(*gamma_changes), row_dual, stored_row);
      outdated_linking_vars = true;
   }

   /* primal values */
   auto& x_vec = dynamic_cast<DistributedVector<double>&>(*original_vars.primals);
   const double value_row = row_storage.multRowTimesVec(stored_row, x_vec);

   if (row.is_equality()) {
      assert(PIPSisEQ(lhs, rhs));
      if (!PIPSisEQ(value_row, rhs, postsolve_tol))
         PIPSdebugMessage(
               "Postsolve Warning: when reintroducing a redundant equality row it did not meet its rhs with feastol: %f != %f",
               value_row,
               rhs);
      assert(PIPSisEQ(value_row, rhs, postsolve_tol * 10));

      /* set dual multiplier to zero and mark row as added */
      getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) = row_dual;
   } else {
      /* set dual multipliers to zero and mark row as added */
      double& z = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row);
      double& lambda = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row);
      double& pi = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row);

      assert(z == 0.0);
      addIneqRowDual(z, lambda, pi, row_dual);

      getSimpleVecFromRowStochVec(*original_vars.slacks, row) = value_row;

      if (towards_max_activity)
         assert(PIPSisEQ(value_row, lhs, postsolve_tol * 10));
      else
         assert(PIPSisEQ(value_row, rhs, postsolve_tol * 10));

      if (iclow == 1) {
         if (!PIPSisLEFeas(lhs, value_row))
            PIPSdebugMessage(
                  "Postsolve Warning: when reintroducing a redundant inequality row it did not meet its lhs with feastol: %f > %f",
                  lhs,
                  value_row);
         assert(PIPSisLE(lhs, value_row, postsolve_tol));
      }

      if (icupp == 1) {
         if (!PIPSisLEFeas(value_row, rhs))
            PIPSdebugMessage(
                  "Postsolve Warning: when reintroducing a redundant inequality row it did not meet its rhs with feastol: %f > %f",
                  value_row, rhs);
         assert(PIPSisLE(value_row, rhs, postsolve_tol));
      }

      /* set correct slacks */
      if (iclow == 1)
         getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = value_row - lhs;
      else
         getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = 0.0;

      if (icupp == 1)
         getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = rhs - value_row;
      else
         getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = 0.0;

      assert(complementarySlackRowMet(original_vars, row, postsolve_tol));
   }

   return true;
}

bool StochPostsolver::postsolveBoundsTightened(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == BOUNDS_TIGHTENED);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [old_bound, new_bound] = get_double_values<2>(reduction_idx);
   (void) new_bound;
   const auto [is_upper_bound, index_stored_row] = get_int_values<2>(reduction_idx);

   assert(!col.is_empty());
   assert_if_then(!row.is_empty(), !was_removed(row));
   assert(!was_removed(col));

   const bool at_root_node = row.is_empty() ? false : row.node() == -1 && col.is_linking_col();

#ifndef NDEBUG
   if (col.is_linking_col() && !at_root_node) {
      assert(PIPS_MPIisValueEqual(col.index()));
      const int my_tightening = row.is_empty() ? 0 : 1;
      assert(PIPS_MPIgetSum(my_tightening) == 1);
   }
#endif

   const double curr_x = getSimpleVecFromColStochVec(*original_vars.primals, col);

   if (is_upper_bound) {
      assert(PIPSisLT(new_bound, old_bound));
      assert(PIPSisLEFeas(curr_x, new_bound));
   } else {
      assert(PIPSisLT(old_bound, new_bound));
      assert(PIPSisLEFeas(new_bound, curr_x));
   }

   double& slack = is_upper_bound ? getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col)
      : getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col);
   double dual_bound = is_upper_bound ? getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col)
      : getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col);
   if (col.is_linking_col())
      dual_bound += is_upper_bound ? (*phi_changes)[col.index()] : (*gamma_changes)[col.index()];
   /* If the bound was tight all other variables in that row must have been at their respective upper
    * and lower bounds (depending on sings and orientation and upper/lower).
    * This fact will be used to adjust their duals which can be non-zero then since v/w were zero.
    * TODO : assert that
    */

   // TODO : reintroduce once scaling also scales termination criteria
   //   assert( PIPSisLEFeas(0.0, complementarity) );
   // assert( PIPSisLT( complementarity, feas_tol ) );
   const double old_complementarity = slack * dual_bound;

   /* adjust slack v/w */
   if (std::fabs(old_bound) == INF_POS)
      slack = 0.0;
   else {
      if (is_upper_bound) {
         assert(PIPSisLE(0, new_bound - curr_x));
         slack = old_bound - curr_x;
      } else {
         assert(PIPSisLE(0, curr_x - new_bound));
         slack = curr_x - old_bound;
      }
      assert(PIPSisLT(0.0, slack));

      /* if only adjusting the slack is sufficent and we do not need dual postsolve - return */
      if (PIPSisZeroFeas(dual_bound * slack))
         return true;
   }

   /* if this is a local linking variable and we did not do the adjustments we're done */
   if (row.is_empty())
      return true;

   /* do dual part of postsolve */

   /* adjust column bound dual so that complementary slackness is still as valid as before */
   const double diff_dual_bound = PIPSisZero(slack) ? -dual_bound : std::fabs(old_complementarity) / slack - dual_bound;
   assert(PIPSisLE(0.0, dual_bound + diff_dual_bound));
   assert(PIPSisLEFeas(slack * (dual_bound + diff_dual_bound), std::fabs(old_complementarity)));

   /* if the change will not introduce a big error into the reduced costs just apply it */
   if (std::fabs(diff_dual_bound) < postsolve_tol * 1e-1) {
      if (col.is_linking_col()) {
         double& dual = is_upper_bound ? (*phi_changes)[col.index()] : (*gamma_changes)[col.index()];
         if (std::fabs(old_bound) == INF_POS)
            dual = 0.0;
         else
            dual += diff_dual_bound;
      } else {
         double& dual = is_upper_bound ? getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col)
            : getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col);
         if (std::fabs(old_bound) == INF_POS)
            dual = 0.0;
         else
            dual += diff_dual_bound;
      }
      return true;
   }

   /* at this point we want to adjust the dual_bound by diff_dual_bound introducing an error in the reduced costs which we need to compensate */
   const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, row.node(), index_stored_row, row.is_linking_row());
   const double coeff = row_storage.get_coefficient(stored_row, col);

   /* set z/y of corresponding row such that c_i * delta_z // a_i * delta_y = +- diff_dual_bound */
   assert(!PIPSisZero(coeff));
   const double change_dual_row = is_upper_bound ? (diff_dual_bound / coeff) : (-diff_dual_bound / coeff);
   assert(PIPSisEQ(-coeff * change_dual_row, is_upper_bound ? -diff_dual_bound : diff_dual_bound));

   /* add -dz/dy * row to gamma/phi */
   /* store linking variable changes and allreduce them later except when using a row from D/B0 or D/Bl0 */
   auto& gamma = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
   auto& phi = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);

   /* linking rows not at root - so far we changed the slacks for the variable - missing is dual for the row and resulting corrections */
   if (!at_root_node && row.is_linking_row()) {
      if (row.is_equality()) {
         (*y_changes)[row.index()] += change_dual_row;
         outdated_equality_linking_rows = true;
      } else {
         (*z_changes)[row.index()] += change_dual_row;
         outdated_inequality_linking_rows = true;
      }
      return true;
   }

   if (distributed && !at_root_node) {
      row_storage.axpyAtRowPosNeg(1.0, &phi, &(*phi_changes), &gamma, &(*gamma_changes), change_dual_row, stored_row);
      outdated_linking_vars = true;
   } else
      row_storage.axpyAtRowPosNeg(1.0, &phi, nullptr, &gamma, nullptr, change_dual_row, stored_row);

   /* adjust the row dual */
   if (row.is_inequality()) {
      double& z = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row);
      double& lambda = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row);
      double& pi = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row);

      addIneqRowDual(z, lambda, pi, change_dual_row);
   } else
      getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) += change_dual_row;

   return true;
}

/** Reintroduce a fixed colum.
 *
 * Reintroduce the column, compute the column's slacks and update the column's duals (according to its reduced costs).
 * As we store the activity of inequalities explicitly, update the inequality slacks as well.
 *
 * For any non-linking columns, the slack updates need to be communicated, so we set outdated_inequality_linking_rows.
 * For linking columns, all processes compute the same updates to the slacks of linking inequality rows.AbstractMatrix
 *
 * @todo In theory, only columns which actually appear in linking inequality rows tritter the setting of outdated_inequality_linking_rows.
 */
bool StochPostsolver::postsolveFixedColumn(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == FIXED_COLUMN);

   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [old_lb, old_ub, value, obj_coeff] = get_double_values<4>(reduction_idx);
   const auto [index_stored_col] = get_int_values<1>(reduction_idx);

   assert(!col.is_empty());
   assert(was_removed(col));

   const COL_INDEX stored_col(col.node(), index_stored_col);

   /* mark entry as set and set x value to fixation */
   markColumnAdded(col);

   /* set x value */
   get_primal(original_vars, col) = value;

   /* set slacks for x' bounds */
   getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col) = (old_lb == INF_NEG) ? 0.0 : value - old_lb;
   getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col) = (old_ub == INF_POS) ? 0.0 : old_ub - value;

   /* set duals for bounds to satisfy reduced costs of reintroduced column times x */
   const double col_times_duals = col_storage.multColTimesVec(stored_col,
      dynamic_cast<const DistributedVector<double>&>(*original_vars.equality_duals),
      dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals));

   const double reduced_costs = obj_coeff - col_times_duals;

   /* adjust slacks in inequalities */
   /* add col * value to slacks */
   /* for linking rows we have to store the slack changes if they are not happening in the root node */
   if (col.is_linking_col())
      col_storage.axpyAtCol(1.0, nullptr, &dynamic_cast<DistributedVector<double>&>(*original_vars.slacks), nullptr,
         nullptr, value, stored_col);
   else {
      outdated_inequality_linking_rows = true;
      col_storage.axpyAtCol(1.0, nullptr, &dynamic_cast<DistributedVector<double>&>(*original_vars.slacks), nullptr,
         s_changes.get(), value, stored_col);
   }

   /* set duals of bounds of x */
   auto [gamma, phi] = get_varbound_duals(original_vars, col);
   gamma.get() = 0.0;
   phi.get() = 0.0;

   if (PIPSisLT(reduced_costs, 0.0))
      phi.get() = -reduced_costs;
   else if (PIPSisLT(0.0, reduced_costs))
      gamma.get() = reduced_costs;

   assert(PIPSisZeroFeas(reduced_costs - gamma + phi));

   return true;
}

/*
 * recover primal value
 * dual multiplies will be set to zero
 * compute slack variables
 * no special treatment for linking variables since all processes should fix them simultaneously and in the same order
 *    -> assert is in place to check this
 */
bool StochPostsolver::postsolveFixedEmptyColumn(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == FIXED_EMPTY_COLUMN);

   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [value, obj_coeff, xlow, xupp] = get_double_values<4>(reduction_idx);
   (void) get_int_values<0>(reduction_idx);

   assert(!col.is_empty());
   assert(was_removed(col));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   /* primal */
   /* mark entry as set and set x value to fixation */
   markColumnAdded(col);
   getSimpleVecFromColStochVec(*original_vars.primals, col) = value;

   assert(PIPSisLEFeas(xlow, value));
   assert(PIPSisLEFeas(value, xupp));

   /* dual */
   getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col) = 0.0;
   getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = 0.0;

   if (!PIPSisZero(obj_coeff)) {
      if (PIPSisLT(obj_coeff, 0.0)) {
         assert(xupp != INF_POS);
         assert(PIPSisEQ(value, xupp));
         getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = obj_coeff;
      } else if (PIPSisLT(0.0, obj_coeff)) {
         assert(xlow != INF_NEG);
         assert(PIPSisEQ(value, xlow));
         getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col) = obj_coeff;
      }
   }

   if (xlow != INF_NEG)
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col) = value - xlow;
   else
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col) = 0.0;

   if (xupp != INF_POS)
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col) = xupp - value;
   else
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col) = 0.0;

   assert(complementarySlackVariablesMet(original_vars, col, postsolve_tol));

   return true;
}

bool StochPostsolver::postsolveFixedColumnSingletonFromInequality(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == FIXED_COLUMN_SINGLETON_FROM_INEQUALITY);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [value, dead, xlow_old, xupp_old] = get_double_values<4>(reduction_idx);
   (void) get_int_values<0>(reduction_idx);
   // TODO : remove dead

   assert(!row.is_empty());
   assert(row.is_inequality());
   assert(!col.is_empty());
   assert(!was_removed(col));

   const bool local_linking_col = col.is_linking_col() && row.node() != -1;

   /* set x value - bound is tight - compute slacks of x - set duals to zero */
   assert(PIPSisEQ(getSimpleVecFromColStochVec(*original_vars.primals, col), value));

   /* set slacks for x bounds */
   assert(PIPSisLE(value, xupp_old) || xupp_old == INF_POS);
   assert(PIPSisLE(xlow_old, value) || xlow_old == INF_NEG);

   double& v = local_linking_col ? (*v_changes)[col.index()] : getSimpleVecFromColStochVec(
      *original_vars.primal_lower_bound_gap, col);
   double& w = local_linking_col ? (*w_changes)[col.index()] : getSimpleVecFromColStochVec(
      *original_vars.primal_upper_bound_gap, col);

   assert(PIPSisZeroFeas(v) && PIPSisZeroFeas(w));
   v = (xlow_old == INF_NEG) ? 0 : value - xlow_old;
   w = (xupp_old == INF_POS) ? 0 : xupp_old - value;

   /* one of the bounds has to stay active */
   assert(PIPSisZero(v) || PIPSisZero(w));

   /* if a bound is no longer tight we do not have to adjust the respective duals since these should be zero anyway */
   assert_if_then (!PIPSisZero(v), PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col)));
   assert_if_then (!PIPSisZero(w), PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col)));
   assert(complementarySlackVariablesMet(original_vars, col, postsolve_tol));

   return true;
}

bool StochPostsolver::postsolveSingletonEqualityRow(DistributedVariables& original_vars, int reduction_idx) const {
   assert(reductions.at(reduction_idx) == SINGLETON_EQUALITY_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [xlow_old, xupp_old, dead1, dead2, coeff] = get_double_values<5>(reduction_idx);
   (void) get_int_values<0>(reduction_idx);
   // TODO remove dead

   assert(!PIPSisZero(coeff) || coeff == NAN);

   const double curr_x = getSimpleVecFromColStochVec(*original_vars.primals, col);
   double& slack_lower = getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col);
   double& slack_upper = getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col);

   double& dual_lower = getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col);
   double& dual_upper = getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col);

   double error_in_reduced_costs = 0.0;
   /* adjust the slacks */
   /* adjust duals in reduced costs and compensate the error with the dual of the newly introduced row */

   /* upper bound */
   if (xupp_old == INF_POS) {
      slack_upper = 0.0;
      error_in_reduced_costs -= dual_upper;
      dual_upper = 0.0;
   } else {
      slack_upper = xupp_old - curr_x;
      assert(PIPSisLE(0.0, slack_upper));
      assert(std::fabs(slack_upper) != INF_POS);

      if (!PIPSisZero(slack_upper * dual_upper, postsolve_tol)) {
         error_in_reduced_costs -= dual_upper;
         dual_upper = 0.0;
      }
   }

   /* lower bound */
   if (xlow_old == INF_NEG) {
      slack_lower = 0.0;
      error_in_reduced_costs += dual_lower;
      dual_lower = 0.0;
   } else {
      slack_lower = curr_x - xlow_old;
      assert(PIPSisLE(0.0, slack_lower));
      assert(std::fabs(slack_lower) != INF_POS);

      if (!PIPSisZero(slack_lower * dual_lower, postsolve_tol)) {
         error_in_reduced_costs += dual_lower;
         dual_lower = 0.0;
      }
   }

   assert(PIPSisZero(slack_lower * dual_lower, postsolve_tol));
   assert(PIPSisZero(slack_upper * dual_upper, postsolve_tol));

   /* adjust duals of bounds so that complementary slackness is still met - iff we are the process that has the row to adjust on it */
   if (!row.is_empty()) {
      if (!PIPSisZero(error_in_reduced_costs)) {
         double& dual_singelton_row = getSimpleVecFromRowStochVec(*original_vars.equality_duals, row);
         assert(coeff != NAN);
         /* we use the coeff * dual_singleton_row to balance the error in the reduced costs */
         const double diff_dual_row = error_in_reduced_costs / coeff;
         dual_singelton_row += diff_dual_row;
         assert(PIPSisEQ(diff_dual_row * coeff, error_in_reduced_costs));
      }
   }
   return true;
}

bool StochPostsolver::postsolveSingletonInequalityRow(DistributedVariables& original_vars, int reduction_idx) const {
   assert(reductions.at(reduction_idx) == SINGLETON_INEQUALITY_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [xlow_old, xupp_old, xlow_new, xupp_new, coeff] = get_double_values<5>(reduction_idx);
   (void) get_int_values<0>(reduction_idx);

   assert_if_then(!row.is_empty(), (row.system_type() == SystemType::INEQUALITY_SYSTEM) && !was_removed(row));
   assert(!was_removed(col));
   assert(!PIPSisZero(coeff) || coeff == NAN);
   assert(xlow_new == INF_NEG || xupp_new == INF_POS);
   assert(xlow_new != INF_NEG || xupp_new != INF_POS);

   bool lower_bound_changed = (xlow_new != INF_NEG);

   const double curr_x = getSimpleVecFromColStochVec(*original_vars.primals, col);
   double& slack = lower_bound_changed ? getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col)
      : getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col);
   double& dual_bound = lower_bound_changed ? getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual,
      col) : getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual,
      col);

   const double old_bound = lower_bound_changed ? xlow_old : xupp_old;
#ifndef NDEBUG
   const double new_bound = lower_bound_changed ? xlow_new : xupp_new; // TODO : remove
   assert_if_then_else(lower_bound_changed, PIPSisLT(old_bound, new_bound), PIPSisLT(new_bound, old_bound));
#endif

   double error_in_reduced_costs = 0.0;
   /* adjust bounds slacks and duals so that complementarity condition stays valid*/
   if (std::fabs(old_bound) == INF_POS) {
      slack = 0.0;

      error_in_reduced_costs += lower_bound_changed ? dual_bound : -dual_bound;
      dual_bound = 0.0;
   } else {
      slack = std::fabs(old_bound - curr_x);
      assert(PIPSisLT(0.0, slack));
      assert(std::fabs(slack) != INF_POS);

      if (!PIPSisZero(slack * dual_bound, postsolve_tol)) {
         error_in_reduced_costs += lower_bound_changed ? dual_bound : -dual_bound;
         dual_bound = 0.0;
      }
   }
   assert(PIPSisZero(dual_bound * slack, postsolve_tol));

   /* if we are the corresponding process owning the row and we have an error in the reduced costs */
   if (!row.is_empty()) {
      /* correct optimality conditions and reduced costs */
      if (!PIPSisZero(error_in_reduced_costs)) {
         double& dual_singelton_row = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row);
         assert(PIPSisZero(dual_singelton_row));
         assert(PIPSisZero(getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row)));
         assert(PIPSisZero(getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row)));

         /* we use the coeff * dual_singleton_row to balance the error in the reduced costs */
         const double diff_dual_row = error_in_reduced_costs / coeff;
         dual_singelton_row += diff_dual_row;

         getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row) = std::max(0.0,
            dual_singelton_row);
         getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row) = -std::min(0.0,
            dual_singelton_row);

         assert(PIPSisEQ(diff_dual_row * coeff, error_in_reduced_costs, postsolve_tol));
      }
   }
   return true;
}

bool StochPostsolver::postsolveFreeColumnSingletonEquality(DistributedVariables& original_vars, int reduction_idx) {
   /* row can be an equality row but then it must have clow == cupp */
   assert(reductions.at(reduction_idx) == FREE_COLUMN_SINGLETON_EQUALITY);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [rhs, obj_coeff, col_coeff, xlow, xupp] = get_double_values<5>(reduction_idx);
   const auto [stored_row_idx] = get_int_values<1>(reduction_idx);

   assert(!row.is_empty());
   assert_if_then (!row.is_linking_row(), !col.is_empty());
   assert_if_then (col.is_empty(), row.is_linking_row());

   const ROW_INDEX stored_row(row.system_type(), row.node(), stored_row_idx, row.is_linking_row());

   assert(!PIPSisZero(col_coeff));
   assert(was_removed(row));

   /* assert that linking columns and rows are done by all processes simultaneously */
   assert_if_then (!col.is_empty() && col.is_linking_col() && row.node() == -1, PIPS_MPIisValueEqual(col.index()));
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));

   /* reintroduce row on all processes */
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*padding_origrow_equality, row) = 1;
   else
      getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) = 1;

   const double dual_value_row = obj_coeff / col_coeff;

   assert_if_then (row.is_linking_row(), PIPS_MPIisValueEqual(dual_value_row));

   /* set duals of row depending on equality/inequality row */
   if (row.is_equality()) {
      getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) = dual_value_row;
      assert(PIPSisZero(obj_coeff - getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) * col_coeff));
   } else {
      /* cupp == clow so slacks must be zero close to zero */
      getSimpleVecFromRowStochVec(*original_vars.slacks, row) = 0.0;
      getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = 0.0;
      getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = 0.0;

      /* set dual */
      getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row) = dual_value_row;
      if (PIPSisLT(0.0, dual_value_row))
         getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row) = dual_value_row;
      else
         getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row) = -dual_value_row;
   }

   /* synchronize value of row for x_val */
   const double value_row = row_storage.multRowTimesVec(stored_row,
      dynamic_cast<const DistributedVector<double>&>(*original_vars.primals));
   assert_if_then(!col.is_empty(), PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primals, col)));
   assert(std::abs(value_row) != INF_POS);

   /* reintroduce the removed column on process owning column */
   if (!col.is_empty()) {
      const bool local_col_change = col.is_linking_col() && row.node() != -1;

      assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primals, col)));
      if (local_col_change)
         outdated_linking_vars = true;
      double& x_val = local_col_change ? (*x_changes)[col.index()] : getSimpleVecFromColStochVec(
         *original_vars.primals, col);

      /* mark column as set */
      getSimpleVecFromColStochVec(*padding_origcol, col) = 1;

      /* recover primal value */
      x_val = (rhs - value_row) / col_coeff;
      assert(PIPSisZeroFeas(x_val * col_coeff + value_row - rhs));

      /* compute slacks and set duals for bounds to zero */
      double& slack_lower = local_col_change ? (*v_changes)[col.index()] : getSimpleVecFromColStochVec(
         *original_vars.primal_lower_bound_gap, col);
      double& slack_upper = local_col_change ? (*w_changes)[col.index()] : getSimpleVecFromColStochVec(
         *original_vars.primal_upper_bound_gap, col);

      if (xlow == INF_NEG)
         slack_lower = 0.0;
      else {
         assert(PIPSisLE(xlow, x_val));
         slack_lower = x_val - xlow;
      }

      if (xupp == INF_POS)
         slack_upper = 0.0;
      else {
         assert(PIPSisLE(x_val, xupp));
         slack_upper = xupp - x_val;
      }

      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col) = 0.0;
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = 0.0;
   }

   return true;
}

bool StochPostsolver::postsolveNearlyParallelRowSubstitution(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == NEARLY_PARALLEL_ROW_SUBSTITUTION);

   /* col2 was substituted by col1 via col2 = t * col1 + d */
   /* row1 = parallel_factor * row2 */

   const auto [row1, row2] = get_row_index_values<2>(reduction_idx);
   const auto [col1, col2] = get_col_index_values<2>(reduction_idx);
   const auto [scalar, translation, obj_col1, obj_col2, xlow_col2, xupp_col2, coeff_col1, coeff_col2, parallel_factor] = get_double_values<9>(reduction_idx);
   (void) (coeff_col1);

   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.node() == row2.node());
   assert((row1.is_equality() && row2.is_equality()) || (row1.is_inequality() && row2.is_inequality()));
   assert(!col2.is_empty());
   assert_if_then(row1.is_inequality(), !col1.is_empty());
   assert_if_then (!col1.is_empty(), !was_removed(col1));
   assert(!was_removed(col2));
   assert(!was_removed(row1));
   assert(!was_removed(row2));
   assert(!PIPSisZero(coeff_col2));
   assert_if_then(row2.is_inequality(), !PIPSisZero(coeff_col1) && PIPSisLT(0.0, coeff_col1 * coeff_col2) && PIPSisZero(translation));

   const bool local_linking_col1 = !col1.is_empty() ? (col1.is_linking_col() && row1.node() != -1) : false;
   const bool local_linking_col2 = col2.is_linking_col() && row2.node() != -1;

   const double val_col1 = !col1.is_empty() ? getSimpleVecFromColStochVec(*original_vars.primals, col1) : 0.0;
   const double val_col2 = scalar * val_col1 + translation;

   /* primal postsolve */

   /* reintroduce the substituted column */
   if (local_linking_col2) {
      (*x_changes)[col2.index()] += val_col2 - getSimpleVecFromColStochVec(*original_vars.primals, col2);
      outdated_linking_vars = true;
   } else
      getSimpleVecFromColStochVec(*original_vars.primals, col2) = val_col2;

   assert(PIPSisLEFeas(xlow_col2, val_col2));
   assert(PIPSisLEFeas(val_col2, xupp_col2));

   assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col2)));
   assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col2)));
   /* slacks for bounds */
   /* bound duals to zero */
   if (local_linking_col2) {
      (*v_changes)[col2.index()] += (xlow_col2 == INF_NEG) ? -getSimpleVecFromColStochVec(
         *original_vars.primal_lower_bound_gap, col2) : (*x_changes)[col2.index()];
      (*w_changes)[col2.index()] -= (xupp_col2 == INF_POS) ? getSimpleVecFromColStochVec(
         *original_vars.primal_upper_bound_gap, col2) : (*x_changes)[col2.index()];
      outdated_linking_vars = true;
   } else {
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col2) = (xlow_col2 == INF_NEG) ? 0 : val_col2 -
         xlow_col2;
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col2) = (xupp_col2 == INF_POS) ? 0 :
         xupp_col2 - val_col2;
   }

   /* dual postsolve substitution */

   /* the substitution itself needs a shift of the row duals to compensate the objective vector change or, if the row was not tight (so only for inequalities)
    * a shift of the column duals
    */

   /* postsolve two equalities */
   if (row1.is_equality()) {
      double& dual_row1 = getSimpleVecFromRowStochVec(*original_vars.equality_duals, row1);
      double& dual_row2 = getSimpleVecFromRowStochVec(*original_vars.equality_duals, row2);

      assert(PIPSisZero(dual_row2));

      /* compensate objective vector change with row2 and row1 */
      dual_row2 = obj_col2 / coeff_col2;
      dual_row1 -= (dual_row2 / parallel_factor);

      assert(PIPSisZero(obj_col2 - coeff_col2 * dual_row2));
   }
      /* postsolve two inequalities */
   else {
      /* objective coefficients had the same sign */
      assert(row1.is_inequality());
      assert(row2.is_inequality());
      assert(!PIPSisZero(parallel_factor));
      assert(!PIPSisZero(coeff_col2));
      assert(PIPSisEQ(scalar, coeff_col1 / (parallel_factor * coeff_col2)));
      assert(PIPSisLE(0.0, scalar));

      /* if the bounds were tight we have to shift their duals - else we have to shift the row duals */
      const double change_objective_row1 = obj_col2 * scalar;

      assert(!PIPSisZero(obj_col1 + change_objective_row1));

      /* scale row 1 by factor_row1 */
      const double factor_row1 = obj_col1 / (obj_col1 + change_objective_row1);

      /* shift duals from row1 to row2 */
      double& z_row1 = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row1);
      double& lambda_row1 = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row1);
      double& pi_row1 = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row1);

      double& z_row2 = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row2);
      double& lambda_row2 = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row2);
      double& pi_row2 = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row2);

      assert(PIPSisZero(z_row2));
      assert(PIPSisZero(pi_row2));
      assert(PIPSisZero(lambda_row2));

      /* bound duals */
      double& gamma_row1 = getSimpleVecFromRowStochVec(*original_vars.primal_lower_bound_gap_dual, row1);
      double& phi_row1 = getSimpleVecFromRowStochVec(*original_vars.primal_upper_bound_gap_dual, row1);

      double& gamma_row2 = getSimpleVecFromRowStochVec(*original_vars.primal_lower_bound_gap_dual, row2);
      double& phi_row2 = getSimpleVecFromRowStochVec(*original_vars.primal_upper_bound_gap_dual, row2);

#ifndef NDEBUG
      assert(PIPSisZero(gamma_row2));
      assert(PIPSisZero(phi_row2));
      assert(PIPSisZero(z_row1 - lambda_row1 + pi_row1, postsolve_tol));
      assert(PIPSisZero(z_row2 - lambda_row2 + pi_row2, postsolve_tol));

      assert(PIPSisZero((obj_col1 + scalar * obj_col2) - coeff_col1 * z_row1 - gamma_row1 + phi_row1, postsolve_tol));
      const double gamma_row1_old = gamma_row1;
      const double phi_row1_old = phi_row1;
#endif

      /* z = lambda - pi */
      const double delta_z_row1 = (factor_row1 - 1) * z_row1;
      const double delta_z_row2 = -parallel_factor * delta_z_row1;
      const double row2_bound_duals = obj_col2 - coeff_col2 * delta_z_row2;

      assert(PIPSisZero(delta_z_row1 + delta_z_row2 / parallel_factor, postsolve_tol));

      addIneqRowDual(z_row2, lambda_row2, pi_row2, delta_z_row2);
      addIneqRowDual(z_row1, lambda_row1, pi_row1, delta_z_row1);

      /* row1 bound duals */
      if (local_linking_col2) {
         const int col2_idx = col2.index();
         (*gamma_changes)[col2_idx] = std::max(0.0, row2_bound_duals);
         (*phi_changes)[col2_idx] = std::min(0.0, row2_bound_duals);
         outdated_linking_vars = true;

         assert(PIPSisZero(obj_col2 - coeff_col2 * z_row2 - (gamma_row2 + (*gamma_changes)[col2_idx]) +
               (phi_row2 + (*phi_changes)[col2_idx]),
            postsolve_tol));
      } else {
         gamma_row2 = std::max(0.0, row2_bound_duals);
         phi_row2 = std::min(0.0, row2_bound_duals);

         assert(PIPSisZero(obj_col2 - coeff_col2 * z_row2 - gamma_row2 + phi_row2, postsolve_tol));
      }

      if (local_linking_col1) {
         const int col1_idx = col1.index();
         (*gamma_changes)[col1_idx] = (factor_row1 - 1) * gamma_row1;
         (*phi_changes)[col1_idx] = (factor_row1 - 1) * phi_row1;
         outdated_linking_vars = true;

         assert(PIPSisZero(obj_col1 - coeff_col1 * z_row1 - (gamma_row1 + (*gamma_changes)[col1_idx]) +
               (phi_row1 + (*phi_changes)[col1_idx]),
            postsolve_tol));
      } else {
         gamma_row1 *= factor_row1;
         phi_row1 *= factor_row1;

         assert(PIPSisZero(obj_col1 - coeff_col1 * z_row1 - gamma_row1 + phi_row1, postsolve_tol));
      }

      assert(PIPSisZero(obj_col1 - coeff_col1 * z_row1 - gamma_row1_old * factor_row1 + phi_row1_old * factor_row1,
         postsolve_tol));
      assert(PIPSisZero(obj_col2 - coeff_col2 * z_row2 - row2_bound_duals, postsolve_tol));

      assert(complementarySlackVariablesMet(original_vars, col1, postsolve_tol));
      assert(complementarySlackVariablesMet(original_vars, col2, postsolve_tol));
      assert(complementarySlackRowMet(original_vars, row1, postsolve_tol));
      assert(complementarySlackRowMet(original_vars, row2, postsolve_tol));
   }
   return true;
}

bool
StochPostsolver::postsolveNearlyParallelRowBoundsTightened(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == NEARLY_PARALLEL_ROW_BOUNDS_TIGHTENED);

   /* col2 was substituted by col1 via col2 = t * col1 + d */
   /* dual postsolve implied bounds */
   const auto [row1, row2] = get_row_index_values<2>(reduction_idx);
   const auto [col1, col2] = get_col_index_values<2>(reduction_idx);
   const auto [xlow_col1, xupp_col1, xlow_col2, xupp_col2, coeff_col1, coeff_col2, scalar, translation, parallel_factor, rhs, clow, cupp] =
      get_double_values<12>(reduction_idx);
   (void) get_int_values<0>(reduction_idx);

   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(!col1.is_empty());
   assert_if_then (!col2.is_empty(), row1.is_equality() && row2.is_equality());

   const bool local_linking_col1 = col1.is_linking_col() && row1.node() != -1;
   const bool local_linking_col2 = !col2.is_empty() ? (col2.is_linking_col() && row2.node() != -1) : false;

   assert(!PIPSisZero(scalar));
#ifndef NDEBUG
   const double val_col1 = getSimpleVecFromColStochVec(*original_vars.primals, col1);
#endif

   /* if the variable bound of col1 was actually implied via col2 we have to shift it's dual multipliers over via also adjusting the dual of row1 */
   assert(PIPSisLE(xlow_col1, val_col1, postsolve_tol));
   assert(PIPSisLE(val_col1, xupp_col1, postsolve_tol));

   double xlow_implied = INF_NEG;
   double xupp_implied = INF_POS;

   /* if two nearly parallel equality rows get - get implied bounds */
   if (!col2.is_empty()) {
      assert(xlow_col2 != INF_NEG || xupp_col2 != INF_POS);

      if (PIPSisLT(0.0, scalar)) {
         if (xlow_col2 != INF_NEG)
            xlow_implied = std::max(xlow_col1, (xlow_col2 - translation) / scalar);
         else
            xlow_implied = xlow_col1;

         if (xupp_col2 != INF_POS)
            xupp_implied = std::min(xupp_col1, (xupp_col2 - translation) / scalar);
         else
            xupp_implied = xupp_col1;
      } else {
         if (xlow_col2 != INF_NEG)
            xupp_implied = std::min(xupp_col1, (xlow_col2 - translation) / scalar);
         else
            xupp_implied = xupp_col1;

         if (xupp_col2 != INF_POS)
            xlow_implied = std::max(xlow_col1, (xupp_col2 - translation) / scalar);
         else
            xlow_implied = xlow_col1;
      }
   } else {
      // TODO : check when example exists
      assert(clow != INF_NEG || cupp != INF_POS);
      assert(!PIPSisZero(coeff_col1));
      assert(!PIPSisZero(parallel_factor * coeff_col1));

      const double faq = parallel_factor * coeff_col1;

      assert(!PIPSisZero(faq));
      if (PIPSisLT(0.0, faq)) {
         if (cupp != INF_POS)
            xlow_implied = std::max(xlow_col1, (rhs - parallel_factor * cupp) / coeff_col1);
         else
            xlow_implied = xlow_col1;

         if (clow != INF_NEG)
            xupp_implied = std::min(xupp_col1, (rhs - parallel_factor * clow) / coeff_col1);
         else
            xupp_implied = xupp_col1;
      }

      if (PIPSisLT(faq, 0.0)) {
         if (cupp != INF_POS)
            xupp_implied = std::min(xupp_col1, (rhs - parallel_factor * cupp) / coeff_col1);
         else
            xupp_implied = xupp_col1;

         if (clow != INF_NEG)
            xlow_implied = std::max(xlow_col1, (rhs - parallel_factor * clow) / coeff_col1);
         else
            xlow_implied = xlow_col1;
      }
   }

   assert(xlow_implied != INF_NEG || xupp_implied != INF_POS);
   assert(PIPSisLE(xlow_col1, xlow_implied, postsolve_tol));
   assert(PIPSisLE(xupp_implied, xupp_col1, postsolve_tol));

#ifndef NDEBUG
   const double old_slack_lower = getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col1);
   const double old_slack_upper = getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col1);
#endif

   assert(complementarySlackVariablesMet(original_vars, col1, postsolve_tol));
   assert_if_then(!col2.is_empty(), complementarySlackVariablesMet(original_vars, col2, postsolve_tol));

   /* lower bound was implied by substituted column + it's row */
   if (PIPSisLT(xlow_col1, xlow_implied)) {
      assert(PIPSisLT(xlow_col1, val_col1));

      if (local_linking_col1)
         outdated_linking_vars = true;

      const double gamma_col1_old = local_linking_col1 ?
         getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col1) +
            (*gamma_changes)[col1.index()]
         : getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col1);
      const double v_col1_old = local_linking_col1 ?
         getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col1) + (*v_changes)[col1.index()]
         : getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col1);
      double& gamma_col1 = local_linking_col1 ? (*gamma_changes)[col1.index()] : getSimpleVecFromColStochVec(
         *original_vars.primal_lower_bound_gap_dual, col1);
      double& v_col1 = local_linking_col1 ? (*v_changes)[col1.index()] : getSimpleVecFromColStochVec(
         *original_vars.primal_lower_bound_gap, col1);

      /* reset bounds and adjust slacks */
      if (xlow_col1 != INF_NEG)
         v_col1 += xlow_implied - xlow_col1;
      else
         v_col1 -= v_col1_old;

      /* shift the dual of col1 to col2 */
      if (!PIPSisZero(gamma_col1_old)) {
         /* set the dual of col1 to zero, compensate for the error made with the dual of row1, compensate that error with the dual of col2
          * and finally compensate the error in col2's row of the reduced costs with col2's dual
          */

         /* dual to zero and compensate error */
         const double dual_shift_row1 = gamma_col1_old / coeff_col1;
         assert(PIPSisEQ(coeff_col1 * dual_shift_row1, gamma_col1_old));
         gamma_col1 -= gamma_col1_old;

         getSimpleVecFromRowStochVec(*original_vars.equality_duals, row1) += dual_shift_row1;

         /* compensate again and adjust dual of col2 */
         const double dual_shift_row2 = -dual_shift_row1 * parallel_factor;

         if (row2.is_equality())
            getSimpleVecFromRowStochVec(*original_vars.equality_duals, row2) += dual_shift_row2;
         else {
            double& z = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row2);
            double& lambda = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row2);
            double& pi = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row2);

            addIneqRowDual(z, lambda, pi, dual_shift_row2);
         }

         /* if we had two equality rows there was a singleton col in row2 an it's dual needs to be adjusted */
         if (!col2.is_empty()) {
            /* assert bounds of substituted variable are similarly tight */
            if (PIPSisLT(0.0, scalar))
               assert(PIPSisEQ(getSimpleVecFromColStochVec(*original_vars.primals, col2) - xlow_col2,
                  std::fabs(old_slack_lower * scalar), postsolve_tol));
            else
               assert(PIPSisEQ(xupp_col2 - getSimpleVecFromColStochVec(*original_vars.primals, col2),
                  std::fabs(old_slack_lower * scalar), postsolve_tol));

            const double dual_shift_col2 = -coeff_col2 * dual_shift_row2;
            PIPSisLT(0.0, scalar) ? assert(PIPSisLE(0.0, dual_shift_col2)) : assert(PIPSisLE(dual_shift_col2, 0.0));

            if (PIPSisLT(0.0, scalar)) {
               assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col2)));
               double& gamma = local_linking_col2 ? (*gamma_changes)[col2.index()] : getSimpleVecFromColStochVec(
                  *original_vars.primal_lower_bound_gap_dual, col2);

               gamma += std::fabs(dual_shift_col2);
            } else {
               assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col2)));
               double& phi = local_linking_col2 ? (*phi_changes)[col2.index()] : getSimpleVecFromColStochVec(
                  *original_vars.primal_upper_bound_gap_dual, col2);

               phi += std::fabs(dual_shift_col2);
            }
         }
      }
   }

   /* upper bound was implied by substituted column + it's row */
   if (PIPSisLT(xupp_implied, xupp_col1)) {
      assert(PIPSisLT(val_col1, xupp_col1));

      if (local_linking_col1)
         outdated_linking_vars = true;

      const double phi_col1_old = local_linking_col1 ?
         getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col1) + (*phi_changes)[col1.index()]
         : getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col1);
      const double w_col1_old = local_linking_col1 ?
         getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col1) + (*w_changes)[col1.index()]
         : getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col1);
      double& phi_col1 = local_linking_col1 ? (*phi_changes)[col1.index()] : getSimpleVecFromColStochVec(
         *original_vars.primal_upper_bound_gap_dual, col1);
      double& w_col1 = local_linking_col1 ? (*w_changes)[col1.index()] : getSimpleVecFromColStochVec(
         *original_vars.primal_upper_bound_gap, col1);

      /* reset bounds and adjust slacks */
      if (xupp_col1 != INF_POS)
         w_col1 += xupp_col1 - xupp_implied;
      else
         w_col1 -= w_col1_old;

      if (!PIPSisZero(phi_col1_old)) {
         /* set the dual of col1 to zero, compensate for the error made with the dual of row1, compensate that error with the dual of col2
          * and finally compensate the error in col2's row of the reduced costs with col2's dual
          */

         /* dual to zero and compensate error */
         const double dual_shift_row1 = -phi_col1_old / coeff_col1;
         assert(PIPSisEQ(coeff_col1 * dual_shift_row1, -phi_col1_old));
         phi_col1 -= phi_col1_old;

         getSimpleVecFromRowStochVec(*original_vars.equality_duals, row1) += dual_shift_row1;

         /* compensate again and adjust dual of col2 */
         const double dual_shift_row2 = -dual_shift_row1 * parallel_factor;

         if (row2.is_equality())
            getSimpleVecFromRowStochVec(*original_vars.equality_duals, row2) += dual_shift_row2;
         else {
            double& z = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row2);
            double& lambda = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row2);
            double& pi = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row2);

            addIneqRowDual(z, lambda, pi, dual_shift_row2);
         }

         if (!col2.is_empty()) {
            /* assert bounds of substituted variable are similarly tight */
            if (PIPSisLT(0.0, scalar))
               assert(PIPSisEQ(xupp_col2 - getSimpleVecFromColStochVec(*original_vars.primals, col2),
                  std::fabs(old_slack_upper * scalar), postsolve_tol));
            else
               assert(PIPSisEQ(getSimpleVecFromColStochVec(*original_vars.primals, col2) - xlow_col2,
                  std::fabs(old_slack_upper * scalar), postsolve_tol));

            const double dual_shift_col2 = -coeff_col2 * dual_shift_row2;
            /* -row^T * dual - gamma + phi */
            PIPSisLT(0.0, scalar) ? assert(PIPSisLE(dual_shift_col2, 0.0)) : assert(PIPSisLE(0.0, dual_shift_col2));

            if (PIPSisLT(0.0, scalar)) {
               assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col2)));
               double& phi = local_linking_col2 ? (*phi_changes)[col2.index()] : getSimpleVecFromColStochVec(
                  *original_vars.primal_upper_bound_gap_dual, col2);

               phi += std::fabs(dual_shift_col2);
            } else {
               assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col2)));
               double& gamma = local_linking_col2 ? (*gamma_changes)[col2.index()] : getSimpleVecFromColStochVec(
                  *original_vars.primal_lower_bound_gap_dual, col2);

               gamma += std::fabs(dual_shift_col2);
            }
         }
      }
   }

   assert_if_then(!col2.is_empty(), complementarySlackVariablesMet(original_vars, col2, postsolve_tol));

   return true;
}

bool
StochPostsolver::postsolveFreeColumnSingletonInequalityRow(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == FREE_COLUMN_SINGLETON_INEQUALITY_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [col] = get_col_index_values<1>(reduction_idx);
   const auto [rhs, coeff, xlow, xupp] = get_double_values<4>(reduction_idx);
   const auto [index_stored_row] = get_int_values<1>(reduction_idx);
   const ROW_INDEX row_stored(row.system_type(), row.node(), index_stored_row, row.is_linking_row());

   assert(row.is_inequality());
   assert_if_then(!col.is_empty(), !was_removed(col));
   assert(was_removed(row));
   markRowAdded(row);

   const double row_value = row_storage.multRowTimesVec(row_stored,
      dynamic_cast<const DistributedVector<double>&>(*original_vars.primals));

   /* duals of row and bounds are zero */
   getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row) = 0;
   getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row) = 0;
   getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row) = 0;

   if (!col.is_empty()) {
      const bool local_linking_col = col.is_linking_col() && row.node() != -1;
      if (local_linking_col)
         outdated_linking_vars = true;

      /* set x value such that row is satisfied */
      assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primals, col)));
      double& x_val = local_linking_col ? (*x_changes)[col.index()] : getSimpleVecFromColStochVec(
         *original_vars.primals, col);
      x_val = (rhs - row_value) / coeff;

      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col) = 0;
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = 0;

      if (xlow == INF_NEG)
         getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col) = 0;
      else {
         assert(PIPSisLE(xlow, x_val));
         if (local_linking_col)
            (*v_changes)[col.index()] = x_val - xlow;
         else
            getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col) = x_val - xlow;
      }

      if (xupp == INF_POS)
         getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col) = 0;
      else {
         assert(PIPSisLE(x_val, xupp));
         if (local_linking_col)
            (*w_changes)[col.index()] = xupp - x_val;
         else
            getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col) = xupp - x_val;
      }

      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col) = 0.0;
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = 0.0;

      const double row_slack = row_value + coeff * x_val;

      if (row.is_linking_row() && !col.is_linking_col()) {
#ifndef NDEBUG
         const double row_slack_recieve = PIPS_MPIgetSum(row_slack);
         assert(row_slack_recieve == row_slack);
#endif
         /* we just recomputed the slack */
         (*s_changes)[row.index()] = 0;
      }

      getSimpleVecFromRowStochVec(*original_vars.slacks, row) = row_slack;
   } else {
      assert(row.is_linking_row());

      const double row_slack = PIPS_MPIgetSum(0.0);
      getSimpleVecFromRowStochVec(*original_vars.slacks, row) = row_slack;

      /* we just recomputed the slack */
      (*s_changes)[row.index()] = 0;
   }

   /* compute slacks for bounds and row */
   /* slack for row is zero by construction */
   getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = 0;
   getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = 0;

   return true;
}


// reductions.push_back(ReductionType::DUAL_FIXED_COLUMN);
// float_values.push_back(xlow);
// float_values.push_back(xupp);
// float_values.push_back(objective);

// const int index_stored_col = storeColumn(col, eq_mat, ineq_mat);
// for( const auto& row : removed_rows )
// {
//    assert(!was_removed(row));
//    assert(row.is_inequality());

//    markRowRemoved(row);

//    const int index_stored_row = storeRow(row, ineq_mat);

//    row_indices.push_back(row);
//    int_values.push_back(index_stored_row);
//    float_values.push_back(getSimpleVecFromRowStochVec(clow, row));
//    float_values.push_back(getSimpleVecFromRowStochVec(cupp, row));
// }


bool StochPostsolver::postsolveDualFixedColumn(DistributedVariables& original_vars, int reduction_idx)
{
   assert(reductions.at(reduction_idx) == ReductionType::DUAL_FIXED_COLUMN);

   auto [xlow, xupp, objective] = get_double_values<3>(reduction_idx);
   auto [col] = get_col_index_values<1>(reduction_idx);
   auto [index_stored_col, fixed_to_upper_bound, n_rows_removed] = get_int_values<3>(reduction_idx);
   assert( !col.is_empty() );
   assert( was_removed(col) );

   std::vector<ROW_INDEX> rows_indices(n_rows_removed);
   std::vector<int> row_storage_indices(n_rows_removed);

   std::vector<double> row_lower_bounds(n_rows_removed);
   std::vector<double> row_upper_bounds(n_rows_removed);

   for( int i = 0; i < n_rows_removed; ++i )
   {
      rows_indices[i] = std::get<0>(get_row_index_values<1>(reduction_idx, i));
      row_storage_indices[i] = std::get<0>(get_int_values<1>(reduction_idx, 3 + i));
      row_lower_bounds[i] = std::get<0>(get_double_values<1>(reduction_idx, 3 + i * 2));
      row_upper_bounds[i] = std::get<0>(get_double_values<1>(reduction_idx, 3 + i * 2 + 1));
   }

   const bool has_xupp = xupp != INF_POS;
   const bool has_xlow = xlow != INF_NEG;

   assert_if_then_else( rows_indices.empty(), fixed_to_upper_bound ? has_xupp : has_xlow, fixed_to_upper_bound ? !has_xupp : !has_xlow );
   assert( xlow <= xupp );

   /* if column was fixed to its bound simply re-add it and set all duals to zero
    * if it had no bound we still add it but fix it to 1e20/-1e20 */
   auto& primal = get_primal(original_vars, col);
   primal = 0.0;

   for(int i = 0; i < n_rows_removed; ++i)
   {
      assert(!rows_indices[i].is_empty());
      assert(rows_indices[i].is_inequality());

      reintroduceInequality(original_vars, rows_indices[i], row_storage_indices[i], row_lower_bounds[i], row_upper_bounds[i]);
   }

   const double value = fixed_to_upper_bound ? xupp : xlow;
   reintroduceColumn(original_vars, col, index_stored_col, value, xlow, xupp, objective);
   return true;
}

bool
StochPostsolver::postsolveParallelRowsBoundsTightened(DistributedVariables& original_vars, int reduction_idx) const {
   assert(reductions.at(reduction_idx) == PARALLEL_ROWS_BOUNDS_TIGHTENED);

   const auto [row1, row2] = get_row_index_values<2>(reduction_idx);
   const auto [clow_old, cupp_old, clow_new, cupp_new, factor] = get_double_values<5>(reduction_idx);
   (void) get_int_values<0>(reduction_idx);

   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());
   assert(!PIPSisZero(factor));
   assert(!was_removed(row1));
   assert(!was_removed(row2));

   bool clow_tightened_by_row2 = PIPSisLT(clow_old, clow_new);
   bool cupp_tightened_by_row2 = PIPSisLT(cupp_new, cupp_old);
   if (clow_old == INF_NEG && clow_new != INF_NEG)
      assert(clow_tightened_by_row2);
   if (cupp_old == INF_POS && cupp_new != INF_POS)
      assert(cupp_tightened_by_row2);

   /* recompute duals and slack of both rows - if one bound was tight and thus the dual non-zero we shift it to the row originally implying the bound */
   double& z_row1 = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row1);
   double& lambda_row1 = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row1);
   double& pi_row1 = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row1);

   double& t_row1 = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row1);
   double& u_row1 = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row1);

   double& z_row2 = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row2);
   double& lambda_row2 = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row2);
   double& pi_row2 = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row2);

   assert(PIPSisZero(z_row2));
   assert(PIPSisZero(pi_row2));
   assert(PIPSisZero(lambda_row2));

   if (PIPSisLT(factor, 0.0))
      std::swap(lambda_row2, pi_row2);

   /* if a bound was implied by row2 we have to shift the dual multiplies over to the implying row */
   if (clow_tightened_by_row2) {
      assert(PIPSisLT(clow_old, clow_new));

      /* adjust slacks */
      if (clow_old == INF_NEG)
         t_row1 = 0.0;
      else
         t_row1 += clow_new - clow_old;

      /* clow is no longer tight on row1 but now on row2 - shift row1's multiplier to row2 */
      z_row1 -= lambda_row1;
      z_row2 += lambda_row1 * factor;

      lambda_row2 = lambda_row1 * factor;
      lambda_row1 = 0.0;
   }

   if (cupp_tightened_by_row2) {
      assert(PIPSisLT(cupp_new, cupp_old));

      /* adjust slacks */
      if (cupp_old == INF_POS)
         u_row1 = 0.0;
      else
         u_row1 += cupp_old - cupp_new;

      /* cupp is no longer tight on row1 but now on row2 - shift row1's multiplier to row2 */
      z_row1 += pi_row1;
      z_row2 -= pi_row1 * factor;

      pi_row2 = pi_row1 * factor;
      pi_row1 = 0.0;
   }

   /* check slacks - these might have increased by the parallelity factor */
   assert(complementarySlackRowMet(original_vars, row2, postsolve_tol * std::fabs(factor) * 10));
   assert(complementarySlackRowMet(original_vars, row1, postsolve_tol));
   return true;
}

bool StochPostsolver::reduce_linking_vars(DistributedVariables& original_vars)
{
   auto& linking_gamma = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual).first);
   auto& linking_phi = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual).first);

   PIPS_MPImaxArrayInPlace(linking_gamma.elements(), linking_gamma.length());
   PIPS_MPImaxArrayInPlace(linking_phi.elements(), linking_phi.length());

   return true;
}

/* sync linking variables - either the variables are not set everywhere or on some procs they are set to something non-zero while on others they are zero */
bool StochPostsolver::syncLinkingVarChanges(DistributedVariables& original_vars) {
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.primals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_lower_bound_gap).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_upper_bound_gap).isRootNodeInSync());
   assert(
      dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual).isRootNodeInSync());
   assert(
      dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual).isRootNodeInSync());

   PIPS_MPIgetLogicOrInPlace(outdated_linking_vars);

   if (!outdated_linking_vars || x_changes->length() == 0)
      return true;

   PIPS_MPIsumArrayInPlace(array_linking_var_changes);
   PIPS_MPImaxArrayInPlace(dynamic_cast<DenseVector<int>&>(*padding_origcol->first).elements(),
      padding_origcol->first->length());

   auto& linking_x = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primals).first);
   auto& linking_v = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap).first);
   auto& linking_w = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap).first);
   auto& linking_gamma = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual).first);
   auto& linking_phi = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual).first);

   for (int i = 0; i < linking_x.length(); ++i) {
      if (was_removed(COL_INDEX(-1, i)))
         continue;

      if (std::isnan(linking_x[i])) {
         linking_x[i] = (*x_changes)[i];
         linking_v[i] = (*v_changes)[i];
         linking_w[i] = (*w_changes)[i];
         linking_gamma[i] = (*gamma_changes)[i];
         linking_phi[i] = (*phi_changes)[i];
      } else {
         assert(!std::isnan(linking_v[i]));
         assert(!std::isnan(linking_w[i]));
         assert(!std::isnan(linking_gamma[i]));
         assert(!std::isnan(linking_phi[i]));

         linking_x[i] += (*x_changes)[i];
         linking_v[i] += (*v_changes)[i];
         linking_w[i] += (*w_changes)[i];
         linking_gamma[i] += (*gamma_changes)[i];
         linking_phi[i] += (*phi_changes)[i];
      }

      if (linking_gamma[i] > 0.0 && linking_phi[i] > 0.0)
      {
         const auto min_dual = std::min(linking_gamma[i], linking_phi[i]);
         linking_gamma[i] -= min_dual;
         linking_phi[i] -= min_dual;
      }
   }

   std::fill(array_linking_var_changes.begin(), array_linking_var_changes.end(), 0.0);
   outdated_linking_vars = false;

   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.primals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_lower_bound_gap).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_upper_bound_gap).isRootNodeInSync());
   assert(
      dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual).isRootNodeInSync());
   assert(
      dynamic_cast<const DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual).isRootNodeInSync());

   return true;
}

bool StochPostsolver::syncEqLinkingRowChanges(DistributedVariables& original_vars) {
   PIPS_MPIgetLogicOrInPlace(outdated_equality_linking_rows);

   if (!outdated_equality_linking_rows || y_changes->length() == 0)
      return true;

   PIPS_MPIsumArrayInPlace(array_eq_linking_row_changes);
   PIPS_MPImaxArrayInPlace(dynamic_cast<DenseVector<int>&>(*padding_origrow_equality->last).elements(),
      padding_origrow_equality->last->length());

   auto& linking_y = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.equality_duals).last);

   for (int i = 0; i < linking_y.length(); ++i) {
      if (was_removed(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, i, true)))
         continue;

      if (!was_removed(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, i, true)) && std::isnan(linking_y[i]))
         linking_y[i] = (*y_changes)[i];
      else
         linking_y[i] += (*y_changes)[i];
   }

   std::fill(array_eq_linking_row_changes.begin(), array_ineq_linking_row_changes.end(), 0.0);
   outdated_equality_linking_rows = false;

   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.equality_duals).isRootNodeInSync());

   return true;
}

bool StochPostsolver::syncIneqLinkingRowChanges(DistributedVariables& original_vars) {
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slacks).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_lower_bound_gap).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_upper_bound_gap).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual).isRootNodeInSync());

   PIPS_MPIgetLogicOrInPlace(outdated_inequality_linking_rows);

   if (!outdated_inequality_linking_rows || z_changes->length() == 0)
      return true;

   PIPS_MPIsumArrayInPlace(array_ineq_linking_row_changes);
   PIPS_MPImaxArrayInPlace(dynamic_cast<DenseVector<int>&>(*padding_origrow_inequality->last).elements(),
      padding_origrow_inequality->last->length());

   auto& linking_z = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.inequality_duals).last);
   auto& linking_lambda = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual).last);
   auto& linking_pi = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual).last);

   auto& linking_s = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.slacks).last);
   auto& linking_t = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.slack_lower_bound_gap).last);
   auto& linking_u = dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*original_vars.slack_upper_bound_gap).last);

   for (int i = 0; i < linking_z.length(); ++i) {
      if (was_removed(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, i, true)))
         continue;

      if (std::isnan(linking_z[i])) {
         linking_z[i] = (*z_changes)[i];
         linking_lambda[i] = std::max(0.0, linking_z[i]);
         linking_pi[i] = -std::min(0.0, linking_z[i]);
         linking_s[i] = (*s_changes)[i];
         linking_t[i] = (*t_changes)[i];
         linking_u[i] = (*u_changes)[i];
      } else {
         assert(!std::isnan(linking_z[i]));
         assert(!std::isnan(linking_lambda[i]));
         assert(!std::isnan(linking_pi[i]));
         assert(!std::isnan(linking_s[i]));
         assert(!std::isnan(linking_t[i]));
         assert(!std::isnan(linking_u[i]));

         addIneqRowDual(linking_z[i], linking_lambda[i], linking_pi[i], (*z_changes)[i]);
         linking_s[i] += (*s_changes)[i];
         linking_t[i] += (*t_changes)[i];
         linking_u[i] += (*u_changes)[i];
      }
   }

   std::fill(array_ineq_linking_row_changes.begin(), array_ineq_linking_row_changes.end(), 0.0);
   outdated_inequality_linking_rows = false;

   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slacks).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_lower_bound_gap).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_upper_bound_gap).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual).isRootNodeInSync());

   return true;
}

// TODO : who sets these to 0.0 after applying the changes?
bool StochPostsolver::syncLinkingRowsAfterBoundTightening(DistributedVariables& original_vars, int i) {
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.equality_duals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual).isRootNodeInSync());

   PIPS_MPIgetLogicOrInPlace(outdated_equality_linking_rows);
   PIPS_MPIgetLogicOrInPlace(outdated_inequality_linking_rows);

   if (!outdated_equality_linking_rows && !outdated_inequality_linking_rows)
      return true;

   /* find STORE_BOUND_TIGHTENING_LINKING_ROWS event - there all linking rows have been stored (after bound tightening so it is actually down the stack and has already been processed */
   while (reductions[i] != STORE_BOUND_TIGHTENING_LINKING_ROWS) {
      ++i;
      assert(static_cast<unsigned int>(i) < reductions.size());
   }

   unsigned int current_pos = start_idx_row_indices.at(i);
   DistributedVector<double>& gamma = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
   DistributedVector<double>& phi = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);

   /* gather all z and y changes if any */
   if (outdated_equality_linking_rows) {
      PIPS_MPIsumArrayInPlace(array_eq_linking_row_changes);

      for (int row = 0; row < y_changes->length(); ++row) {
         const double change_dual_row = (*y_changes)[row];
         (*y_changes)[row] = 0.0;
         if (!PIPSisZero(change_dual_row)) {
            const ROW_INDEX row_INDEX(SystemType::EQUALITY_SYSTEM, -1, row, true);
            const int row_stored = findNextRowInStored(i, current_pos, row_INDEX);

            const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, -1, row_stored, true);
            /// adjust duals of rows and bounds
            row_storage.axpyAtRowPosNeg(1.0, &phi, nullptr, &gamma, nullptr, change_dual_row, stored_row);
            getSimpleVecFromRowStochVec(*original_vars.equality_duals, row_INDEX) += change_dual_row;
         }
      }
   }

   if (outdated_inequality_linking_rows) {
      PIPS_MPIsumArrayInPlace(array_ineq_linking_row_changes);

      for (int row = 0; row < z_changes->length(); ++row) {
         const double change_dual_row = (*z_changes)[row];
         (*z_changes)[row] = 0.0;

         if (!PIPSisZero(change_dual_row)) {
            const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, -1, row, true);
            const int row_stored = findNextRowInStored(i, current_pos, row_INDEX);

            const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, -1, row_stored, true);
            /// adjust duals of rows and bounds
            row_storage.axpyAtRowPosNeg(1.0, &phi, nullptr, &gamma, nullptr, change_dual_row, stored_row);

            /* adjust the row dual */
            double& z = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row_INDEX);
            double& lambda = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row_INDEX);
            double& pi = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row_INDEX);

            addIneqRowDual(z, lambda, pi, change_dual_row);
         }
      }
   }
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.equality_duals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual).isRootNodeInSync());
   assert(dynamic_cast<const DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual).isRootNodeInSync());

   outdated_equality_linking_rows = false;
   outdated_inequality_linking_rows = false;

   return true;
}

int StochPostsolver::findNextRowInStored(int pos_reduction, unsigned int& start, const ROW_INDEX& row) const {
   assert(reductions[pos_reduction] == STORE_BOUND_TIGHTENING_LINKING_ROWS);
   assert(start_idx_row_indices.at(pos_reduction) <= start);
   assert(start_idx_row_indices.at(pos_reduction + 1) > start);
   assert(start_idx_row_indices[pos_reduction + 1] - start_idx_row_indices[pos_reduction] ==
      start_idx_int_values[pos_reduction + 1] - start_idx_int_values[pos_reduction]);

   while (row_indices[start] != row) {
      start++;
      assert(start < start_idx_row_indices.at(pos_reduction + 1));
   }

   assert(row_indices[start] == row);

   const int dist = start - start_idx_row_indices[pos_reduction];
   const int pos_stored_index = start_idx_int_values.at(pos_reduction) + dist;

   return int_values[pos_stored_index];
}

void StochPostsolver::addIneqRowDual(double& z, double& lambda, double& pi, double value) const {
   z += value;
   /* z = lambda - pi */
   if (value > 0) {
      if (pi > 0) {
         pi -= value;
         if (pi < 0) {
            value = -pi;
            pi = 0.0;
         } else
            value = 0.0;
      }

      lambda += value;
   }
      /* value < 0 */
   else {
      if (lambda > 0) {
         lambda += value;
         if (lambda < 0) {
            value = lambda;
            lambda = 0.0;
         } else
            value = 0.0;
      }

      pi += -value;
   }

   assert(PIPSisEQ(z, lambda - pi, postsolve_tol));
}

void StochPostsolver::setOriginalVarsFromReduced(const DistributedVariables& reduced_vars,
   DistributedVariables& original_vars) const {
   const double initial_const = std::nan("not set");

   if (transformed_inequalities_to_equalities) {
      /* x and s form x */
      const auto& x_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primals);
      assert(reduced_vars.slacks->length() == 0);

      auto& x_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primals);
      auto& s_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slacks);
      x_orig.setToConstant(initial_const);
      s_orig.setToConstant(initial_const);

      set_original_ineq_eq_tranformed_values_from_reduced(x_orig, s_orig, x_reduced, *padding_origcol,
         *padding_origrow_inequality, true);

      /* y and z together from z */
      const auto& y_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.equality_duals);
      assert(reduced_vars.inequality_duals->length() == 0);

      auto& y_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.equality_duals);
      auto& z_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.inequality_duals);
      y_orig.setToConstant(initial_const);
      z_orig.setToConstant(initial_const);

      set_original_ineq_eq_tranformed_values_from_reduced(y_orig, z_orig, y_reduced, *padding_origrow_equality, *padding_origrow_inequality, false);

      /* v and t from v */
      const auto& v_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap);
      assert(reduced_vars.slack_lower_bound_gap->length() == 0);

      auto& v_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap);
      auto& t_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_lower_bound_gap);

      v_orig.setToConstant(initial_const);
      t_orig.setToConstant(initial_const);

      set_original_ineq_eq_tranformed_values_from_reduced(v_orig, t_orig, v_reduced, *padding_origcol, *padding_origrow_inequality, true);

      /* w and u from w */
      const auto& w_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap);
      assert(reduced_vars.slack_upper_bound_gap->length() == 0);

      auto& w_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap);
      auto& u_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_upper_bound_gap);

      w_orig.setToConstant(initial_const);
      u_orig.setToConstant(initial_const);

      set_original_ineq_eq_tranformed_values_from_reduced(w_orig, u_orig, w_reduced, *padding_origcol, *padding_origrow_inequality, true);

      /* gamma and lambda gamma */
      /* gamma */
      const auto& gamma_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap_dual);
      assert(reduced_vars.slack_lower_bound_gap_dual->length() == 0);

      auto& gamma_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
      auto& lambda_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual);

      gamma_orig.setToConstant(initial_const);
      lambda_orig.setToConstant(initial_const);

      set_original_ineq_eq_tranformed_values_from_reduced(gamma_orig, lambda_orig, gamma_reduced, *padding_origcol, *padding_origrow_inequality, true);

      /* phi and pi from phi */
      const auto& phi_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap_dual);
      assert(reduced_vars.slack_upper_bound_gap_dual->length() == 0);

      auto& phi_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);
      auto& pi_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual);

      phi_orig.setToConstant(initial_const);
      pi_orig.setToConstant(initial_const);

      set_original_ineq_eq_tranformed_values_from_reduced(phi_orig, pi_orig, phi_reduced, *padding_origcol, *padding_origrow_inequality, true);
   } else {
      /* x */
      const auto& x_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primals);
      auto& x_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primals);
      x_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(x_orig, x_reduced, *padding_origcol, initial_const);

      /* s */
      const auto& s_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slacks);
      auto& s_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slacks);
      s_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(s_orig, s_reduced, *padding_origrow_inequality, initial_const);

      /* y */
      const auto& y_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.equality_duals);
      auto& y_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.equality_duals);
      y_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(y_orig, y_reduced, *padding_origrow_equality, initial_const);

      /* z */
      const auto& z_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.inequality_duals);
      auto& z_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.inequality_duals);
      z_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(z_orig, z_reduced, *padding_origrow_inequality, initial_const);

      /* v */
      const auto& v_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap);
      auto& v_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap);
      v_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(v_orig, v_reduced, *padding_origcol, initial_const);

      /* gamma */
      const auto& gamma_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap_dual);
      auto& gamma_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
      gamma_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(gamma_orig, gamma_reduced, *padding_origcol, initial_const);

      /* w */
      const auto& w_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap);
      auto& w_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap);
      w_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(w_orig, w_reduced, *padding_origcol, initial_const);

      /* phi */
      const auto& phi_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap_dual);
      auto& phi_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);
      phi_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(phi_orig, phi_reduced, *padding_origcol, initial_const);

      /* t */
      const auto& t_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_lower_bound_gap);
      auto& t_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_lower_bound_gap);
      t_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(t_orig, t_reduced, *padding_origrow_inequality, initial_const);

      /* lambda */
      const auto& lambda_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_lower_bound_gap_dual);
      auto& lambda_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_lower_bound_gap_dual);
      lambda_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(lambda_orig, lambda_reduced, *padding_origrow_inequality, initial_const);

      /* u */
      const auto& u_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_upper_bound_gap);
      auto& u_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_upper_bound_gap);
      u_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(u_orig, u_reduced, *padding_origrow_inequality, initial_const);

      /* pi */
      const auto& pi_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_upper_bound_gap_dual);
      auto& pi_orig = dynamic_cast<DistributedVector<double>&>(*original_vars.slack_upper_bound_gap_dual);
      pi_orig.setToConstant(initial_const);
      setOriginalValuesFromReduced(pi_orig, pi_reduced, *padding_origrow_inequality, initial_const);
   }
}

bool StochPostsolver::allVariablesSet(const DistributedVariables& vars) const {
   bool all_set = true;
   const double initial_const = std::nan("not set"); // TODO not working

   /* x */
   if (!vars.primals->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "x not all se\n";
      all_set = false;
   }

   /* s */
   if (!vars.slacks->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "s not all se\n";
      all_set = false;
   }

   /* y */
   if (!vars.equality_duals->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "y not all se\n";
      all_set = false;
   }

   /* z */
   if (!vars.inequality_duals->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "z not all se\n";
      all_set = false;
   }

   /* v */
   if (!vars.primal_lower_bound_gap->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "v not all se\n";
      all_set = false;
   }

   /* gamma */
   if (!vars.primal_lower_bound_gap_dual->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "gamma not all se\n";
      all_set = false;
   }

   /* w */
   if (!vars.primal_upper_bound_gap->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "w not all se\n";
      all_set = false;
   }

   /* phi */
   if (!vars.primal_upper_bound_gap_dual->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "phi not all se\n";
      all_set = false;
   }

   /* t */
   if (!vars.slack_lower_bound_gap->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "t not all se\n";
      all_set = false;
   }

   /* lambda */
   if (!vars.primal_upper_bound_gap_dual->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "phi not all se\n";
      all_set = false;
   }

   /* u */
   if (!vars.slack_upper_bound_gap->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "u not all se\n";
      all_set = false;
   }

   /* pi */
   if (!vars.slack_upper_bound_gap_dual->componentNotEqual(initial_const)) {
      if (my_rank == 0)
         std::cout << "pi not all se\n";
      all_set = false;
   }

   return all_set;
}

bool
StochPostsolver::complementarySlackVariablesMet(const DistributedVariables& vars, const COL_INDEX& col, double tol) const {
   assert(!col.is_empty());
   assert(!was_removed(col));
   assert(tol > 0);

   const int index = col.index();

   const double v = col.is_linking_col() ? getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap, col) +
      (*v_changes)[index] : getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap, col);
   const double w = col.is_linking_col() ? getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap, col) +
      (*w_changes)[index] : getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap, col);
   const double gamma = col.is_linking_col() ? getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap_dual, col) +
      (*gamma_changes)[index] : getSimpleVecFromColStochVec(*
      vars.primal_lower_bound_gap_dual, col);
   const double phi = col.is_linking_col() ? getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap_dual, col) +
      (*phi_changes)[index] : getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap_dual,
      col);

   assert(!std::isnan(v));
   assert(!std::isnan(w));
   assert(!std::isnan(gamma));
   assert(!std::isnan(phi));

   if (std::fabs(v * gamma) >= tol) {
      std::cout << "rv " << v << " " << gamma << " " << v * gamma << " vs " << tol << "\n";
      return true;
   }
   if (std::fabs(w * phi) >= tol) {
      std::cout << "rw " << w << " " << phi << " " << w * phi << " vs " << tol << "\n";
      return true;
   }
   return std::fabs(v * gamma) < tol && std::fabs(w * phi) < tol;
}

bool StochPostsolver::complementarySlackRowMet(const DistributedVariables& vars, const ROW_INDEX& row, double tol) const {
   assert(!row.is_empty());
   assert(!was_removed(row));
   assert(tol > 0);

   const double t = getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap, row);
   const double u = getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap, row);
   const double lambda = getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap_dual, row);
   const double pi = getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap_dual, row);

   assert(!std::isnan(t));
   assert(!std::isnan(u));
   assert(!std::isnan(lambda));
   assert(!std::isnan(pi));

   if (std::fabs(t * lambda) >= tol) {
      std::cout << "rt " << t << " " << lambda << " " << t * lambda << " vs " << tol << "\n";
      return true;
   }
   if (!(std::fabs(t * lambda) < tol)) {
      std::cout << t * lambda << " " << std::fabs(t * lambda) << " " << tol << "\n";
      std::cout << "|t * lambda| >= tol => false: " << (std::fabs(t * lambda) >= tol) << "\n";
      std::cout << "|t * lambda| < tol => false??: " << (std::fabs(t * lambda) < tol) << "\n";
   }
   assert(std::fabs(t * lambda) < tol);
   if (std::fabs(u * pi) >= tol) {
      std::cout << "ru " << u << " " << pi << " " << u * pi << " vs " << tol << "\n";
      return true;
   }
   assert(std::fabs(u * pi) < tol);

   return std::fabs(t * lambda) < tol && std::fabs(u * pi) < tol;
}

template<typename T>
void StochPostsolver::set_original_ineq_eq_tranformed_values_from_reduced(DistributedVector<T>& original_first,
   DistributedVector<T>& original_last,
   const DistributedVector<T>& reduced, const DistributedVector<int>& padding_original_first,
   const DistributedVector<int>& padding_original_last, bool mixed_row_column) const {
   assert(reduced.children.size() == original_first.children.size());
   assert(reduced.children.size() == original_last.children.size());

   assert(padding_original_first.children.size() == reduced.children.size());
   assert(padding_original_last.children.size() == reduced.children.size());

   assert(reduced.first && original_first.first && original_last.first && padding_original_first.first &&
      padding_original_last.first);

   if (original_first.last) {
      assert(padding_original_first.last);
   }

   if (original_last.last) {
      assert(padding_original_last.last);
   }

   if (reduced.isKindOf(kStochDummy)) {
      assert(original_first.isKindOf(kStochDummy) && original_last.isKindOf(kStochDummy) &&
         padding_original_first.isKindOf(kStochDummy)
            && padding_original_last.isKindOf(kStochDummy));
      return;
   }

   if (mixed_row_column) {
      assert(!reduced.last);
   }

   if (mixed_row_column && !original_last.last)
      mixed_row_column = false;

   if (mixed_row_column) {
      /* first and last of original second vector */
      set_original_ineq_eq_tranformed_values_from_reduced(dynamic_cast<DenseVector<T>&>(*original_first.first),
         dynamic_cast<DenseVector<T>&>(*original_last.first),
         dynamic_cast<DenseVector<T>&>(*original_last.last),
         dynamic_cast<const DenseVector<T>&>(*reduced.first),
         dynamic_cast<const DenseVector<int>&>(*padding_original_first.first),
         dynamic_cast<const DenseVector<int>&>(*padding_original_last.first),
         dynamic_cast<const DenseVector<int>&>(*padding_original_last.last));
   } else {
      /* root node */
      /* first */
      set_original_ineq_eq_tranformed_values_from_reduced(dynamic_cast<DenseVector<T>&>(*original_first.first),
         dynamic_cast<DenseVector<T>&>(*original_last.first),
         dynamic_cast<const DenseVector<T>&>(*reduced.first),
         dynamic_cast<const DenseVector<int>&>(*padding_original_first.first),
         dynamic_cast<const DenseVector<int>&>(*padding_original_last.first));
   }

   /* last */
   if (reduced.last) {
      if (original_first.last && original_last.last) {
         set_original_ineq_eq_tranformed_values_from_reduced(dynamic_cast<DenseVector<T>&>(*original_first.last),
            dynamic_cast<DenseVector<T>&>(*original_last.last),
            dynamic_cast<const DenseVector<T>&>(*reduced.last),
            dynamic_cast<const DenseVector<int>&>(*padding_original_first.last),
            dynamic_cast<const DenseVector<int>&>(*padding_original_last.last));
      } else {
         const bool first = original_first.last != nullptr;
         setOriginalValuesFromReduced(first ? dynamic_cast<DenseVector<T>&>(*original_first.last)
               : dynamic_cast<DenseVector<T>&>(*original_last.last),
            dynamic_cast<const DenseVector<T>&>(*reduced.last),
            first ? dynamic_cast<const DenseVector<int>&>(*padding_original_first.last) :
               dynamic_cast<const DenseVector<int>&>(*padding_original_last.last));
      }
   }

   /* child nodes */
   for (int i = 0; i < static_cast<int>(reduced.children.size()); ++i) {
      set_original_ineq_eq_tranformed_values_from_reduced(*original_first.children[i], *original_last.children[i],
         *reduced.children[i],
         *padding_original_first.children[i], *padding_original_last.children[i], false);
   }
}

template<typename T>
void StochPostsolver::set_original_ineq_eq_tranformed_values_from_reduced(DenseVector<T>& original_first,
   DenseVector<T>& original_last,
   const DenseVector<T>& reduced, const DenseVector<int>& padding_original_first,
   const DenseVector<int>& padding_original_last) const {
   assert(original_first.length() == padding_original_first.length());
   assert(original_last.length() == padding_original_last.length());

   int col_reduced = 0;
   for (int i = 0; i < padding_original_first.length(); ++i) {
      if (padding_original_first[i] == -1) {
         continue;
      } else {
         assert(padding_original_first[i] == 1);
         original_first[i] = reduced[col_reduced];
         ++col_reduced;
      }
   }
   for (int i = 0; i < padding_original_last.length(); ++i) {
      if (padding_original_last[i] == -1) {
         continue;
      } else {
         assert(padding_original_last[i] == 1);
         original_last[i] = reduced[col_reduced];
         ++col_reduced;
      }
   }

   /* assert all entries are set */
   assert(col_reduced == reduced.length());
}


/// fills vars_orig with vars_reduced padded with zeros - padding is done via the padding_map
template<typename T>
void StochPostsolver::setOriginalValuesFromReduced(DistributedVector<T>& original_vector,
   const DistributedVector<T>& reduced_vector,
   const DistributedVector<int>& padding_original, double initial_value) const {

   assert(reduced_vector.children.size() == original_vector.children.size());
   assert(padding_original.children.size() == reduced_vector.children.size());
   assert(reduced_vector.first && original_vector.first && padding_original.first);
   assert((reduced_vector.last && original_vector.last && padding_original.last) ||
      (!reduced_vector.last && !original_vector.last && !padding_original.last));

   if (reduced_vector.isKindOf(kStochDummy)) {
      assert(original_vector.isKindOf(kStochDummy) && padding_original.isKindOf(kStochDummy));
      return;
   }


   /* root node */
   /* first */
   original_vector.first->setToConstant(initial_value);
   setOriginalValuesFromReduced(dynamic_cast<DenseVector<T>&>(*original_vector.first),
      dynamic_cast<const DenseVector<T>&>(*reduced_vector.first),
      dynamic_cast<const DenseVector<int>&>(*padding_original.first));

   /* last */
   if (reduced_vector.last) {
      original_vector.last->setToConstant(initial_value);
      setOriginalValuesFromReduced(dynamic_cast<DenseVector<T>&>(*original_vector.last),
         dynamic_cast<const DenseVector<T>&>(*reduced_vector.last),
         dynamic_cast<const DenseVector<int>&>(*padding_original.last));
   }

   /* child nodes */
   for (int i = 0; i < static_cast<int>(reduced_vector.children.size()); ++i) {
      setOriginalValuesFromReduced(*original_vector.children[i], *reduced_vector.children[i],
         *padding_original.children[i], initial_value);
   }
}

template<typename T>
void
StochPostsolver::setOriginalValuesFromReduced(DenseVector<T>& original_vector, const DenseVector<T>& reduced_vector,
   const DenseVector<int>& padding_original) const {
   assert(original_vector.length() == padding_original.length());

   int col_reduced = 0;
   for (int i = 0; i < padding_original.length(); ++i) {
      if (padding_original[i] == -1) {
         continue;
      } else {
         assert(padding_original[i] == 1);
         original_vector[i] = reduced_vector[col_reduced];
         ++col_reduced;
      }
   }

   /* assert all entries are set */
   assert(col_reduced == reduced_vector.length());
}

template<typename T>
void StochPostsolver::set_original_ineq_eq_tranformed_values_from_reduced(DenseVector<T>& original_first, DenseVector<T>& original_second, DenseVector<T>& original_third,
   const DenseVector<T>& reduced, const DenseVector<int>& padding_original_first, const DenseVector<int>& padding_original_second, const DenseVector<int>& padding_original_third) const{

   assert(original_first.length() == padding_original_first.length());
   assert(original_second.length() == padding_original_second.length());
   assert(original_third.length() == padding_original_third.length());

   int col_reduced = 0;
   for (int i = 0; i < padding_original_first.length(); ++i) {
      if (padding_original_first[i] == -1) {
         continue;
      } else {
         assert(padding_original_first[i] == 1);
         original_first[i] = reduced[col_reduced];
         ++col_reduced;
      }
   }

   for (int i = 0; i < padding_original_second.length(); ++i) {
      if (padding_original_second[i] == -1) {
         continue;
      } else {
         assert(padding_original_second[i] == 1);
         original_second[i] = reduced[col_reduced];
         ++col_reduced;
      }
   }

   for (int i = 0; i < padding_original_third.length(); ++i) {
      if (padding_original_third[i] == -1) {
         continue;
      } else {
         assert(padding_original_third[i] == 1);
         original_third[i] = reduced[col_reduced];
         ++col_reduced;
      }
   }

   /* assert all entries are set */
   assert(col_reduced == reduced.length());
}

template<size_t I>
tuple_of<I, double> StochPostsolver::get_double_values(size_t reduction_index, size_t offset) const {
   assert(reduction_index + 1 < start_idx_float_values.size());

   const size_t first_float_val = start_idx_float_values[reduction_index] + offset;
   assert(start_idx_float_values[reduction_index + 1] >= I + first_float_val);

   auto it = float_values.cbegin();
   std::advance(it, first_float_val);

   return create_tuple<double, I>(it);
}

template<size_t I>
tuple_of<I, int> StochPostsolver::get_int_values(size_t reduction_index, size_t offset) const {
   assert(reduction_index + 1 < start_idx_int_values.size());

   const size_t first_int_val = start_idx_int_values[reduction_index] + offset;
   assert(start_idx_int_values[reduction_index + 1] >= I + first_int_val);

   auto it = int_values.begin();
   std::advance(it, first_int_val);

   return create_tuple<int, I>(it);
}

template<size_t I>
tuple_of<I, ROW_INDEX> StochPostsolver::get_row_index_values(size_t reduction_index, size_t offset) const {
   assert(reduction_index + 1 < start_idx_row_indices.size());

   const size_t first_row_index = start_idx_row_indices[reduction_index] + offset;
   assert(start_idx_row_indices[reduction_index + 1] >= I + first_row_index);

   auto it = row_indices.begin();
   std::advance(it, first_row_index);

   return create_tuple<ROW_INDEX, I>(it);
}

template<size_t I>
tuple_of<I, COL_INDEX> StochPostsolver::get_col_index_values(size_t reduction_index, size_t offset) const {
   assert(reduction_index + 1 < start_idx_col_indices.size());

   const size_t first_col_index = start_idx_col_indices[reduction_index] + offset;
   assert(start_idx_col_indices[reduction_index + 1] >= I + first_col_index);

   auto it = col_indices.begin();
   std::advance(it, first_col_index);

   return create_tuple<COL_INDEX, I>(it);
}

/** Return primal value of column. */
double& StochPostsolver::get_primal(DistributedVariables& vars, const COL_INDEX& col) {
   assert(!col.is_empty());
   return getSimpleVecFromColStochVec(*vars.primals, col);
}

/** Return references to lower and upper column slacks (v and w in old pips notation). */
std::pair<std::reference_wrapper<double>, std::reference_wrapper<double>> StochPostsolver::get_primal_slacks(DistributedVariables& vars, const COL_INDEX& col) {
   assert(!col.is_empty());
   return {getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap, col), getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap, col)};
}

/** Return references to lower and upper variable bound duals (gamma and phi in old pips notation). */
std::pair<std::reference_wrapper<double>, std::reference_wrapper<double>> StochPostsolver::get_varbound_duals(DistributedVariables& vars, const COL_INDEX& col) {
   assert(!col.is_empty());
   return {getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap_dual, col), getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap_dual, col)};
}

/** Return reference to equality constraint dual (y in old pips notation). */
double& StochPostsolver::get_equality_dual(DistributedVariables& vars, const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(row.is_equality());

   return getSimpleVecFromRowStochVec(*vars.equality_duals, row);
}

/** Return references to lower and upper inequality constraint slack as well as constaint value (Cx) (t, u, and s in old pips notation). */
std::tuple<std::reference_wrapper<double>, std::reference_wrapper<double>, std::reference_wrapper<double>> StochPostsolver::get_inequality_slacks(DistributedVariables& vars, const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(row.is_inequality());

   return {getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap, row),
      getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap, row), getSimpleVecFromRowStochVec(*vars.slacks, row)};
}

/** Return references to inequality constraint duals; returns lower bound dual, upper bound dual and lower - upper dual (lambda, pi and z = lambda - pi in old pips notation). */
std::tuple<std::reference_wrapper<double>, std::reference_wrapper<double>, std::reference_wrapper<double>> StochPostsolver::get_inequality_duals(DistributedVariables& vars, const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(row.is_inequality());

   return {getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap_dual, row), getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap_dual, row),
      getSimpleVecFromRowStochVec(*vars.inequality_duals, row)};
}

void StochPostsolver::reintroduceColumn(DistributedVariables& original_vars, const COL_INDEX& col, int index_stored_col, double value, double xlow, double xupp, double objective){
   assert(was_removed(col));
   markColumnAdded(col);
   const COL_INDEX stored_col(col.node(), index_stored_col);

   if (value == INF_NEG) {
      value = -1e20;
   }
   else if (value == INF_POS) {
      value = 1e20;
   }

   /* set x value */
   getSimpleVecFromColStochVec(*original_vars.primals, col) = value;

   /* set slacks for x bounds to zero */
   getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, col) = (xlow == INF_NEG) ? 0.0 : value - xlow;
   getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, col) = (xupp == INF_POS) ? 0.0 : xupp - value;

   /* set duals for bounds to satisfy reduced costs of reintroduced column times x */
   const double col_times_duals = col_storage.multColTimesVec(stored_col, dynamic_cast<const DistributedVector<double>&>(*original_vars.equality_duals),
      dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals));
   const double reduced_costs = objective - col_times_duals;

   /* adjust slacks in inequalities - nothing to be done for equalities */
   /* add col * value to slacks */
   /* for linking rows we have to store the slack changes if they are not happening in the root node */
   if (col.is_linking_col())
      col_storage.axpyAtCol( 1.0, nullptr, &dynamic_cast<DistributedVector<double>&>(*original_vars.slacks), nullptr, nullptr, value, stored_col );
   else
   {
      outdated_inequality_linking_rows = true;
      col_storage.axpyAtCol( 1.0, nullptr, &dynamic_cast<DistributedVector<double>&>(*original_vars.slacks), nullptr, s_changes.get(), value, stored_col );
   }

   /* adjust bound duals of x to satisfy reduced costs */
   double& gamma = getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col);
   double& phi = getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col);
   gamma = 0.0;
   phi = 0.0;

   if (PIPSisLT(reduced_costs, 0.0))
      phi = -reduced_costs;
   else if (PIPSisLT(0.0, reduced_costs))
      gamma = reduced_costs;

   assert(PIPSisZeroFeas(reduced_costs - gamma + phi));
}

void StochPostsolver::reintroduceInequality(DistributedVariables& original_vars, const ROW_INDEX& row, int index_stored_row, double clow, double cupp)
{
   assert(was_removed(row));
   markRowAdded(row);
   const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, row.node(), index_stored_row, row.is_linking_row());

   /* primal values */
   DistributedVector<double>& x_vec = dynamic_cast<DistributedVector<double>&>(*original_vars.primals);
   const double value_row = row_storage.multRowTimesVec( stored_row, x_vec );
   assert(!std::isnan(value_row));
   /* dual of row is zero */
   getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row) = 0.0;
   getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row) = 0.0;
   getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row) = 0.0;

   getSimpleVecFromRowStochVec(*original_vars.slacks, row) = value_row;

   /* set correct slacks */
   if( clow != INF_NEG ){
      if( !PIPSisLEFeas(clow, value_row) ){
         PIPSdebugMessage("Postsolve Warning: when reintroducing a redundant inequality row it did not meet its lhs with feastol: %f > %f", clow, value_row);
      }
      getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = value_row - clow;
   }
   else
      getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap, row) = 0.0;

   if( cupp == INF_POS ){
      if( !PIPSisLEFeas(value_row, cupp) ){
         PIPSdebugMessage("Postsolve Warning: when reintroducing a redundant inequality row it did not meet its rhs with feastol: %f > %f", value_row, cupp);
      }
      getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = cupp  - value_row;
   }
   else
      getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap, row) = 0.0;

   assert(complementarySlackRowMet(original_vars, row, postsolve_tol));
   assert(complementarySlackRowMet(original_vars, row, postsolve_tol));
}
