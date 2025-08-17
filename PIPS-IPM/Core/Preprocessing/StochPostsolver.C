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

enum padding_type {
   PADDING_REMOVED = -1,
   PADDING_UNTOUCHED = 1,
   PADDING_APPENDED = 2
};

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

   x_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data(), n_linking_vars, true);
   v_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + n_linking_vars,
      n_linking_vars, true);
   w_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + 2 * n_linking_vars,
      n_linking_vars, true);
   gamma_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + 3 * n_linking_vars,
      n_linking_vars, true);
   phi_changes = std::make_unique<DenseVector<double>>(array_linking_var_changes.data() + 4 * n_linking_vars,
      n_linking_vars, true);

   const int length_array_eq_linking_row_changes = n_linking_A;
   array_eq_linking_row_changes.resize(length_array_eq_linking_row_changes, 0.0);

   y_changes = std::make_unique<DenseVector<double>>(array_eq_linking_row_changes.data(), n_linking_A, true);

   assert(4.0 * n_linking_C < std::numeric_limits<int>::max());

   const int length_array_ineq_linking_row_changes = 4 * n_linking_C;
   array_ineq_linking_row_changes.resize(length_array_ineq_linking_row_changes, 0.0);

   z_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data(), n_linking_C, true);
   s_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data() + n_linking_C, n_linking_C, true);
   t_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data() + 2 * n_linking_C,
      n_linking_C, true);
   u_changes = std::make_unique<DenseVector<double>>(array_ineq_linking_row_changes.data() + 3 * n_linking_C,
      n_linking_C, true);

   padding_origcol->setToConstant(PADDING_UNTOUCHED);
   padding_origrow_equality->setToConstant(PADDING_UNTOUCHED);
   padding_origrow_inequality->setToConstant(PADDING_UNTOUCHED);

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

bool StochPostsolver::nodeIsDummy(int node) const {
   assert(-1 <= node && node < static_cast<int>(padding_origcol->children.size()));

   if (node == -1)
      return false;

   return padding_origcol->children[node]->isKindOf(kStochDummy);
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

   reductions.push_back(FIXED_COLUMN_SINGLETON_FROM_INEQUALITY);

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

/** Notify postsolver, that a row was moved. There are 3 cases:
 *  - source == EMPTY && target != EMPTY: a local row was moved to the B/D_0 block from another MPI process.
 *  - source != EMPTY && target != EMPTY: a linking row was moved to either the B/D_0 block on all processes or to a local [A/C_i B/D_i] block.
 *  - source != EMPTY && target == EMPTY: a linking row was moved to a local row on another MPI process.
 */
void StochPostsolver::notifyRowMoved(const ROW_INDEX& source, const ROW_INDEX& target)
{
   if (!source.is_empty())
      markRowRemoved(source);

   if (!target.is_empty())
      markRowAppended(target);

   reductions.push_back(ROW_MOVED);
   row_indices.push_back(source);
   row_indices.push_back(target);

   finishNotify();
}

/** Notify postsolver that a column was moved. There are 2 cases:
 *  - source != EMPTY && target == EMPTY: a linking column was moved to a local column on another MPI process.
 *  - source != EMPTY && target != EMPTY: a linking column was moved to a local column on this process.
 */
void StochPostsolver::notify_column_moved(const COL_INDEX& source, const COL_INDEX& target) {
   assert(!source.is_empty());

   markColumnRemoved(source);

   if (!target.is_empty())
      mark_column_appended(target);

   reductions.push_back(COL_MOVED);
   col_indices.push_back(source);
   col_indices.push_back(target);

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

void
StochPostsolver::notify_fixed_column(const COL_INDEX& col, double old_lb, double old_ub, double value, double obj_coeff, const DistributedMatrix& eq_mat,
   const DistributedMatrix& ineq_mat) {
   assert(!col.is_empty());
   assert(!was_removed(col));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   markColumnRemoved(col);

   /* Need to store the column's values to be able to compute its multiplier later on. */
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

/** A dual bound tightened column is either tightened to its bound (a dual fixing), or the a bound is implied by implying_row. If the column has a
 * non-zero dual in postsolve, implying_row needs to become active instead. */
void StochPostsolver::notify_dual_tightened_column(const COL_INDEX& col, double bound_old, double bound_new, BoundChangeType type,
      const DistributedMatrix& ineq_mat, const ROW_INDEX implying_row) {
   assert(!col.is_empty());
   assert_if_then_else(type == BoundChangeType::UPPER, bound_new < bound_old, bound_old < bound_new);
   assert_if_then(!implying_row.is_empty(), implying_row.is_inequality());
   /* We require that linking rows can only be used to tighten linking columns as this is done by all processes at once. Using a linking row to dual
    * tighten a linking column is possible, but we would then need to store and use the linking row in postsolve which is too much effort. */
   assert_if_then(implying_row.is_linking_row(), col.is_linking_col());
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   reductions.push_back(DUAL_TIGHTENED_COLUMN);

   col_indices.push_back(col);
   row_indices.push_back(implying_row);

   float_values.push_back(bound_old);
   float_values.push_back(bound_new);

   int_values.push_back(static_cast<int>(type));

   /* If the implying row is not empty and does reside (at least partially for linking rows) on this process, store it. */
   if (!implying_row.is_empty() && !nodeIsDummy(implying_row.node())) {
      const int index_stored_row = storeRow(implying_row, ineq_mat);
      int_values.push_back(index_stored_row);
   }
   else {
      int_values.push_back(-1);
   }

   finishNotify();
}

/* Notify about the removal of an empty row lhs <=  <= rhs. Marks row as deleted. */
void StochPostsolver::notify_empty_row(const ROW_INDEX& row, double lhs, double rhs) {
   assert_if_then(row.node() == -1, PIPS_MPIisValueEqual(row.index()));

   markRowRemoved(row);

   reductions.push_back(EMPTY_ROW);
   row_indices.push_back(row);
   float_values.push_back(lhs);
   float_values.push_back(rhs);

   finishNotify();
}

/* Notify a forcing row. Records data necessary to undo the forcing row column bound changes. The row is not marked deleted. */
void StochPostsolver::notify_forcing_row(const ROW_INDEX& row, bool lower_bound_forcing, const DistributedMatrix& matrix) {
   assert_if_then(row.node() == -1, PIPS_MPIisValueEqual(row.index()));

   reductions.push_back(FORCING_ROW);

   row_indices.push_back(row);

   const int index_stored_row = storeRow(row, matrix);
   int_values.push_back(index_stored_row);
   int_values.push_back(lower_bound_forcing);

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

   int index_stored_row = storeRow(row, matrix_row);

   float_values.push_back(lhs);
   float_values.push_back(rhs);
   int_values.push_back(index_stored_row);
   int_values.push_back(iclow);
   int_values.push_back(icupp);

   finishNotify();
}

void StochPostsolver::notifyParallelColumn(const COL_INDEX& colj, const COL_INDEX& colk, const double xlowj, const double xuppj, const double xlowk,
      const double xuppk, const double new_xlowk, const double new_xuppk, const double factor) {
   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(!was_removed(colj));
   assert(!was_removed(colk));

   markColumnRemoved(colj);

   reductions.push_back(PARALLEL_COLUMN);

   col_indices.push_back(colj);
   col_indices.push_back(colk);
   float_values.push_back(xlowj);
   float_values.push_back(xuppj);
   float_values.push_back(xlowk);
   float_values.push_back(xuppk);
   float_values.push_back(new_xlowk);
   float_values.push_back(new_xuppk);
   float_values.push_back(factor);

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
   assert(!col.is_empty());
   assert(!PIPSisEQ(old_bound, new_bound));
   assert_if_then_else(is_upper_bound, new_bound < old_bound, old_bound < new_bound);

   // TODO : check!
   int& index_last = is_upper_bound ? getSimpleVecFromColStochVec(*last_upper_bound_tightened, col)
      : getSimpleVecFromColStochVec(*last_lower_bound_tightened, col);
   if (index_last != -1) {
      reductions.at(index_last) = DELETED;
      /* copy old old_bounds */
      assert(int_values.at(start_idx_int_values.at(index_last)) == is_upper_bound);
      old_bound = float_values.at(start_idx_float_values.at(index_last));
      // TODO: these asserts are wrong - if we aggregated the column with a parallel one, then the column bounds may have increased.
      // if (is_upper_bound)
      //    assert(PIPSisLT(new_bound, float_values.at(start_idx_float_values.at(index_last) + 1)));
      // else
      //    assert(PIPSisLT(float_values.at(start_idx_float_values.at(index_last) + 1), new_bound));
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

/** Store postsolve information to revert the aggregation col2 = scalar * col1 + constant; col2 was removed from the problem. */
void StochPostsolver::notify_aggregation(const ROW_INDEX& aggr_row, const COL_INDEX& col1, const COL_INDEX& col2, double lb2, double ub2, double obj2,
      double scalar, double constant, const DistributedMatrix& mat_A, const DistributedMatrix& mat_C) {
   assert(!was_removed(col1) && !was_removed(col2));
   assert(!was_removed(aggr_row));

   markColumnRemoved(col2);
   markRowRemoved(aggr_row);

   reductions.push_back(AGGREGATION);

   row_indices.push_back(aggr_row);

   col_indices.push_back(col1);
   col_indices.push_back(col2);

   /* TODO: need to store full col1 ? Not sure. */
   const int col2_stored_index = storeColumn(col2, mat_A, mat_C);
   const int aggr_row_stored_index = storeRow(aggr_row, mat_A);

   int_values.push_back(col2_stored_index);
   int_values.push_back(aggr_row_stored_index);

   float_values.push_back(lb2);
   float_values.push_back(ub2);
   float_values.push_back(obj2);
   float_values.push_back(scalar);
   float_values.push_back(constant);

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
   return getSimpleVecFromColStochVec(*padding_origcol, col) == PADDING_REMOVED;
}

void StochPostsolver::markColumnRemoved(const COL_INDEX& col) {
   assert(!col.is_empty());
   assert(!was_removed(col));
   getSimpleVecFromColStochVec(*padding_origcol, col) = PADDING_REMOVED;
}

void StochPostsolver::markColumnAdded(const COL_INDEX& col) {
   assert(!col.is_empty());
   assert(was_removed(col));
   getSimpleVecFromColStochVec(*padding_origcol, col) = PADDING_UNTOUCHED;
}

void StochPostsolver::mark_column_appended(const COL_INDEX& col) {
   assert(col.node() != -1);

   const int node = col.node();
   padding_origcol->append_to_back(node, false, 1, PADDING_APPENDED);
   column_marked_modified->append_to_back(node, false, 1, 1);
   col_stored_last_at->append_to_back(node, false, 1, -1);

   last_upper_bound_tightened->append_to_back(node, false, 1, -1);
   last_lower_bound_tightened->append_to_back(node, false, 1, -1);

   row_storage.append_empty_columns(node, 1);
}

bool StochPostsolver::was_removed(const ROW_INDEX& row) const {
   assert(!row.is_empty());
   if (row.is_equality())
      return getSimpleVecFromRowStochVec(*padding_origrow_equality, row) == PADDING_REMOVED;
   else
      return getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) == PADDING_REMOVED;
}

void StochPostsolver::markRowRemoved(const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(!was_removed(row));
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*padding_origrow_equality, row) = PADDING_REMOVED;
   else
      getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) = PADDING_REMOVED;
}

void StochPostsolver::markRowAdded(const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(was_removed(row));
   if (row.is_equality())
      getSimpleVecFromRowStochVec(*padding_origrow_equality, row) = PADDING_UNTOUCHED;
   else
      getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) = PADDING_UNTOUCHED;
}

void StochPostsolver::markRowAppended(const ROW_INDEX& row) {
   int node = row.node();
   // TODO: should we allow for appending linking rows, we also need to change the size of the linking row changes buffers!
   assert(row.is_linking_row() == false);

   /* Set the correct padding for this row and extend all affected vectors and the column storage. */
   if (row.is_equality())
   {
      padding_origrow_equality->append_to_back(node, false, 1, PADDING_APPENDED);
      eq_row_marked_modified->append_to_back(node, false, 1, 1);
      eq_row_stored_last_at->append_to_back(node, false, 1, -1);
   }
   else
   {
      padding_origrow_inequality->append_to_back(node, false, 1, PADDING_APPENDED);
      ineq_row_marked_modified->append_to_back(node, false, 1, 1);
      ineq_row_stored_last_at->append_to_back(node, false, 1, -1);
   }

   col_storage.append_empty_rows(row.system_type(), node, 1);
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

   /* Presolve might have added/removed rows/columns from the problem. Resize the original_solution to match the post presolve size. */
   stoch_original_sol.resize_columns_to(*padding_origcol);
   stoch_original_sol.resize_rows_to(*padding_origrow_equality, *padding_origrow_inequality);

   /* original variables are now reduced vars padded with zeros */
   set_presolved_vars_from_reduced(stoch_reduced_sol, stoch_original_sol);

   bool postsolve_success = true;
   /* post-solve the reductions in reverse order */
   /* shift the postsolve of bound tightenings to the very end since they are numerically unstable */
   for (int i = reductions.size() - 1; i >= 0; --i) {
      const ReductionType type = reductions.at(i);

      switch (type) {
         case DELETED: {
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
         case PARALLEL_COLUMN: {
            const bool success = postsolveParallelColumn(stoch_original_sol, i);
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
         case STORE_BOUND_TIGHTENING_LINKING_ROWS: {
            break;
         }
         case ROW_MOVED: {
            const bool success = postsolveMovedRow(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case COL_MOVED: {
            const bool success = postsolve_moved_column(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case DUAL_TIGHTENED_COLUMN: {
            const bool success = postsolve_dual_tightened_column(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case FORCING_ROW: {
            const bool success = postsolve_forcing_row(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case EMPTY_ROW: {
            const bool success = postsolve_empty_row(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         case AGGREGATION: {
            const bool success = postsolve_aggregation(stoch_original_sol, i);
            postsolve_success = postsolve_success && success;
            break;
         }
         default: {
            throw std::runtime_error("Tried to postsolve not supported reduction type");
            break;
         }
         }
   }

   /* This is more of a hack. As C++ does not support virtual templates we need to pass either always a Vector<int> or a Vector<double> to resize the variables. To not duplicate the code, we instead create int vectors of the original problem here which we can use for resizing. */
   std::unique_ptr<DistributedVector<int>> orig_col_pattern{cloneStochVector<double, int>(*original_problem.objective_gradient)};

   std::unique_ptr<DistributedVector<int>> orig_eq_pattern{cloneStochVector<double, int>(*original_problem.equality_rhs)};
   std::unique_ptr<DistributedVector<int>> orig_ineq_pattern{cloneStochVector<double, int>(*original_problem.inequality_lower_bounds)};

   stoch_original_sol.resize_columns_to(*orig_col_pattern);
   stoch_original_sol.resize_rows_to(*orig_eq_pattern, *orig_ineq_pattern);

   /* assert that all variables have been set */
   assert(stoch_original_sol.isRootNodeInSync());
   assert(allVariablesSet(stoch_original_sol));
   if (my_rank == 0)
      std::cout << "finished postsolving... " << "\n";

   if (postsolve_success)
      return PRESOLVE_OK;
   else
      return PRESOLVE_FAIL;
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

/** postsolve for the parallel column reduction
 *
 *  This routine must set the value of the removed parallel column. Additionally, the optimal dual multiplier for the
 *  variable bounds is updated.
 */
bool StochPostsolver::postsolveParallelColumn(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == PARALLEL_COLUMN);

   /* get stored data for postsolve */
   assert(reductions.at(reduction_idx) == PARALLEL_COLUMN);
   const auto [colj, colk] = get_col_index_values<2>(reduction_idx);

   assert(!colj.is_empty());
   assert(was_removed(colj));
   assert(!colk.is_empty());

   const auto [xlowj, xuppj, xlowk, xuppk, new_xlowk, new_xuppk, factor] = get_double_values<7>(reduction_idx);

   /* getting the solution value of the column that remained in the problem */
   const double solk = get_primal(original_vars, colk);

   /* mark entry as set and set x value to fixation */
   markColumnAdded(colj);

   /* if the variable is a free variable, then k takes the current solution and j is set to 0.0 */
   if (xlowj <= INF_NEG && xuppj >= INF_POS && xlowk <= INF_NEG && xuppk >= INF_POS) {
      get_primal(original_vars, colj) = 0.0;
      get_primal(original_vars, colk) = solk;
   }
   else if (factor > 0.0) {
      if (PIPSisLE(xuppk + factor * xuppj, solk)) // this should be the upper bound of kprime
      {
         get_primal(original_vars, colj) = xuppj;
         get_primal(original_vars, colk) = solk - xuppj * factor;
         assert(PIPSisEQ(solk - xuppj * factor, xuppk));
      }
      else if (PIPSisLE(xlowk + factor * xuppj, solk) && xuppj < INF_POS) {
         // can set xj to upperj, because xk will be at least as large as lowerk
         get_primal(original_vars, colj) = xuppj;
         get_primal(original_vars, colk) = solk - xuppj * factor;
      }
      else if (PIPSisLE(xuppk + factor * xlowj, solk) && xuppk < INF_POS) {
         // we set xk to its upper bound, since we need to ensure that it is within its bound.
         get_primal(original_vars, colk) = xuppk;

         // xj is set to (solk - xuppk)/factor, since this guarantees that xj is greater than lowerj.
         // We need to perform scaling to deal with numerics
         const double scale = std::max(std::fabs(solk), std::fabs(xuppk));
         double jval = solk / scale - xuppk / scale;
         if (PIPSisZero(jval))
            jval = 0.0;
         get_primal(original_vars, colj) = jval * scale / factor;
      }
      else if (PIPSisLE(xlowk + factor * xlowj, solk) && xlowj > INF_NEG) {
         // can set xj to its lower bound, because solk - xlowj*factor >= xlowk.
         get_primal(original_vars, colj) = xlowj;
         get_primal(original_vars, colk) = solk - xlowj * factor;
      }
      else if (PIPSisLE(xlowk + factor * xlowj, solk) && xlowk > INF_NEG) {
         // we set xk to its lower bound, since we need to ensure that it is within its bound.
         get_primal(original_vars, colk) = xlowk;

         // xj is set to (solk - xlowk)/factor, since this guarantees that xj is greater than lowerj.
         // We need to perform scaling to deal with numerics
         const double scale = std::max(std::fabs(solk), std::fabs(xlowk));
         double jval = solk / scale - xlowk / scale;
         if (PIPSisZero(jval))
            jval = 0.0;
         get_primal(original_vars, colj) = jval * scale / factor;
      }
      else if (PIPSisLT(solk, xlowk + factor * xlowj)) // this should be the lower bound of kprime
      {
         get_primal(original_vars, colj) = xlowj;
         get_primal(original_vars, colk) = solk - xlowj * factor;
         assert(PIPSisEQ(solk - xlowj * factor, xlowk));
      }
      else {
         // this shouldn't happen!!!
         assert(false);
      }
   }
   else {
      assert(factor < 0.0);
      if (PIPSisLE(xuppk + factor * xlowj, solk)) // this should be the upper bound of kprime
      {
         get_primal(original_vars, colj) = xlowj;
         get_primal(original_vars, colk) = solk - xlowj * factor;
         assert(PIPSisEQ(solk - xlowj * factor, xuppk));
      }
      else if (PIPSisLE(xlowk + factor * xlowj, solk) && xlowj > INF_NEG) {
         // can set xj to lowerj, because xk will be at least as large as lowerk
         get_primal(original_vars, colj) = xlowj;
         get_primal(original_vars, colk) = solk - xlowj * factor;
      }
      else if (PIPSisLE(xuppk + factor * xuppj, solk) && xuppk < INF_POS) {
         // we set xk to its upper bound, since we need to ensure that it is within its bound.
         get_primal(original_vars, colk) = xuppk;

         // xj is set to (solk - xuppk)/factor, since this guarantees that xj is less that upperj.
         // We need to perform scaling to deal with numerics
         const double scale = std::max(std::fabs(solk), std::fabs(xuppk));
         double jval = solk / scale - xuppk / scale;
         if (PIPSisZero(jval))
            jval = 0.0;
         get_primal(original_vars, colj) = jval * scale / factor;
      }
      else if (PIPSisLE(xlowk + factor * xuppj, solk) && xuppj < INF_POS) {
         // can set xj to its upper bound, because solk - xuppj*factor >= xlowk.
         get_primal(original_vars, colj) = xuppj;
         get_primal(original_vars, colk) = solk - xuppj * factor;
      }
      else if (PIPSisLE(xlowk + factor * xuppj, solk) && xlowk > INF_NEG) {
         // we set xk to its lower bound, since we need to ensure that it is within its bound.
         get_primal(original_vars, colk) = xlowk;

         // xj is set to (solk - xlowk)/factor, since this guarantees that xj is less than upperj.
         // We need to perform scaling to deal with numerics
         const double scale = std::max(std::fabs(solk), std::fabs(xlowk));
         double jval = solk / scale - xlowk / scale;
         if (PIPSisZero(jval))
            jval = 0.0;
         get_primal(original_vars, colj) = jval * scale / factor;
      }
      else if (PIPSisLT(solk, xlowk + factor * xuppj)) // this should be the lower bound of kprime
      {
         get_primal(original_vars, colj) = xuppj;
         get_primal(original_vars, colk) = solk - xuppj * factor;
         assert(PIPSisEQ(solk - xuppj * factor, xlowk));
      }
      else {
         // this shouldn't happen!!!
         assert(false);
      }
   }

   /* updating the dual solution for the removed column. The dual for column k is the same as column k', the dual for
    * column j is computed using the factor.
    */
   double& gammaj = getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, colj);
   double& phij = getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, colj);
   double& gammak = getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, colk);
   double& phik = getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, colk);
   gammaj = gammak * factor;
   phij = phik * factor;

   /* setting the upper and lower bound gaps for the parallel columns */
   double new_solj = get_primal(original_vars, colj);
   double new_solk = get_primal(original_vars, colk);
   if (xlowj != INF_NEG)
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, colj) = new_solj - xlowj;
   else
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, colj) = 0.0;
   if (xuppj != INF_POS)
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, colj) = xuppj - new_solj;
   else
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, colj) = 0.0;
   if (xlowk != INF_NEG)
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, colk) = new_solk - xlowk;
   else
      getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap, colk) = 0.0;

   if (xuppk != INF_POS)
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, colk) = xuppk - new_solk;
   else
      getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap, colk) = 0.0;

   assert(complementarySlackVariablesMet(original_vars, colj, postsolve_tol));
   assert(complementarySlackVariablesMet(original_vars, colk, postsolve_tol));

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
   const double coeff = row_storage.getRowCoefficientAtColumn(stored_row, col);

   /* set z/y of corresponding row such that c_i * delta_z // a_i * delta_y = +- diff_dual_bound */
   assert(!PIPSisZero(coeff));
   const double change_dual_row = is_upper_bound ? (diff_dual_bound / coeff) : (-diff_dual_bound / coeff);
   assert(PIPSisEQ(-coeff * change_dual_row, is_upper_bound ? -diff_dual_bound : diff_dual_bound));

   /* add -dz/dy * row to gamma/phi */
   /* store linking variable changes and allreduce them later except when using a row from D/B0 or D/Bl0 */
   auto& gamma = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
   auto& phi = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);

   /* linking rows not at root - so far we changed the slacks for the variable - missing is dual for the row and resulting corrections */
   if (distributed && !at_root_node && row.is_linking_row()) {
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
   getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col) = 0.0; /* gamma */
   getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = 0.0; /* phi */

   /* c - gamma + phi = 0 */
   if (!PIPSisZero(obj_coeff)) {
      if (PIPSisLT(obj_coeff, 0.0)) {
         assert(xupp != INF_POS);
         assert(PIPSisEQ(value, xupp));
         getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col) = -obj_coeff;
      } else {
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

/** Copy all variables associated with the row source to the row target. If sync == true, then source is assumed to only lie on a single process and
 * the values are communicated first. */
void StochPostsolver::copy_source_to_target(DistributedVariables& vars, const ROW_INDEX& source, const ROW_INDEX& target, bool sync) {
   assert_if_then(sync, PIPS_MPIgetSum(int(!source.is_empty())) == 1);
   if (target.is_equality()) {

      double source_dual = source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.equality_duals, source);

      if (sync)
         PIPS_MPIgetSumInPlace(source_dual);

      getSimpleVecFromRowStochVec(*vars.equality_duals, target) = source_dual;
   }
   else {
      double source_dual = source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.inequality_duals, source);
      double source_slack = source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.slacks, source);
      double source_slack_lower_bound_gap = source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap, source);
      double source_slack_upper_bound_gap = source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap, source);
      double source_slack_lower_bound_gap_dual =
            source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap_dual, source);
      double source_slack_upper_bound_gap_dual =
            source.is_empty() ? 0.0 : getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap_dual, source);

      if (sync) {
         PIPS_MPIgetSumInPlace(source_dual);
         PIPS_MPIgetSumInPlace(source_slack);
         PIPS_MPIgetSumInPlace(source_slack_lower_bound_gap);
         PIPS_MPIgetSumInPlace(source_slack_upper_bound_gap);
         PIPS_MPIgetSumInPlace(source_slack_lower_bound_gap_dual);
         PIPS_MPIgetSumInPlace(source_slack_upper_bound_gap_dual);
      }

      getSimpleVecFromRowStochVec(*vars.inequality_duals, target) = source_dual;

      getSimpleVecFromRowStochVec(*vars.slacks, target) = source_slack;
      getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap, target) = source_slack_lower_bound_gap;
      getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap, target) = source_slack_upper_bound_gap;

      getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap_dual, target) = source_slack_lower_bound_gap_dual;
      getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap_dual, target) = source_slack_upper_bound_gap_dual;
   }
}

/** Copy all variables associated with the column source to the column target. Source is assumed to lie on a single process and the values need to
 * be communicated. */
void StochPostsolver::copy_source_to_target(DistributedVariables& vars, const COL_INDEX& source, const COL_INDEX& target) {
   assert(PIPS_MPIgetSum(int(!source.is_empty())) == 1);

   double vals[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
   if (!source.is_empty()) {
      vals[0] = get_primal(vars, source);
      std::tie(vals[1], vals[2]) = get_primal_slacks(vars, source);
      std::tie(vals[3], vals[4]) = get_varbound_duals(vars, source);
   }

   PIPS_MPIsumArrayInPlace(vals, 5);

   auto& primal_target = get_primal(vars, target);
   auto [slack_lb_target, slack_ub_target] = get_primal_slacks(vars, target);
   const auto [dual_lb_target, dual_ub_target] = get_varbound_duals(vars, target);

   primal_target = vals[0];

   slack_lb_target.get() = vals[1];
   slack_ub_target.get() = vals[2];

   dual_lb_target.get() = vals[3];
   dual_ub_target.get() = vals[4];
}

/** Removes a row from all data structures. */
void StochPostsolver::deleteRow(DistributedVariables& vars, const ROW_INDEX& row) {
   /* Remove the appended row. The appended vector should be the last entry of the current original vector. */
   if (row.is_equality()) {
      assert(row.index() == getSimpleVecFromRowStochVec(*vars.equality_duals, row.node(), false).length() - 1);

      getSimpleVecFromRowStochVec(*vars.equality_duals, row.node(), false).remove_from_back(1);
   }
   else {
      assert(row.index() == getSimpleVecFromRowStochVec(*vars.inequality_duals, row.node(), false).length() - 1);

      /* Remove the appended row. */
      getSimpleVecFromRowStochVec(*vars.inequality_duals, row.node(), false).remove_from_back(1);
      getSimpleVecFromRowStochVec(*vars.slacks, row.node(), false).remove_from_back(1);
      getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap, row.node(), false).remove_from_back(1);
      getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap, row.node(), false).remove_from_back(1);
      getSimpleVecFromRowStochVec(*vars.slack_lower_bound_gap_dual, row.node(), false).remove_from_back(1);
      getSimpleVecFromRowStochVec(*vars.slack_upper_bound_gap_dual, row.node(), false).remove_from_back(1);
   }

   col_storage.remove_rows_from_back(row.system_type(), row.node(), 1);
}

/** Removes a column from all data structures. */
void StochPostsolver::deleteCol(DistributedVariables& vars, const COL_INDEX& col) {
   const int node = col.node();

   getSimpleVecFromColStochVec(*vars.primals, node).remove_from_back(1);
   getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap, node).remove_from_back(1);
   getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap, node).remove_from_back(1);
   getSimpleVecFromColStochVec(*vars.primal_lower_bound_gap_dual, node).remove_from_back(1);
   getSimpleVecFromColStochVec(*vars.primal_upper_bound_gap_dual, node).remove_from_back(1);

   row_storage.delete_columns_from_back(node, 1);
}

/** Postsolve a moved row. There are 3 cases:
 *  - source == EMPTY && target != EMPTY: a local row was moved to the B/D_0 block from another MPI process.
 *  - source != EMPTY && target != EMPTY: a linking row was moved to either the B/D_0 block on all processes or to a local [A/C_i B/D_i] block.
 *  - source != EMPTY && target == EMPTY: a linking row was moved to a local row on another MPI process.
 *
 * In the first case, we need not to do anything, just remove the target row. The process that moved the row from its local rows will be in case two
 * and add the row to its local rows. In the second case, we need to move the row. However, if target is local, source should be a linking row. Since
 * a linking row became a local row, we need to communicate our local values with the other processes. In the third case, we need to communicate with
 * the process that moved the row to its local rows.
 */
bool StochPostsolver::postsolveMovedRow(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == ROW_MOVED);

   /* If source is not empty, simply copy all values from target to source. */
   const auto [source, target] = get_row_index_values<2>(reduction_idx);
   bool sync_row_moving = false;

   /* Case 1. */
   if (source.is_empty() && !target.is_empty()) {
      /* This MPI call should match the assert_if call in Case 2, 'target.node() == -1'. */
      assert(PIPS_MPIisValueEqual(target.index()));
   }
   /* Case 2. */
   else if (!source.is_empty() && !target.is_empty())
   {
      assert(!target.is_linking_row());

      if (target.node() == -1)
      {
         /* If source is not a linking row, match the MPI call in Case 1. Else, each process should have moved the same source. */
         assert_if_then_else(!source.is_linking_row(), PIPS_MPIisValueEqual(target.index()), PIPS_MPIisValueEqual(source.index()));
         sync_row_moving = false;
      } else
      {
         /* Communicate the values to all other processes. The others should be in Case 3. */
         assert(source.is_linking_row());
         assert(PIPS_MPIisValueEqual(source.index()));
         sync_row_moving = true;
      }
   }
   /* Case 3. */
   else
   {
      assert(!source.is_empty() && target.is_empty());
      assert(source.is_linking_row());
      /* Match the MPI call in Case 2, else. */
      assert(PIPS_MPIisValueEqual(source.index()));
      sync_row_moving = true;
   }

   if (!source.is_empty())
   {
      /* Move the row back and mark it added. Not that copy_source_to_target switches target and source. */
      assert(was_removed(source));
      copy_source_to_target(original_vars, target, source, sync_row_moving);
      markRowAdded(source);
   }

   if (!target.is_empty())
   {
      /* Delete the old row and mark it removed. */
      assert(!was_removed(target));
      deleteRow(original_vars, target);
      markRowRemoved(target);
   }

   return true;
}

/** Postsolve a moved column. There are two cases:
 *  - source != EMPTY && target == EMPTY: a linking column was moved to a local column on another MPI process.
 *  - source != EMPTY && target != EMPTY: a linking column was moved to a local column on this process.
 *
 * Exactly one process will move the column from its local columns to the linking columns. This will happen synchornized.
 */
bool StochPostsolver::postsolve_moved_column(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == COL_MOVED);

   /* If source is not empty, simply copy all values from target to source. */
   const auto [source, target] = get_col_index_values<2>(reduction_idx);
   assert(!source.is_empty());

   /* Move the row back and mark it added. Note that copy_source_to_target switches target and source. */
   assert(was_removed(source));
   copy_source_to_target(original_vars, target, source);
   markColumnAdded(source);

   if (!target.is_empty()) {
      /* Delete the old col and mark it removed. */
      assert(!was_removed(target));
      deleteCol(original_vars, target);
      markColumnRemoved(target);
   }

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
   const auto [lb_old, ub_old, lb_new, ub_new, coeff] = get_double_values<5>(reduction_idx);
   (void)get_int_values<0>(reduction_idx);

   assert_if_then(!row.is_empty(), (row.system_type() == SystemType::INEQUALITY_SYSTEM) && !was_removed(row));
   assert(!was_removed(col));
   assert(!PIPSisZero(coeff) || coeff == NAN);
   assert(lb_new != INF_NEG || ub_new != INF_POS);
   assert(lb_new < ub_new);

   bool lower_bound_changed = (lb_new != INF_NEG);
   bool upper_bound_changed = (ub_new != INF_POS);

   const double x_val = get_primal(original_vars, col);
   auto [slack_lower, slack_upper] = get_primal_slacks(original_vars, col);
   auto [dual_lower, dual_upper] = get_varbound_duals(original_vars, col);
   auto [lambda, pi, z] = get_inequality_duals(original_vars, row);

   /* The row should have been removed after using it to tighten the column bounds. It became redundant, so its duals should be zero. */
   assert(lambda == 0.0);
   assert(pi == 0.0);
   assert(z == 0.0);

   double error_in_reduced_costs = 0.0;

   /* Lift the column bounds inferred by the singleton row. Adjust column slacks and set the bound duals to zero. Non-zero bound duals will be moved
    * to the row instead. The row might be empty, in that case, the row lives on another process and the we do not need to adapt the row's dual, this
    * is done on the respective process and communicated later. */
   if (lower_bound_changed) {
      assert(lb_old < lb_new && PIPSisLE(lb_new, x_val, postsolve_tol));

      if (lb_old == INF_NEG) {
         slack_lower.get() = 0.0;
         error_in_reduced_costs += dual_lower;
         dual_lower.get() = 0.0;
      }
      else {
         slack_lower.get() = x_val - lb_old;

         /* We do not move the dual if the error introduced by reverting the slack change is small. */
         if (!PIPSisZero(slack_lower * dual_lower, postsolve_tol)) {
            error_in_reduced_costs += dual_lower;
            dual_lower.get() = 0.0;
         }
      }
      assert(PIPSisZero(dual_lower * slack_lower, postsolve_tol));
   }

   /* Same but for the upper bound change. */
   if (upper_bound_changed) {
      assert(PIPSisLE(x_val, ub_new, postsolve_tol) && ub_new < ub_old);

      if (ub_old == INF_POS) {
         slack_upper.get() = 0.0;
         error_in_reduced_costs -= dual_upper;
         dual_upper.get() = 0.0;
      }
      else {
         slack_upper.get() = ub_old - x_val;

         /* We do not move the dual if the error introduced by reverting the slack change is small. */
         if (!PIPSisZero(slack_upper * dual_upper, postsolve_tol)) {
            error_in_reduced_costs -= dual_upper;
            dual_upper.get() = 0.0;
         }
      }
      assert(PIPSisZero(dual_upper * slack_upper, postsolve_tol));
   }

   /* If this was our row and the error is non-zero, correct optimality conditions and reduced costs. */
   if (!row.is_empty() && !PIPSisZero(error_in_reduced_costs)) {

      /* we use the coeff * dual_singleton_row to balance the error in the reduced costs */
      const double diff_dual_row = error_in_reduced_costs / coeff;

      addIneqRowDual(z, lambda, pi, diff_dual_row);
      assert(PIPSisEQ(diff_dual_row * coeff, error_in_reduced_costs, postsolve_tol));
   }
   return true;
}

/** We have given a singleton column y and its row a'x:
 *
 * d y + a'x = b, l_y <= y <= u_y.
 *
 * In presolve, we noted that y is implied free, e.g.
 *
 *   [min{(b - a'x) / d}; max{(b - a'x) / d}] \subset [l_y, u_y]
 *
 * We thus substituted the y with a'x, as in postsolve we can always recover y's value (and will be guaranteed it is within its bounds).
 *
 * On the primal side, we reintroduce the y and its row and recover y's value and set its slacks correctly.
 * On the dual side, we need to fulfill reduced costs of the newly introduced row. As y transferred its (potentially nonzero) objective to x_i via the
 * row, we should be able to simply compute the rows dual via y's objective and coefficient. The x_i's duals should be compensated automatically by
 * the change in x_i's objectives.
 */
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
      getSimpleVecFromRowStochVec(*padding_origrow_equality, row) = PADDING_UNTOUCHED;
   else
      getSimpleVecFromRowStochVec(*padding_origrow_inequality, row) = PADDING_UNTOUCHED;

   const double dual_value_row = obj_coeff / col_coeff;

   assert_if_then (row.is_linking_row(), PIPS_MPIisValueEqual(dual_value_row));

   /* set duals of row depending on equality/inequality row */
   if (row.is_equality()) {
      getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) = dual_value_row;
      assert(PIPSisZero(obj_coeff - getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) * col_coeff, postsolve_tol));
   } else {
      auto [t, u, s] = get_inequality_slacks(original_vars, row);
      /* cupp == clow so slacks must be zero close to zero */
      t.get() = 0.0;
      u.get() = 0.0;
      s.get() = 0.0;

      /* set dual */
      auto [lambda, pi, z] = get_inequality_duals(original_vars, row);

      set_inequality_row_dual(z.get(), lambda.get(), pi.get(), dual_value_row);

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
      getSimpleVecFromColStochVec(*padding_origcol, col) = PADDING_UNTOUCHED;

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

   assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_upper_bound_gap_dual, col2), postsolve_tol));
   assert(PIPSisZero(getSimpleVecFromColStochVec(*original_vars.primal_lower_bound_gap_dual, col2), postsolve_tol));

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
      auto& dual_row1 = get_equality_dual(original_vars, row1);
      auto& dual_row2 = get_equality_dual(original_vars, row2);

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
      auto [lambda_row1, pi_row1, z_row1] = get_inequality_duals(original_vars, row1);
      auto [lambda_row2, pi_row2, z_row2] = get_inequality_duals(original_vars, row2);

      assert(PIPSisZero(z_row2));
      assert(PIPSisZero(pi_row2));
      assert(PIPSisZero(lambda_row2));

      /* bound duals */
      auto [gamma_col1, phi_col1] = get_varbound_duals(original_vars, col1);
      auto [gamma_col2, phi_col2] = get_varbound_duals(original_vars, col2);

#ifndef NDEBUG
      assert(PIPSisZero(gamma_col2));
      assert(PIPSisZero(phi_col2));
      assert(PIPSisZero(z_row1 - lambda_row1 + pi_row1, postsolve_tol));
      assert(PIPSisZero(z_row2 - lambda_row2 + pi_row2, postsolve_tol));

      assert(PIPSisZero((obj_col1 + scalar * obj_col2) - coeff_col1 * z_row1 - gamma_col1 + phi_col1, postsolve_tol));
      const double gamma_col1_old = gamma_col1;
      const double phi_col1_old = phi_col1;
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
         (*phi_changes)[col2_idx] = -std::min(0.0, row2_bound_duals);
         outdated_linking_vars = true;

         assert(PIPSisZero(obj_col2 - coeff_col2 * z_row2 - (gamma_col2 + (*gamma_changes)[col2_idx]) +
               (phi_col2 + (*phi_changes)[col2_idx]),
            postsolve_tol));
      } else {
         gamma_col2.get() = std::max(0.0, row2_bound_duals);
         phi_col2.get() = -std::min(0.0, row2_bound_duals);

         assert(PIPSisZero(obj_col2 - coeff_col2 * z_row2 - gamma_col2 + phi_col2, postsolve_tol));
      }

      if (local_linking_col1) {
         const int col1_idx = col1.index();
         (*gamma_changes)[col1_idx] = (factor_row1 - 1) * gamma_col1;
         (*phi_changes)[col1_idx] = (factor_row1 - 1) * phi_col1;
         outdated_linking_vars = true;

         assert(PIPSisZero(obj_col1 - coeff_col1 * z_row1 - (gamma_col1 + (*gamma_changes)[col1_idx]) +
               (phi_col1 + (*phi_changes)[col1_idx]),
            postsolve_tol));
      } else {
         gamma_col1 *= factor_row1;
         phi_col1 *= factor_row1;

         assert(PIPSisZero(obj_col1 - coeff_col1 * z_row1 - gamma_col1 + phi_col1, postsolve_tol));
      }

      assert(PIPSisZero(obj_col1 - coeff_col1 * z_row1 - gamma_col1_old * factor_row1 + phi_col1_old * factor_row1,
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
      if (xlow_col1 == INF_NEG || !PIPSisZero(gamma_col1_old * v_col1, postsolve_tol)) {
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

      if (xupp_col1 == INF_POS || !PIPSisZero(phi_col1_old * w_col1, postsolve_tol)) {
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

/** Postsolve an empty row. Simply set its dual values to 0.0 and its slacks to -lhs/rhs. */
bool StochPostsolver::postsolve_empty_row(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == EMPTY_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [lhs, rhs] = get_double_values<2>(reduction_idx);

   markRowAdded(row);

   if (row.is_equality()) {
      get_equality_dual(original_vars, row) = 0.0;
   }
   else {
      auto [lambda, pi, z] = get_inequality_duals(original_vars, row);
      lambda.get() = 0.0;
      pi.get() = 0.0;
      z.get() = 0.0;

      /* Cx = s, s - lhs = t, rhs - s = u */
      auto [t, u, s] = get_inequality_slacks(original_vars, row);
      s.get() = 0.0;
      t.get() = (lhs == INF_NEG) ? 0.0 : -lhs;
      u.get() = (rhs == INF_POS) ? 0.0 : rhs;
   }

   return true;
}

/** Postsolve operation for notify_forcing row.
 *
 * Undo the bound changes implied by a forcing row. Assumes that the row as well as all of its columns have been added before.
 *
 * When undoing a forcing row bound rightening, we are lifting bounds of columns with potentially non-zero dual values. The forcing row needs
 * to compensate for this, as the forcing row is tight in bound lifting direction. */
bool StochPostsolver::postsolve_forcing_row(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == FORCING_ROW);

   const auto [row] = get_row_index_values<1>(reduction_idx);
   const auto [index_stored_row, lower_bound_forcing] = get_int_values<2>(reduction_idx);

   assert(!row.is_empty());
   assert(!was_removed(row));

   /* A forcing root node row must have been processed by all MPI processes simultaneously. */
   assert_if_then(row.node() == -1, PIPS_MPIisValueEqual(row.index()));

   const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, row.node(), index_stored_row, row.is_linking_row());

   /* If the columns in the forcing row have non-zero duals for their lifted bounds, we need to compensate these to not violate the reduced costs
    *   Qx + c - ATy - CTz - gamma + phi = 0.
    * We need to figure out how much we need to change the row's dual y/z (which is 0.0 currently) to (over-)compensate each of its column's bound
    * duals. This is given as the maximum of all duals divided by the row coefficients:
    *
    * If the row's lower bound was forcing, so max{a'x} = lhs, then for each column i
    *  - if a_i > 0.0, x_i was fixed to u_i and gamma_i needs to become 0.0; we have y/z >= gamma_i / |a_i|
    *  - if a_i < 0.0, x_i was fixed to l_i and phi_i needs to become 0.0; we have y/z >= phi_i / |a_i|
    * If the row's upper bound was foxing, so min{a'x} = rhs, then
    *  - if a_i > 0.0, x_i was fixed to l_i and phi_i needs to become 0.0; we have y/z <= -phi_i / |a_i|
    *  - if a_i < 0.0, x_i was fixed to u_i and gamma_i needs to become 0.0; we have y/z <= -gamma_i / |a_i|
    *
    * If lower_bound_forcing == true, we compute as the row's new dual
    *   y/z = max(max{gamma_i / |a_i|, a_i > 0.0}, max{phi_i / |a_i|, a_i < 0.0})
    * For lower_bound_forcing == false, we instead compute
    *   y/z = -max(max{phi_i / |a_i|, a_i > 0.0}, max{gamma_i / |a_i|, a_i < 0.0})
    *
    */
   auto& gamma = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
   auto& phi = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);
   double row_dual;

   if (lower_bound_forcing)
      row_dual = row_storage.max_row_ratio(stored_row, gamma, phi);
   else
      row_dual = -row_storage.max_row_ratio(stored_row, phi, gamma);

   /* Adjust the row's dual values. */
   if (row.is_equality()) {
      get_equality_dual(original_vars, row) = row_dual;
   }
   else {
      /* Set dual multipliers z = lambda - pi. */
      auto [lambda, pi, z] = get_inequality_duals(original_vars, row);
      if (row_dual > 0.0) {
         lambda.get() = row_dual;
         pi.get() = 0.0;
         z.get() = row_dual;
      }
      else {
         lambda.get() = 0.0;
         pi.get() = -row_dual;
         z.get() = row_dual;
      }
   }

   /* Finally, compensate the column bound duals. Substract row * dual from the row's column duals. */
   if (row.node() == -1)
      row_storage.axpyAtRowPosNeg(1.0, &phi, nullptr, &gamma, nullptr, row_dual, stored_row);
   else {
      row_storage.axpyAtRowPosNeg(1.0, &phi, &(*phi_changes), &gamma, &(*gamma_changes), row_dual, stored_row);
      outdated_linking_vars = true;
   }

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

/** Give a column with non-zero lower/upper bound dual, shift the dual to the given row and adjust all duals of the columns in the row respectively to
 * still fulfill the reduced cost equation.
 * @note: changes in linking variable duals are being buffered and will need to be synchronized with a LINKING_VARS_SYNC_EVENT later.
 * @note: the column cannot be empty.
 * @note: row might be empty on all but one processes (in case the row is local to a process).
 * @note: If row is a linking row/in B0/D0, all processes need to be calling this function at the same time.
 *
 * TODO: we could also allow empty columns with linking rows if we are shifting the dual of a local variable to a linking row.
 */
void StochPostsolver::shift_dual_from_column_to_row(
      DistributedVariables& original_vars, const COL_INDEX& col, const ROW_INDEX& row, int index_stored_row, BoundChangeType type) {
   assert(!col.is_empty());
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));
   assert_if_then(row.node() == -1, PIPS_MPIisValueEqual(row.index()));
   const bool at_root_node = row.is_empty() ? false : row.node() == -1 && col.is_linking_col();

   /* If the row is not on this process, then do nothing. The dual will be compensated by another process and comunicated later. */
   if (row.is_empty() || nodeIsDummy(row.node()))
      return;

   assert(index_stored_row >= 0);

   /* Here, either each process knows the same row, or, the row is local to this process. */
   const ROW_INDEX stored_row(SystemType::EQUALITY_SYSTEM, row.node(), index_stored_row, row.is_linking_row());
   const double coeff = row_storage.getRowCoefficientAtColumn(stored_row, col);
   assert(!PIPSisZero(coeff));

   /* gamma, phi */
   auto [dual_lower, dual_upper] = get_varbound_duals(original_vars, col);

   /* In the reduced costs we have
    *   -c_i * z // -a_i * y -gamma + phi = 0
    * and need
    *   -c_i * (z + delta_z) = 0
    * <=>
    *   -c_i z + -c_i delta_z = 0
    * <=>
    *   gamma - phi = c_i delta_z
    */
   double dual_bound_redcost = type == BoundChangeType::UPPER ? dual_upper : -dual_lower;

   /* set z/y of corresponding row such that c_i * delta_z // a_i * delta_y = -dual_bound_redcost */
   const double change_dual_row = -dual_bound_redcost / coeff;
   assert(PIPSisEQ(coeff * change_dual_row, -dual_bound_redcost));

   /* add -dz/dy * row to gamma/phi */
   /* store linking variable changes and allreduce them later except when using a row from D/B0 or D/Bl0 */
   auto& gamma = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_lower_bound_gap_dual);
   auto& phi = dynamic_cast<DistributedVector<double>&>(*original_vars.primal_upper_bound_gap_dual);

   // TODO: reintroduce this.
   // /* linking rows not at root - so far we changed the slacks for the variable - missing is dual for the row and resulting corrections */
   // if (!at_root_node && row.is_linking_row()) {
   //    if (row.is_equality()) {
   //       (*y_changes)[row.index()] += change_dual_row;
   //       outdated_equality_linking_rows = true;
   //    }
   //    else {
   //       (*z_changes)[row.index()] += change_dual_row;
   //       outdated_inequality_linking_rows = true;
   //    }
   //    return true;
   // }

   /* Buffer the changes to linking variables duals if this is not B0/D0 or a linking row processed by all processes at once. */
   if (distributed && !at_root_node) {
      row_storage.axpyAtRowPosNeg(1.0, &phi, &(*phi_changes), &gamma, &(*gamma_changes), change_dual_row, stored_row);
      outdated_linking_vars = true;
   }
   else
      row_storage.axpyAtRowPosNeg(1.0, &phi, nullptr, &gamma, nullptr, change_dual_row, stored_row);

   /* Adjust the row dual. */
   if (row.is_inequality()) {
      double& z = getSimpleVecFromRowStochVec(*original_vars.inequality_duals, row);
      double& lambda = getSimpleVecFromRowStochVec(*original_vars.slack_lower_bound_gap_dual, row);
      double& pi = getSimpleVecFromRowStochVec(*original_vars.slack_upper_bound_gap_dual, row);

      addIneqRowDual(z, lambda, pi, change_dual_row);
   }
   else
      getSimpleVecFromRowStochVec(*original_vars.equality_duals, row) += change_dual_row;
}

/** Undo a dual bound tightening.
 *
 * If the tightening row is empty, the column got fixed to its bound. Simply update the column slack. The bound dual should already be zero.
 *
 * If the tightening row is non-empty, this is a strict dual tightening and the column might have non-zero dual for the to-be-lifted bound dual. In
 * this case, we know that the tightening row is tight and can become basic. So, we column bound dual to the row's dual and adjust the respective
 * column bound duals of all columns in the row. */
bool StochPostsolver::postsolve_dual_tightened_column(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == DUAL_TIGHTENED_COLUMN);

   auto [bound_old, bound_new] = get_double_values<2>(reduction_idx);
   auto [col] = get_col_index_values<1>(reduction_idx);
   auto [implying_row] = get_row_index_values<1>(reduction_idx);
   auto [bound_change_type_int, index_stored_row] = get_int_values<2>(reduction_idx);

   assert(bound_change_type_int == 0 || bound_change_type_int == 1);
   BoundChangeType bound_change_type(static_cast<BoundChangeType>(bound_change_type_int));

   assert(!col.is_empty());

   /* Update the column slacks of the tightened column. A linking column should have been tightened by all processes at once. */
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   auto primal = get_primal(original_vars, col);
   auto [slack_lower, slack_upper] = get_primal_slacks(original_vars, col);

   if (bound_change_type == BoundChangeType::UPPER) {
      assert(PIPSisLEFeas(primal, bound_old));
      slack_upper.get() = (bound_old == INF_POS) ? 0.0 : bound_old - primal;
   }
   else {
      assert(PIPSisLEFeas(bound_old, primal));
      slack_lower.get() = (bound_old == INF_NEG) ? 0.0 : primal - bound_old;
   }

   auto [dual_lower, dual_upper] = get_varbound_duals(original_vars, col);

   /* For a dual fixing, the bound dual should be zero. */
   auto& bound_dual = (bound_change_type == BoundChangeType::UPPER) ? dual_upper : dual_lower;
   assert_if_then(implying_row.is_empty(), PIPSisZero(bound_dual));

   /* We stored -1 as the index of a non-local implying row. */
   if (!PIPSisZero(bound_dual))
      shift_dual_from_column_to_row(original_vars, col, implying_row, index_stored_row, bound_change_type);

   assert(complementarySlackVariablesMet(original_vars, col, postsolve_tol));
   return true;
}

/** Postsolve an aggregation col2 = scalar col1 + constant.
 *
 * We need to:
 *  - use the aggregation row to compensate for the reduced cost change in col1
 *  - set the bound duals for col2 to fullfill reduced costs
 *  - set lower upper bound slacks for col2
 *
 * We have for col1 after the aggregation, with c_i being the column's cost, y being the equality duals, z, the inequality duals, a_i column i in the
 * equality and d_i column i in the inequality matrix, gamma_i and phi_i the column's lower and upper bound duals:
 *
 *   c_1 - a_1'y - d_1'z + scalar * (c_2 - a_2'y - d_2'z) - gamma_1 + phi_1 = 0.
 *
 * The dual of the aggregation row i, y_i is zero here. Reversing the aggregation leaves us with two rows in the reduced costs
 *
 *   c_1 - a_1'y - d_1'z - gamma_1 + phi_1 = -scalar * (c_2 - a_2'y - d_2'z)
 *
 * and
 *
 *   c_2 - a_2'y - d_2'z - gamma_2 + phi_2 != 0.
 *
 * The aggregation row is a_i1 col1 + a_i2 col2 = b_i and we use it to compensate the reduced costs in col1 by setting
 *
 *   -a_i1 y_i = scalar * (c_2 - a_2'y - d_2'z) <=> y_i = scalar / -a_i1 * (c_2 - a_2'y - d_2'z)
 *
 * and with scalar = -a_i1 / a_i2
 *
 *   y_i = 1 / a_i2 (c_2 - a_2'y - d_2'z).
 *
 * this gives us for col2's reduced costs:
 *
 *   c_2 - a_2'y - d_2'z - gamma_2 + phi_2 - y_i a_i2 = c_2 - a_2'y - d_2'z - gamma_2 + phi_2 - 1 / a_i2 (c_2 - a_2'y - d_2'z) * a_i2 = -gamma_2 +
 * phi_2 = 0
 *
 * and we set col2's bound duals to zero.
 *
 * After this, we might need to revert bound changes implied by the aggregation. This is done by the propagation postsolve.
 */
bool StochPostsolver::postsolve_aggregation(DistributedVariables& original_vars, int reduction_idx) {
   assert(reductions.at(reduction_idx) == AGGREGATION);

   auto [aggr_row] = get_row_index_values<1>(reduction_idx);
   auto [col1, col2] = get_col_index_values<2>(reduction_idx);
   auto [col2_stored_index, aggr_row_stored_index] = get_int_values<2>(reduction_idx);
   auto [lb2, ub2, obj2, scalar, constant] = get_double_values<5>(reduction_idx);

   assert(was_removed(col2));
   assert(was_removed(aggr_row));
   markColumnAdded(col2);
   markRowAdded(aggr_row);

   /* We aggregated col2 = scalar col1 + constant */
   const double val_col2 = scalar * get_primal(original_vars, col1) + constant;
   assert(PIPSisLE(lb2, val_col2, postsolve_tol) && PIPSisLE(val_col2, ub2, postsolve_tol));

   /* Set primal value and slacks. */
   get_primal(original_vars, col2) = val_col2;

   auto [slack_lower, slack_upper] = get_primal_slacks(original_vars, col2);
   slack_lower.get() = (lb2 == INF_NEG) ? 0.0 : val_col2 - lb2;
   slack_upper.get() = (ub2 == INF_POS) ? 0.0 : ub2 - val_col2;
   auto [dual_lower, dual_upper] = get_varbound_duals(original_vars, col2);
   dual_lower.get() = 0.0;
   dual_upper.get() = 0.0;

   /* Set the row's dual to 0 initially (for the dot product with the stored column). */
   get_equality_dual(original_vars, aggr_row) = 0.0;

   /* We compute the change in the reduced cost vector, use the aggregation row to translate compensate for it, and adjust the column duals of col2 to
    * compensate again. */
   COL_INDEX col2_stored(col2.node(), col2_stored_index);
   ROW_INDEX aggr_row_stored(SystemType::EQUALITY_SYSTEM, aggr_row.node(), aggr_row_stored_index, aggr_row.is_linking_row());

   /* Adjust inequality slacks from reverting col2 = scalar col1 + constant, the slacks change by coef * constant. For linking rows we have to store
    * the slack changes if they are not happening in the root node */
   if (col2.is_linking_col())
      col_storage.axpyAtCol(1.0, nullptr, &dynamic_cast<DistributedVector<double>&>(*original_vars.slacks), nullptr, nullptr, constant, col2_stored);
   else {
      outdated_inequality_linking_rows = true;
      col_storage.axpyAtCol(
            1.0, nullptr, &dynamic_cast<DistributedVector<double>&>(*original_vars.slacks), nullptr, s_changes.get(), constant, col2_stored);
   }

   const double change_red_costs_col1 =
         (obj2 - col_storage.multColTimesVec(col2_stored, dynamic_cast<const DistributedVector<double>&>(*original_vars.equality_duals),
                       dynamic_cast<const DistributedVector<double>&>(*original_vars.inequality_duals)));

   const double coef2_aggr_row = row_storage.getRowCoefficientAtColumn(aggr_row_stored, col2);

   /* Set the dual of aggr_row to compensate the reduced costs. */
   get_equality_dual(original_vars, aggr_row) = change_red_costs_col1 / coef2_aggr_row;

   assert(complementarySlackVariablesMet(original_vars, col1, postsolve_tol));
   assert(complementarySlackVariablesMet(original_vars, col2, postsolve_tol));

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

      /* Adjust linking variable bound duals to not be dual sub-optimal. */
      if (linking_gamma[i] > 0.0 && linking_phi[i] > 0.0) {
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
}

void StochPostsolver::set_inequality_row_dual(double& z, double& lambda, double& pi, double value) const {
   z = 0.0;
   lambda = 0.0;
   pi = 0.0;

   addIneqRowDual(z, lambda, pi, value);
}

bool StochPostsolver::sameNonZeroPatternDistributed(const DistributedVector<double>& vec) const {
   assert(vec.first);

   if (!sameNonZeroPatternDistributed(dynamic_cast<const DenseVector<double>&>(*vec.first)))
      return false;

   if (vec.last) {
      if (!sameNonZeroPatternDistributed(dynamic_cast<const DenseVector<double>&>(*vec.last)))
         return false;
   }
   return true;
}

bool StochPostsolver::sameNonZeroPatternDistributed(const DenseVector<double>& vec) {
   std::vector<double> v(vec.elements(), vec.elements() + vec.length());

   bool result = true;

   for (double& i : v) {
      if (!PIPSisZero(i))
         i = 1.0;
   }

   const std::vector<double> ref_vec(v.begin(), v.end());

   PIPS_MPIminArrayInPlace(v);

   for (unsigned i = 0; i < v.size(); ++i) {
      if (v[i] != ref_vec[i]) {
         result = false;
      }
   }

   return PIPS_MPIgetLogicAnd(result);
}

/** Using the padding vectors, match reduced variables to presolved variables. Reduced variables live in the reduced problem space, after
 * shrinking the presolved problem. Presolved variables are the variable vectors after presolve and may contain, additionally to (potentially
 * deleted) original variables, variables added during presolve. */
void StochPostsolver::set_presolved_vars_from_reduced(const DistributedVariables& reduced_vars, DistributedVariables& presolved_vars) const {
   const double nan = std::nan("");

   if (transformed_inequalities_to_equalities) {
      /* If inequalites were transformed into equalities + slack variable after presolve, then each row lhs <= c'x <= rhs became an equality with
       * c'x - s = 0 and lhs <= s <= rhs. To revert this, we will need to, e.g., use the first part of lhs/rhs to set the presolved values of x and
       * the second part of lhs/rhs to set the presolved values of s (the row slack).
       *
       * There is one complication: as the inequality matrix C looks like
       *
       * D0
       * C1   D1
       * C2        D2
       * .             .
       * .                .
       * .                   .
       * CN                       DN
       * DL_0 DL_1 DL_2  . . . . DL_N
       *
       * the actual is transformed matrix (writing Si for the corresponding diagonal matrix of slack variables)
       *
       * D0   S0
       * D0
       * C1            D1   S1
       * C2                    D2   S2
       * .                              .
       * .                                 .
       * .                                    .
       * CN                                      DN  SN
       * DL_0    SN+1  DL_1    DL_2     .  .  . DL_N
       *
       * So both, S0 and SN+1 get appended to the linking variable block. This means that, when splitting e.g. the values of x', the transformed
       * variables into the presolved x and s values, we have to identify x0' = [x0 s0 sN+1]. This transformation is being accounted for in the
       * overload of set_presolved_values_from_reduced. If the reduced vector does not have a linking part (e.g. its 'last' member is NULL), then we
       * assume x0' = [x0 s0 sN+1] else, we identify x0' = [x0 s0] xN+1' = [xN+1' sN+1'].
       */

      /* x and s from x */
      const auto& x_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primals);
      assert(reduced_vars.slacks->length() == 0);

      auto& x_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primals);
      auto* s_pres = dynamic_cast<DistributedVector<double>*>(presolved_vars.slacks.get());
      x_pres.setToConstant(nan);
      s_pres->setToConstant(nan);

      set_presolved_values_from_reduced(x_reduced, x_pres, *padding_origcol, s_pres, padding_origrow_inequality.get());

      /* y and z together from z */
      const auto& y_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.equality_duals);
      assert(reduced_vars.inequality_duals->length() == 0);

      auto& y_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.equality_duals);
      auto* z_pres = dynamic_cast<DistributedVector<double>*>(presolved_vars.inequality_duals.get());
      y_pres.setToConstant(nan);
      z_pres->setToConstant(nan);

      set_presolved_values_from_reduced(y_reduced, y_pres, *padding_origrow_equality, z_pres, padding_origrow_inequality.get());

      /* v and t from v */
      const auto& v_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap);
      assert(reduced_vars.slack_lower_bound_gap->length() == 0);

      auto& v_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_lower_bound_gap);
      auto* t_pres = dynamic_cast<DistributedVector<double>*>(presolved_vars.slack_lower_bound_gap.get());
      v_pres.setToConstant(nan);
      t_pres->setToConstant(nan);

      set_presolved_values_from_reduced(v_reduced, v_pres, *padding_origcol, t_pres, padding_origrow_inequality.get());

      /* w and u from w */
      const auto& w_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap);
      assert(reduced_vars.slack_upper_bound_gap->length() == 0);

      auto& w_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_upper_bound_gap);
      auto* u_pres = dynamic_cast<DistributedVector<double>*>(presolved_vars.slack_upper_bound_gap.get());
      w_pres.setToConstant(nan);
      u_pres->setToConstant(nan);

      set_presolved_values_from_reduced(w_reduced, w_pres, *padding_origcol, u_pres, padding_origrow_inequality.get());

      /* gamma and lambda from gamma */
      const auto& gamma_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap_dual);
      assert(reduced_vars.slack_lower_bound_gap_dual->length() == 0);

      auto& gamma_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_lower_bound_gap_dual);
      auto* lambda_pres = dynamic_cast<DistributedVector<double>*>(presolved_vars.slack_lower_bound_gap_dual.get());
      gamma_pres.setToConstant(nan);
      lambda_pres->setToConstant(nan);

      set_presolved_values_from_reduced(gamma_reduced, gamma_pres, *padding_origcol, lambda_pres, padding_origrow_inequality.get());

      /* phi and pi from phi */
      const auto& phi_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap_dual);
      assert(reduced_vars.slack_upper_bound_gap_dual->length() == 0);

      auto& phi_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_upper_bound_gap_dual);
      auto* pi_pres = dynamic_cast<DistributedVector<double>*>(presolved_vars.slack_upper_bound_gap_dual.get());
      phi_pres.setToConstant(nan);
      pi_pres->setToConstant(nan);

      set_presolved_values_from_reduced(phi_reduced, phi_pres, *padding_origcol, pi_pres, padding_origrow_inequality.get());
   }
   else {
      /* x */
      const auto& x_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primals);
      auto& x_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primals);
      x_pres.setToConstant(nan);
      set_presolved_values_from_reduced(x_reduced, x_pres, *padding_origcol);

      /* s */
      const auto& s_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slacks);
      auto& s_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.slacks);
      s_pres.setToConstant(nan);
      set_presolved_values_from_reduced(s_reduced, s_pres, *padding_origrow_inequality);

      /* y */
      const auto& y_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.equality_duals);
      auto& y_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.equality_duals);
      y_pres.setToConstant(nan);
      set_presolved_values_from_reduced(y_reduced, y_pres, *padding_origrow_equality);

      /* z */
      const auto& z_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.inequality_duals);
      auto& z_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.inequality_duals);
      z_pres.setToConstant(nan);
      set_presolved_values_from_reduced(z_reduced, z_pres, *padding_origrow_inequality);

      /* v */
      const auto& v_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap);
      auto& v_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_lower_bound_gap);
      v_pres.setToConstant(nan);
      set_presolved_values_from_reduced(v_reduced, v_pres, *padding_origcol);

      /* gamma */
      const auto& gamma_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_lower_bound_gap_dual);
      auto& gamma_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_lower_bound_gap_dual);
      gamma_pres.setToConstant(nan);
      set_presolved_values_from_reduced(gamma_reduced, gamma_pres, *padding_origcol);

      /* w */
      const auto& w_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap);
      auto& w_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_upper_bound_gap);
      w_pres.setToConstant(nan);
      set_presolved_values_from_reduced(w_reduced, w_pres, *padding_origcol);

      /* phi */
      const auto& phi_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.primal_upper_bound_gap_dual);
      auto& phi_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.primal_upper_bound_gap_dual);
      phi_pres.setToConstant(nan);
      set_presolved_values_from_reduced(phi_reduced, phi_pres, *padding_origcol);

      /* t */
      const auto& t_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_lower_bound_gap);
      auto& t_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.slack_lower_bound_gap);
      t_pres.setToConstant(nan);
      set_presolved_values_from_reduced(t_reduced, t_pres, *padding_origrow_inequality);

      /* lambda */
      const auto& lambda_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_lower_bound_gap_dual);
      auto& lambda_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.slack_lower_bound_gap_dual);
      lambda_pres.setToConstant(nan);
      set_presolved_values_from_reduced(lambda_reduced, lambda_pres, *padding_origrow_inequality);

      /* u */
      const auto& u_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_upper_bound_gap);
      auto& u_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.slack_upper_bound_gap);
      u_pres.setToConstant(nan);
      set_presolved_values_from_reduced(u_reduced, u_pres, *padding_origrow_inequality);

      /* pi */
      const auto& pi_reduced = dynamic_cast<const DistributedVector<double>&>(*reduced_vars.slack_upper_bound_gap_dual);
      auto& pi_pres = dynamic_cast<DistributedVector<double>&>(*presolved_vars.slack_upper_bound_gap_dual);
      pi_pres.setToConstant(nan);
      set_presolved_values_from_reduced(pi_reduced, pi_pres, *padding_origrow_inequality);
   }
}

bool StochPostsolver::allVariablesSet(const DistributedVariables& vars) const {
   bool all_set = true;

   /* x */
   if (vars.primals->is_nan()) {
      if (my_rank == 0)
         std::cout << "x not all set" << "\n";
      all_set = false;
   }

   /* s */
   if (vars.slacks->is_nan()) {
      if (my_rank == 0)
         std::cout << "s not all set" << "\n";
      all_set = false;
   }

   /* y */
   if (vars.equality_duals->is_nan()) {
      if (my_rank == 0)
         std::cout << "y not all set" << "\n";
      all_set = false;
   }

   /* z */
   if (vars.inequality_duals->is_nan()) {
      if (my_rank == 0)
         std::cout << "z not all set" << "\n";
      all_set = false;
   }

   /* v */
   if (vars.primal_lower_bound_gap->is_nan()) {
      if (my_rank == 0)
         std::cout << "v not all set" << "\n";
      all_set = false;
   }

   /* gamma */
   if (vars.primal_lower_bound_gap_dual->is_nan()) {
      if (my_rank == 0)
         std::cout << "gamma not all set" << "\n";
      all_set = false;
   }

   /* w */
   if (vars.primal_upper_bound_gap->is_nan()) {
      if (my_rank == 0)
         std::cout << "w not all set" << "\n";
      all_set = false;
   }

   /* phi */
   if (vars.primal_upper_bound_gap_dual->is_nan()) {
      if (my_rank == 0)
         std::cout << "phi not all set" << "\n";
      all_set = false;
   }

   /* t */
   if (vars.slack_lower_bound_gap->is_nan()) {
      if (my_rank == 0)
         std::cout << "t not all set" << "\n";
      all_set = false;
   }

   /* lambda */
   if (vars.primal_upper_bound_gap_dual->is_nan()) {
      if (my_rank == 0)
         std::cout << "phi not all set" << "\n";
      all_set = false;
   }

   /* u */
   if (vars.slack_upper_bound_gap->is_nan()) {
      if (my_rank == 0)
         std::cout << "u not all set" << "\n";
      all_set = false;
   }

   /* pi */
   if (vars.slack_upper_bound_gap_dual->is_nan()) {
      if (my_rank == 0)
         std::cout << "pi not all set" << "\n";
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
   assert(!row.is_equality());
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

/** Given one reduced vector z, set x and y using the padding patterns (y may be NULL here). There are two cases:
 *
 * Either, the first and second presolved vectors x, y got appended like
 *
 * x_first       y_first       x_first      z_first
 *   x_child0      y_child0    y_first        z_child0
 *   x_child1  +   y_child1  =   x_child0 =   z_child1
 *      ..            ..         y_child0        ..
 *   x_childN      y_childN         ..        z_childN
 * x_last        y_last          x_childN   z_last
 *                               y_childN
 *                            x_last
 *                            y_last
 *
 * or, the reduced vector does not have a 'last' part. In this case, x also cannot have a last part and the transformation is given as
 *
 * x_first       y_first       x_first       z_first
 *   x_child0      y_child0    y_first         z_child0
 *   x_child1  +   y_child1  = y_last      =   z_child1
 *      ..            ..         x_child0          ..
 *   x_childN      y_childN      y_child0      z_childN
 *               y_last             ..
 *                               x_childN
 *                               y_childN
 *
 * (see also the comment in set_presolved_vars_from_reduced further up).
 */
template <typename T>
void StochPostsolver::set_presolved_values_from_reduced(const DistributedVector<T>& z, DistributedVector<T>& x,
      const DistributedVector<int>& x_padding, DistributedVector<T>* y, const DistributedVector<int>* y_padding) const {

   assert_iff(y == nullptr, y_padding == nullptr);

   /* First and last of presolved_first and presolved_second from reduced. */
   if (y == nullptr) {
      set_presolved_values_from_reduced(dynamic_cast<const DenseVector<T>*>(z.first.get()), dynamic_cast<const DenseVector<T>*>(z.last.get()),
            dynamic_cast<DenseVector<T>*>(x.first.get()), dynamic_cast<const DenseVector<int>*>(x_padding.first.get()),
            static_cast<DenseVector<T>*>(nullptr), static_cast<const DenseVector<int>*>(nullptr), dynamic_cast<DenseVector<T>*>(x.last.get()),
            dynamic_cast<const DenseVector<int>*>(x_padding.last.get()), static_cast<DenseVector<T>*>(nullptr),
            static_cast<const DenseVector<int>*>(nullptr));
   }
   else {
      set_presolved_values_from_reduced(dynamic_cast<const DenseVector<T>*>(z.first.get()), dynamic_cast<const DenseVector<T>*>(z.last.get()),
            dynamic_cast<DenseVector<T>*>(x.first.get()), dynamic_cast<const DenseVector<int>*>(x_padding.first.get()),
            dynamic_cast<DenseVector<T>*>(y->first.get()), dynamic_cast<const DenseVector<int>*>(y_padding->first.get()),
            dynamic_cast<DenseVector<T>*>(x.last.get()), dynamic_cast<const DenseVector<int>*>(x_padding.last.get()),
            dynamic_cast<DenseVector<T>*>(y->last.get()), dynamic_cast<const DenseVector<int>*>(y_padding->last.get()));
   }

   for (int i = 0; i < static_cast<int>(z.children.size()); ++i) {
      if (y == nullptr) {
         set_presolved_values_from_reduced(*z.children[i], *x.children[i], *x_padding.children[i]);
      }
      else {
         set_presolved_values_from_reduced(
               *z.children[i], *x.children[i], *x_padding.children[i], y->children[i].get(), y_padding->children[i].get());
      }
   }
}

/** Set the vectors first and last as described in the comment of set_presolved_values_from_reduced. */
template <typename T>
void StochPostsolver::set_presolved_values_from_reduced(const DenseVector<T>* z_first, const DenseVector<T>* z_last, DenseVector<T>* x_first,
      const DenseVector<int>* x_first_padding, DenseVector<T>* y_first, const DenseVector<int>* y_first_padding, DenseVector<T>* x_last,
      const DenseVector<int>* x_last_padding, DenseVector<T>* y_last, const DenseVector<int>* y_last_padding) const {
   assert_iff(x_first == nullptr, x_first_padding == nullptr);
   assert_iff(y_first == nullptr, y_first_padding == nullptr);
   assert_iff(x_last == nullptr, x_last_padding == nullptr);
   assert_iff(y_last == nullptr, y_last_padding == nullptr);

   assert_if_then(z_last == nullptr, x_last == nullptr);

   if (z_last == nullptr) {
      /* z_first = [x_first y_first y_last]. */
      set_presolved_values_from_reduced(z_first, x_first, x_first_padding, y_first, y_first_padding, y_last, y_last_padding);
   }
   else {
      /* z_first = [x_fist y_first]; z_last = [x_last y_last]. */
      set_presolved_values_from_reduced(z_first, x_first, x_first_padding, y_first, y_first_padding);
      set_presolved_values_from_reduced(z_last, x_last, x_last_padding, y_last, y_last_padding);
   }
}

/** Given a reduced vector, one/two/three presolved ones, and one/two/three padding patterns, set the presolved vector(s) form the reduced one:
 * z = [x y1 y2]. */
template <typename T>
void StochPostsolver::set_presolved_values_from_reduced(const DenseVector<T>* z, DenseVector<T>* x, const DenseVector<int>* x_padding,
      DenseVector<T>* y1, const DenseVector<int>* y1_padding, DenseVector<T>* y2, const DenseVector<int>* y2_padding) const {
   int z_pos = 0;

   assert_if_then(
         z == nullptr, x == nullptr && x_padding == nullptr && y1 == nullptr && y1_padding == nullptr && y2 == nullptr && y2_padding == nullptr);
   assert_iff(x == nullptr, x_padding == nullptr);
   assert_iff(y1 == nullptr, y1_padding == nullptr);
   assert_iff(y2 == nullptr, y2_padding == nullptr);

   if (z == nullptr)
      return;

   /* The padding vectors contain -1 for entries that were neither removed nor added by presolve, 1 for entries that were removed and 2 for entries
    * that were appended. Iterate the padding vector. If an entry was deleted, skip it, else, set its value from the reduced vector. */
   if (x != nullptr) {
      assert(x->length() == x_padding->length());

      for (int i = 0; i < x_padding->length(); ++i) {
         if ((*x_padding)[i] == PADDING_REMOVED)
            continue;
         else {
            assert(z_pos < z->length());
            (*x)[i] = (*z)[z_pos];
            ++z_pos;
         }
      }
   }

   if (y1 != nullptr) {
      assert(y1->length() == y1_padding->length());

      for (int i = 0; i < y1_padding->length(); ++i) {
         if ((*y1_padding)[i] == PADDING_REMOVED)
            continue;
         else {
            assert(z_pos < z->length());
            (*y1)[i] = (*z)[z_pos];
            ++z_pos;
         }
      }
   }

   if (y2 != nullptr) {
      assert(y2->length() == y2_padding->length());

      for (int i = 0; i < y2_padding->length(); ++i) {
         if ((*y2_padding)[i] == PADDING_REMOVED)
            continue;
         else {
            assert(z_pos < z->length());
            (*y2)[i] = (*z)[z_pos];
            ++z_pos;
         }
      }
   }

   /* Each value of the reduced vector should have been put somewhere. */
   assert(z_pos == z->length());
}

/** returns a tuple of size I that corresponds to the I elements of the float post-solve array starting from
 * reduction_index
 */
template<size_t I>
tuple_of<I, double> StochPostsolver::get_double_values(size_t reduction_index) const {
   assert(reduction_index + 1 < start_idx_float_values.size());

   const size_t first_float_val = start_idx_float_values[reduction_index];
   assert(start_idx_float_values[reduction_index + 1] >= I + first_float_val);

   auto it = float_values.cbegin();
   std::advance(it, first_float_val);

   return create_tuple<double, I>(it);
}

/** returns a tuple of size I that corresponds to the I elements of the integer post-solve array starting from
 * reduction_index
 */
template<size_t I>
tuple_of<I, int> StochPostsolver::get_int_values(size_t reduction_index) const {
   assert(reduction_index + 1 < start_idx_int_values.size());

   const size_t first_int_val = start_idx_int_values[reduction_index];
   assert(start_idx_int_values[reduction_index + 1] >= I + first_int_val);

   auto it = int_values.begin();
   std::advance(it, first_int_val);

   return create_tuple<int, I>(it);
}

/** returns a vector of size n_values that contains the n_values elements of the integer post-solve array starting
 * from reduction_index + offset */
std::vector<int> StochPostsolver::get_int_values(size_t reduction_index, size_t n_values, size_t offset) const
{
   assert(reduction_index + 1 < start_idx_int_values.size());
   const size_t first_int_val = start_idx_int_values[reduction_index] + offset;

   assert(start_idx_int_values[reduction_index + 1] >= n_values);

   std::vector<int> values;
   values.reserve(n_values);

   values.insert(values.begin(), int_values.begin() + first_int_val, int_values.begin() + first_int_val + n_values);
   return values;
}

/** returns a tuple of size I that corresponds to the I elements of the row index post-solve array starting from
 * reduction_index
 */
template<size_t I>
tuple_of<I, ROW_INDEX> StochPostsolver::get_row_index_values(size_t reduction_index) const {
   assert(reduction_index + 1 < start_idx_row_indices.size());

   const size_t first_row_index = start_idx_row_indices[reduction_index];
   assert(start_idx_row_indices[reduction_index + 1] >= I + first_row_index);

   auto it = row_indices.begin();
   std::advance(it, first_row_index);

   return create_tuple<ROW_INDEX, I>(it);
}

/** returns a tuple of size I that corresponds to the I elements of the column index post-solve array starting from
 * reduction_index
 */
template<size_t I>
tuple_of<I, COL_INDEX> StochPostsolver::get_col_index_values(size_t reduction_index) const {
   assert(reduction_index + 1 < start_idx_col_indices.size());

   const size_t first_col_index = start_idx_col_indices[reduction_index];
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
