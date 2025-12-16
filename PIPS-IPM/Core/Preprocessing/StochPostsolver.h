/*
 * StochPostsolver.h
 *
 *  Created on: 02.05.2019
 *      Author: Nils-Christian Kempke
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPOSTSOLVER_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPOSTSOLVER_H_

#include <vector>
#include <memory>

#include "BoundChangeType.h"
#include "DistributedMatrixIndex.hpp"
#include "Postsolver.hpp"
#include "DistributedVector.h"
#include "DistributedProblem.hpp"
#include "DistributedVariables.h"
#include "StochRowStorage.h"
#include "StochColumnStorage.h"

template <size_t I,typename T>
struct tuple_n{
   template< typename...Args> using type = typename tuple_n<I-1, T>::template type<T, Args...>;
};

template <typename T>
struct tuple_n<0, T> {
   template<typename...Args> using type = std::tuple<Args...>;
};
template <size_t I,typename T>  using tuple_of = typename tuple_n<I,T>::template type<>;

template <typename T, std::size_t... Is>
auto create_tuple_impl(std::index_sequence<Is...>, const typename std::vector<T>::const_iterator arguments) {
   return std::make_tuple(*(arguments + Is)...);
}

template <typename T, std::size_t I>
auto create_tuple(const typename std::vector<T>::const_iterator arguments) {
   return create_tuple_impl<T>(std::make_index_sequence<I>{}, arguments);
}

class StochPostsolver : public Postsolver {

public:
   StochPostsolver(const DistributedProblem& original_problem);
   ~StochPostsolver() override = default;

   void notifyRowModified(const ROW_INDEX& row);
   void notifyColModified(const COL_INDEX& col);

   [[nodiscard]] bool nodeIsDummy(int node) const;

   void notifySingletonEqualityRow(int node, int row, BlockType block_type, int col, double coeff, double rhs);
   void notifySingletonIneqalityRow(int node, int row, BlockType block_type, int col, double coeff, double lhs, double rhs);

   /** Notify postsolver, that a row was moved. There are 3 cases:
    *  - source == EMPTY && target != EMPTY: a local row was moved to the B/D_0 block from another MPI process.
    *  - source != EMPTY && target != EMPTY: a linking row was moved to either the B/D_0 block on all processes or to a local [A/C_i B/D_i] block.
    *  - source != EMPTY && target == EMPTY: a lining row was moved to a local row on another MPI process.
    */
   void notifyRowMoved(const ROW_INDEX& source, const ROW_INDEX& target);

   /** Notify postsolver that a column was moved. There are 3 cases:
    *  - source != EMPTY && target == EMPTY: a linking column was moved to a local column on another MPI process.
    *  - source != EMPTY && target != EMPTY: a linking/local column was moved to a local/linking column on this process.
    *  - source == EMPTY && target != EMPTY: a local column from another MPI process was moved to a linking column.
    */
   void notify_column_moved(const COL_INDEX& source, const COL_INDEX& target);

   void notifySingletonRowBoundsTightened(const ROW_INDEX& row, const COL_INDEX& col, double lb_old, double ub_old, double lb_new, double ub_new, double coef);
   void notifyRedundantSide(const ROW_INDEX& row, BoundChangeType type, double lhs, double rhs);
   void notifyRedundantRow(const ROW_INDEX& row, int iclow, int icupp, double lhs, double rhs, const DistributedMatrix& matrix_row);
   void notify_fixed_column(const COL_INDEX& col, double old_lb, double old_ub, double value, double obj_coeff, const DistributedMatrix& eq_mat,
         const DistributedMatrix& ineq_mat);
   void notifyFixedEmptyColumn(const COL_INDEX& col, double value, double obj_coeff, double xlow, double xupp);
   void notifyParallelColumn(const COL_INDEX& colj, const COL_INDEX& colk, const double xlowj, const double xuppj, const double xlowk,
         const double xuppk, const double new_xlowk, const double new_xuppk, const double factor);
   void notify_dual_tightened_column(const COL_INDEX& col, double bound_old, double bound_new, BoundChangeType type,
         const DistributedMatrix& ineq_mat, const ROW_INDEX implying_row);

   /* Notify about the removal of an empty row lhs <=  <= rhs. Marks row as deleted. */
   void notify_empty_row(const ROW_INDEX& row, double lhs, double rhs);

   /* Notify a forcing row. Records data necessary to undo the forcing row column bound changes. The row is not marked deleted. */
   void notify_forcing_row(const ROW_INDEX& row, bool lower_bound_forcing, const DistributedMatrix& matrix_row);

   /** An inequality was moved to an equality (synchronized for root node) */
   void notify_row_transformed_to_equality(const ROW_INDEX& source, const ROW_INDEX& target, double rhs);

   void putLinkingVarsSyncEvent();
   void putLinkingRowIneqSyncEvent();
   void putLinkingRowEqSyncEvent();
   void putBoundTighteningLinkingRowSyncEvent();

   void notify_singleton_column(const ROW_INDEX& row, const COL_INDEX& col, double lhs, double rhs, double obj_coef, double col_coef, double lb,
         double ub, const DistributedMatrix& matrix_row, bool aggr_with_rhs);

   void beginBoundTightening();
   void notifyRowPropagatedBound(const ROW_INDEX& row, const COL_INDEX& col, double old_bound, double new_bound, bool is_upper_bound,
      const DistributedMatrix& matrix_row);
   void endBoundTightening(const std::vector<int>& store_linking_rows_A, const std::vector<int>& store_linking_rows_C, const DistributedMatrix& mat_A,
      const DistributedMatrix& mat_C);
   void notifyDeletedRow(SystemType system_type, int node, int row, bool linking_constraint);
   void notifyParallelColumns();

   void
      notifyNearlyParallelRowSubstitution(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double translation,
         double obj_col1, double obj_col2, double xlow_col2, double xupp_col2, double coeff_col1, double coeff_col2, double parallel_factor);
   void notifyNearlyParallelRowBoundsTightened(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double xlow_col1,
      double xupp_col1, double xlow_col2, double xupp_col2, double coeff_col1, double coeff_col2, double scalar, double translation,
      double parallel_factor, double rhs, double clow, double cupp);

   void notifyParallelRowsBoundsTightened(const ROW_INDEX& row1, const ROW_INDEX& row2, double clow_old, double cupp_old, double clow_new, double cupp_new,
      double factor);

   /** Store postsolve information to revert the aggregation col2 = scalar * col1 + constant; col2 was removed from the problem. */
   void notify_aggregation(const ROW_INDEX& aggr_row, const COL_INDEX& col1, const COL_INDEX& col2, double lb2, double ub2, double obj2,
         double scalar, double constant, const DistributedMatrix& mat_A, const DistributedMatrix& mat_C);

   /** Store postsolve information to revert the removal of a slack (singleton) variable. Marks row and col as removed. */
   void notify_slack_variable(const COL_INDEX& col, double lb, double ub, double singleton_coef, const ROW_INDEX& row, const ROW_INDEX& new_row,
         double rhs, const DistributedMatrix& mat_A);

   void notifyTransformedInequalitiesIntoEqualties();

   /** Notify that an equality row has been modified by adding a linear combination of other rows of the same [A_i B_i] matrix (or just B_0 for the
    * root node) to it. This row cannot be a linking row. The linear combination is given as coef, idx, nnz. In postsolve, we will need to shift the
    * dual of our row to the other rows in the linear combination, according to the coefficients in the linear combination. The coefficient of row
    * itself is 1.0. */
   void notify_row_linearly_transformed(const ROW_INDEX& row, const std::vector<double>& coef, const std::vector<int>& idx, int nnz);

   /* We've found a column with no up/down-locks in direction lock_free_direction and zero objective. We can remove the column and all its rows and,
    * during poststolve, compute the value the column needs to be set to. */
   void notify_redundant_expression(const COL_INDEX& col, double lb, double ub, BoundChangeType lock_free_direction,
         const std::vector<ROW_INDEX>& rows, const DistributedMatrix& mat_C, const DistributedVector<double>& lhs,
         const DistributedVector<double>& rhs);

   [[nodiscard]] bool was_removed(const COL_INDEX& col) const;
   [[nodiscard]] bool was_removed(const ROW_INDEX& row) const;

   private:
   void markColumnRemoved(const COL_INDEX& col);
   void markColumnAdded(const COL_INDEX& col);
   void mark_column_appended(const COL_INDEX& col);
   void markRowRemoved(const ROW_INDEX& row);
   void markRowAdded(const ROW_INDEX& row);
   void markRowAppended(const ROW_INDEX& row);

   /// stores row in specified node and returns it's new row index
   int storeRow(const ROW_INDEX& row, const DistributedMatrix& matrix_row);
   /// stores col in specified node and returns it's new col index
   int storeColumn(const COL_INDEX& col, const DistributedMatrix& matrix_col_eq, const DistributedMatrix& matrix_col_ineq);

   [[nodiscard]] bool isRowModified(const ROW_INDEX& row) const;
   void markRowClean(const ROW_INDEX& row);
   void markColClean(const COL_INDEX& col);
   [[nodiscard]] bool isColModified(const COL_INDEX& col) const;

public:
   /// synchronization events

   /** Postsolve the given solution. */
   PostsolveStatus postsolve(
         const Variables& reduced_solution, Variables& original_solution, double problem_norm, TerminationStatus result_code) override;

private:

   const int my_rank{ PIPS_MPIgetRank() };
   const bool distributed{ PIPS_MPIgetDistributed() };

   double postsolve_tol;
   const double INF_NEG;
   const double INF_POS;

   bool transformed_inequalities_to_equalities{ false };

   enum ReductionType {
      FIXED_COLUMN = 0,
      SUBSTITUTED_COLUMN = 1,
      STORE_BOUND_TIGHTENING_LINKING_ROWS = 2,
      REDUNDANT_SIDE = 3,
      REDUNDANT_ROW = 4,
      PARALLEL_COLUMN = 5,
      BOUNDS_TIGHTENED = 6,
      SINGLETON_EQUALITY_ROW = 7,
      SINGLETON_INEQUALITY_ROW = 8,
      FIXED_EMPTY_COLUMN = 9,
      SINGLETON_COLUMN = 10,
      NEARLY_PARALLEL_ROW_SUBSTITUTION = 11,
      DELETED = 12,
      FREE_1 = 13,
      FREE_2 = 14,
      PARALLEL_ROWS_BOUNDS_TIGHTENED = 15,
      NEARLY_PARALLEL_ROW_BOUNDS_TIGHTENED = 16,
      LINKING_INEQ_ROW_SYNC_EVENT = 17,
      LINKIN_EQ_ROW_SYNC_EVENT = 18,
      LINKING_VARS_SYNC_EVENT = 19,
      BOUND_TIGHTENING_LINKING_ROW_SYNC_EVENT = 20,
      ROW_MOVED = 21,
      DUAL_TIGHTENED_COLUMN = 22,
      FORCING_ROW = 23,
      EMPTY_ROW = 24,
      AGGREGATION = 25,
      COL_MOVED = 26,
      LINEAR_COMBINATION = 27,
      SLACK_COLUMN = 28,
      TRANSFORMED_TO_EQ = 29,
      REDUNDANT_EXPRESSION = 30,
   };

   const unsigned int n_rows_original;
   const unsigned int n_cols_original;

   /// for now mapping will contain a dummy value for columns that have not been fixed and the value the columns has been fixed to otherwise
   /// 1 indicates that the row / col has not been removed from the problem - -1 indicates the row / col has been removed, 2 indicates that the
   /// row has been added to the problem (through reordering)
   std::unique_ptr<DistributedVector<int>> padding_origcol{};
   std::unique_ptr<DistributedVector<int>> padding_origrow_equality{};
   std::unique_ptr<DistributedVector<int>> padding_origrow_inequality{};

   /// has a row been modified since last storing it
   /// 1 if yes, -1 if not
   std::unique_ptr<DistributedVector<int>> eq_row_marked_modified{};
   std::unique_ptr<DistributedVector<int>> ineq_row_marked_modified{};
   /// has a column been modified
   std::unique_ptr<DistributedVector<int>> column_marked_modified{};

   /// vectors for storing ints and doubles containing information needed by postsolve
   std::vector<ReductionType> reductions;
   std::vector<ROW_INDEX> row_indices;
   std::vector<size_t> start_idx_row_indices;

   std::vector<COL_INDEX> col_indices;
   std::vector<size_t> start_idx_col_indices;

   std::vector<double> float_values;
   std::vector<int> int_values;

   std::vector<size_t> start_idx_float_values;
   std::vector<size_t> start_idx_int_values;

   StochRowStorage row_storage;

   StochColumnStorage col_storage;

   /// stores the index for a row/col indicating where in stored_rows/cols that row/col was stored last
   std::unique_ptr<DistributedVector<int>> eq_row_stored_last_at{};
   std::unique_ptr<DistributedVector<int>> ineq_row_stored_last_at{};
   std::unique_ptr<DistributedVector<int>> col_stored_last_at{};

   /// stores which reduction is last bound-tightening on variable
   std::unique_ptr<DistributedVector<int>> last_upper_bound_tightened{};
   std::unique_ptr<DistributedVector<int>> last_lower_bound_tightened{};

   /* local changes in linking variables */
   bool outdated_linking_vars{};
   std::unique_ptr<DenseVector<double>> x_changes{};
   std::unique_ptr<DenseVector<double>> v_changes{};
   std::unique_ptr<DenseVector<double>> w_changes{};
   std::unique_ptr<DenseVector<double>> gamma_changes{};
   std::unique_ptr<DenseVector<double>> phi_changes{};

   /* local changes in equality linking rows */
   bool outdated_equality_linking_rows{};
   std::unique_ptr<DenseVector<double>> y_changes{};

   /* local changes in linking inequality rows */
   bool outdated_inequality_linking_rows{};
   std::unique_ptr<DenseVector<double>> z_changes{};
   std::unique_ptr<DenseVector<double>> s_changes{};
   std::unique_ptr<DenseVector<double>> t_changes{};
   std::unique_ptr<DenseVector<double>> u_changes{};

   void finishNotify();

   /** Give a column with non-zero lower/upper bound dual, shift the dual to the given row and adjust all duals of the columns in the row respectively
    * to still fulfill the reduced cost equation.
    * @note: changes in linking variable duals are being buffered and will need to be synchronized with a LINKING_VARS_SYNC_EVENT later.
    * @note: the column cannot be empty.
    * @note: row might be empty on all but one processes (in case the row is local to a process). Then, the column dual is simply set to zero on this
    * process. If row is a linking row, all processes need to be calling this function at the same time.
    *
    * TODO: we could also allow empty columns with linking rows if we are shifting the dual of a local variable to a linking row.
    */
   void shift_dual_from_column_to_row(
         DistributedVariables& original_vars, const COL_INDEX& col, const ROW_INDEX& row, int index_stored_row, BoundChangeType type);

   /** add an inequality to the problem
    * set duals for row bounds to zero */
   void reintroduceInequality(DistributedVariables& original_vars, const ROW_INDEX& row, int index_stored_row, double clow, double cupp);

   /// postsolve operations
   bool postsolveRedundantSide(DistributedVariables& original_vars, int reduction_idx) const;
   bool postsolveRedundantRow(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveParallelColumn(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveBoundsTightened(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveFixedColumn(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveFixedEmptyColumn(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveSingletonEqualityRow(DistributedVariables& original_vars, int reduction_idx) const;
   bool postsolveSingletonInequalityRow(DistributedVariables& original_vars, int reduction_idx) const;
   bool postsolveNearlyParallelRowSubstitution(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveNearlyParallelRowBoundsTightened(DistributedVariables& original_vars, int reduction_idx);
   bool postsolveParallelRowsBoundsTightened(DistributedVariables& original_vars, int reduction_idx) const;
   bool postsolve_singleton_column(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_dual_tightened_column(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_empty_row(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_forcing_row(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_aggregation(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_linear_combination(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_slack_variable(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_transformed_to_equality(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_redundant_expression(DistributedVariables& original_vars, int reduction_idx);

   /** Copy all variables associated with the row source to the row target. If sync == true, then source is assumed to only lie on a single process
    * and the values are communicated first. */
   void copy_source_to_target(DistributedVariables& vars, const ROW_INDEX& source, const ROW_INDEX& target, bool sync);

   /** Copy all variables associated with the column source to the column target. If source is a local column, its values need to
    * be communicated. Else, target is a local column and only one process needs to actually copy its values. */
   void copy_source_to_target(DistributedVariables& vars, const COL_INDEX& source, const COL_INDEX& target);

   /** Removes a row from all data structures. */
   void deleteRow(DistributedVariables& vars, const ROW_INDEX& row);
   /** Removes a column from all data structures. */
   void deleteCol(DistributedVariables& vars, const COL_INDEX& col);

   bool postsolveMovedRow(DistributedVariables& original_vars, int reduction_idx);
   bool postsolve_moved_column(DistributedVariables& original_vars, int reduction_idx);

   bool syncLinkingVarChanges(DistributedVariables& original_vars);
   bool syncEqLinkingRowChanges(DistributedVariables& original_vars);
   bool syncIneqLinkingRowChanges(DistributedVariables& original_vars);
   bool syncLinkingRowsAfterBoundTightening(DistributedVariables& original_vars, int i);
   int findNextRowInStored(int pos_reduction, unsigned int& start, const ROW_INDEX& row) const;

   void addIneqRowDual(double& z, double& lambda, double& pi, double value) const;
   void set_inequality_row_dual(double& z, double& lambda, double& pi, double value) const;

   /** Using the padding vectors, match reduced variables to presolved variables. Reduced variables live in the reduced problem space, after
    * shrinking the presolved problem. Presolved variables are the variable vectors after presolve and may contain, additionally to (potentially
    * deleted) original variables, variables added during presolve. */
   void set_presolved_vars_from_reduced(const DistributedVariables& reduced_vars, DistributedVariables& presolved_vars) const;
   [[nodiscard]] bool allVariablesSet(const DistributedVariables& vars) const;
   [[nodiscard]] bool complementarySlackVariablesMet(const DistributedVariables& vars, const COL_INDEX& col, double tol) const;
   [[nodiscard]] bool complementarySlackRowMet(const DistributedVariables& vars, const ROW_INDEX& row, double tol) const;

   [[nodiscard]] bool sameNonZeroPatternDistributed(const DistributedVector<double>& svec) const; // TODO: move
   static bool sameNonZeroPatternDistributed(const DenseVector<double>& vec); // TODO: move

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
   void set_presolved_values_from_reduced(const DistributedVector<T>& z, DistributedVector<T>& x, const DistributedVector<int>& x_padding,
         DistributedVector<T>* y = nullptr, const DistributedVector<int>* y_padding = nullptr) const;

   /** Set the vectors first and last as described in the comment of set_presolved_values_from_reduced. */
   template <typename T>
   void set_presolved_values_from_reduced(const DenseVector<T>* z_first, const DenseVector<T>* z_last, DenseVector<T>* x_first,
         const DenseVector<int>* x_first_padding, DenseVector<T>* y_first, const DenseVector<int>* y_first_padding, DenseVector<T>* x_last,
         const DenseVector<int>* x_last_padding, DenseVector<T>* y_last, const DenseVector<int>* y_last_padding) const;

   /** Given a reduced vector, one/two/three presolved ones, and one/two/three padding patterns, set the presolved vector(s) form the reduced one:
    * z = [x y1 y2]. */
   template <typename T>
   void set_presolved_values_from_reduced(const DenseVector<T>* z, DenseVector<T>* x, const DenseVector<int>* x_padding, DenseVector<T>* y1,
         const DenseVector<int>* y1_padding, DenseVector<T>* y2 = nullptr, const DenseVector<int>* y2_padding = nullptr) const;

   /** returns a tuple of size I that corresponds to the I elements of the float post-solve array starting from
    * reduction_index
    */
   template <size_t I>
   [[nodiscard]] tuple_of<I, double> get_double_values(size_t reduction_index) const;

   /** returns a vector of size n_values that contains the n_values elements of the float post-solve array starting
    * from reduction_index + offset */
   std::vector<double> get_double_values(size_t reduction_index, size_t n_values, size_t offset) const;

   /** returns a tuple of size I that corresponds to the I elements of the integer post-solve array starting from
    * reduction_index
    */
   template<size_t I>
   [[nodiscard]] tuple_of<I, int> get_int_values(size_t reduction_index) const;

   /** returns a vector of size n_values that contains the n_values elements of the integer post-solve array starting
    * from reduction_index + offset */
   [[nodiscard]] std::vector<int> get_int_values(size_t reduction_index, size_t n_values, size_t offset) const;

   /** returns a tuple of size I that corresponds to the I elements of the row index post-solve array starting from
    * reduction_index
    */
   template <size_t I>
   [[nodiscard]] tuple_of<I, ROW_INDEX> get_row_index_values(size_t reduction_index) const;

   /** returns a vector of size n_values that corresponds to the n_values elements of the row index post-solve array starting from
    * reduction_index + offset */
   [[nodiscard]] std::vector<ROW_INDEX> get_row_index_values(size_t reduction_index, size_t n_values, size_t offset) const;

   /** returns a tuple of size I that corresponds to the I elements of the column index post-solve array starting from
    * reduction_index
    */
   template<size_t I>
   [[nodiscard]] tuple_of<I, COL_INDEX> get_col_index_values(size_t reduction_index) const;

   /** returns a vector of size n_values that corresponds to the n_values elements of the column index post-solve array starting from
    * reduction_index + offset
    */
   [[nodiscard]] std::vector<COL_INDEX> get_col_index_values(size_t reduction_index, size_t n_values, size_t offset) const;

   /** Return primal value of column. */
   static double& get_primal(DistributedVariables& vars, const COL_INDEX& col);

   /** Return references to lower and upper column slacks (v and w in old pips notation). */
   static std::pair<std::reference_wrapper<double>, std::reference_wrapper<double>> get_primal_slacks(DistributedVariables& vars, const COL_INDEX& col);

   /** Return references to lower and upper variable bound duals (gamma and phi in old pips notation). */
   static std::pair<std::reference_wrapper<double>, std::reference_wrapper<double>> get_varbound_duals(DistributedVariables& vars, const COL_INDEX& col);

   /** Return reference to equality constraint dual (y in old pips notation). */
   static double& get_equality_dual(DistributedVariables& vars, const ROW_INDEX& row);

   /** Return references to lower and upper inequality constraint slack as well as constaint value (Cx) (t, u, and s in old pips notation). */
   static std::tuple<std::reference_wrapper<double>, std::reference_wrapper<double>, std::reference_wrapper<double>> get_inequality_slacks(DistributedVariables& vars, const ROW_INDEX& row);

   /** Return references to inequality constraint duals; returns lower bound dual, upper bound dual and lower - upper dual (lambda, pi and z = lambda - pi in old pips notation). */
   static std::tuple<std::reference_wrapper<double>, std::reference_wrapper<double>, std::reference_wrapper<double>> get_inequality_duals(DistributedVariables& vars, const ROW_INDEX& row);
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPOSTSOLVER_H_ */
