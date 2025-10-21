/** Dual bound tightening presolver.
 *
 * 1) Dual bound tightening.
 *
 * This presolver implements the reductions described in 4.4 Dual fixing, substitution and bound strengthening in the Gurobi presolve paper. However,
 * we treat dual fixing as a special case of dual bound tightening where the only constraint is the bound constraint.
 *
 * Dual fixing is described as:
 * Given a column x_i with positive objective and no down-locks, e.g., the column only only appears in inequality rows like
 *   x_i <= a'y
 * and in no equality rows, we can fix x_i to its lower bound l_i. If l_i == INF_NEG, the problem is unbounded. Similarly, a column with negative
 * objective and no up-locks can be fixed to its upper bound.
 * An unbounded column with zero objective can still be set to its lower/upper bound. It cannot render the problem unbounded.
 *
 * Dual bound tightening works with a more general argument:
 * Given a column x_i in rows
 *   x_i <= b_j + a_j'y, j \in J
 * and
 *   x_i >= b_k + a_k', k \in K.
 * If c >= 0 and we can derive a bound u~_i < u_i for which all down-locking rows
 *   u~_i >= b_j + a_j'y, j \in J
 * become redundant, then we can update x_i's upper bound. If c <= 0 and we can derive a lower bound l~_i > l_i for which all up-locking rows
 *   l~_i <= b_k + a_k'y, k \in K
 * If we treat x_i <= u_i and x_i >= l_i as rows, then dual fixing is applied when c >= 0 and x_i >= l_i is the only down-locking row. We then set
 * l~_i = l_i. Analogously, if c <= 0 and x_i <= u_i is the only up-locking row, we can set u~_i = u_i.
 *
 * 2) Redundant expressions
 *
 * During dual bound tightening, it can happen that we find columns with zero objective that are lock free in one direction. Such columns appear in
 * only inquality rows; w.l.o.g. we have a column y with cost(y) = 0.0, lb <= y <= +inf and
 *
 *   a_i'x + y >= rhs.
 *
 * Writing y >= rhs - a_i'x we know that for any solution x*, we can set y* = max(lb, max_i(a_i'x*)). During presolve, we remove y and all its rows
 * from the problem and in postsolve, we compute the tightest optimal y*.
 *
 */

#ifndef _PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERDUALTIGHTENING_H_
#define _PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERDUALTIGHTENING_H_

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"

class StochPresolverDualTightening : public StochPresolverBase {
public:
   StochPresolverDualTightening(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverDualTightening() override = default;

protected:
   /** Execution method of the presolver. The presolver needs to make sure that infeasible and unbounded are synchronised between all MPI processes.
    */
   void run(bool& infeasible, bool& unbounded) override;

private:
   const double tol_tiny_dual_bound_change = 1e-8;

   /* Vector for buffering locally removable columns appearing in redundant expressions. */
   std::vector<COL_INDEX> stored_cols_redundant_expr;
   std::vector<int> stored_cols_direction;

   /** Apply dual tightening at a single node.
    * Dual tightening of linking columns needs communication among the processes. Dual tightening of local columns happens independently. */
   void apply_dual_tightening_node(int node, bool& infeasible);

   /** For all columns in equality rows, set the dual lower/upper bounds to INF_NEG/INF_POS respectively, as we cannot deduce tighter dual bounds for
    * these. For columns with positive objective, set the dual_lower_bound to INF_NEG, for columns with negative objective, set dual_upper_bound to
    * INF_POS. Set empty and deleted column dual bounds to INF_NEG/INF_POS. */
   void get_bounds_eq_node_and_obj(int node, BlockType block_type, std::vector<double>& dual_lower_bound, std::vector<double>& dual_upper_bound);

   /** For each inequality row x_i <= rhs + a'y or x_i >= lhs + a'y, updated the implied dual lower bound l~_i = min(l~_i, rhs + inf{a'y}) and implied
    * dual upper bound u~_i = max(lhs + u~_i, sup{a'y}). */
   void get_bounds_ineq_node(int node, BlockType block_type, std::vector<double>& dual_lower_bound, std::vector<ROW_INDEX>& dual_lower_bound_row,
         std::vector<double>& dual_upper_bound, std::vector<ROW_INDEX>& dual_upper_bound_row);

   /** Given an inequality block and a column x_i, for each inequality x_i appears in, lhs <= a'x +- a_i x_i <= rhs, compute the implied dual bounds
    * on x_i. Remember the row that implied the weakest lower/upper bound. */
   void update_row_dual_implied_bound(const BLOCK_INDEX& block, const SparseStorageDynamic& col_mat, const DenseVector<double>& lhs,
         const DenseVector<double>& rhs, int column, double lb, double ub, double& dual_lower_bound, ROW_INDEX& dual_lower_bound_row,
         double& dual_upper_bound, ROW_INDEX& dual_upper_bound_row);

   /** Given the implied dual lower and upper bounds on all processes, find, for each finite bound a process and a row implying the bound. If all
    * processes store an empty row for a finite implied bound, then this bound is a dual fixing. */
   void sync_dual_implied_bounds(std::vector<double>& dual_lower_bound, std::vector<ROW_INDEX>& dual_lower_bound_row,
         std::vector<double>& dual_upper_bound, std::vector<ROW_INDEX>& dual_upper_bound_row);

   /** Apply the dual bound tightening and call the respective postsolve routine. */
   void dual_tighten_columns(int node, const std::vector<double>& dual_lower_bound, const std::vector<ROW_INDEX>& dual_lower_bound_row,
         const std::vector<double>& dual_upper_bound, const std::vector<ROW_INDEX>& dual_upper_bound_row, bool& infeasible);

   /** Remove a column and all rows it appears in. The column has no locks in lock_free_direction and zero objective. Store columns that cannot
    * directly be removed into stored_cols_redundant_expr. */
   void remove_redundant_expression_with_col(const COL_INDEX& col, BoundChangeType lock_free_direction);

   /** Checks whether the given non-linking column appears in an inequality linking row. */
   bool nonlink_column_appears_in_linking_inequality(const COL_INDEX& col);

   /** Iterate the given block along the given column and retrieve the columns rows. */
   void collect_local_inequality_rows_of_col(const BLOCK_INDEX& block, int col, std::vector<ROW_INDEX>& rows);

   /** Iterates the given column and retrieve its inequality rows.
    *
    * @note assumes that Dl_i is empty for non-linking rows!
    */
   std::vector<ROW_INDEX> collect_local_inequality_rows_of_col(const COL_INDEX& col);

   /** Append column which is non-zero only in Dl_i to the given arrays. */
   void append_local_ineq_linking_part_to_arrays(const COL_INDEX& col, std::vector<double>& col_val_link, std::vector<int>& col_idx_link,
         std::vector<double>& col_lb, std::vector<double>& col_ub, std::vector<double>& col_obj, std::vector<int>& col_nnz_link,
         std::vector<int>& col_nnz_local);

   /** Move the rows collected in stored_cols_redundant_expr to linking columns. Then, remove these columns and their associated redundant
    * expressions. */
   void move_redundant_expression_columns_to_linking_columns_and_remove();
};

#endif /* #define _PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERDUALTIGHTENING_H_ */
