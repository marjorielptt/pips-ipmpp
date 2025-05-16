/** Dual fixing presolver.
 * This presolver follows 4.4 Dual fixing, substitution and bound strengthening in the Gurobi presolve paper.
 *
 * Given a column x_i with positive objective and no down-locks, e.g., the column only only appears in inequality rows like
 *   x_i <= a'y
 * and in no equality rows, we can fix x_i to its lower bound l_i. If l_i == INF_NEG, the problem is unbounded. Similarly, a column with negative
 * objective and no up-locks can be fixed to its upper bound.
 *
 * A column with zero objective can still be set to its lower/upper bound. It cannot render the problem unbounded.
 *
 * If we are unable to fix a column we might still be able to derive tighter bounds on the column. Say a column x_i appears in
 *  x_i <= b_j + a_j'y j \in J
 * and
 *  x_i >= b_k + a_k' k \in K.
 * If c >= 0 and we can derive a bound u^_i < u_i for which all down-locks
 *  u^_i >= a_j'y j \in J
 * become redundant, then we can update x_i's upper bound.
 */

#ifndef _PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERDUALFIXING_H_
#define _PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERDUALFIXING_H_

#include "StochPresolverBase.h"

class StochPresolverDualFixing : public StochPresolverBase {
public:
   StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverDualFixing() override = default;

   /** apply dual fixing */
   bool applyPresolving() override;

private:
   int fixed_columns{};
   int tightened_columns{};

   /** Apply dual fixing at a single node.
    * Dual fixing of linking columns needs communication among the processes. Dual fixing of local columns happens independently. */
   std::pair<int, int> apply_dual_fixing_node(int node);

   /** For all columns in equality rows, set the dual bounds to INF_NEG/INF_POS respectively, as we cannot deduce tighter duals bounds for these. For
    * columns with positive objective, set the dual_lower_bound to INF_NEG, for columns with negative objective, set dual_upper_bound to INF_POS. Set
    * empty and deleted column dual bounds to INF_NEG/INF_POS. */
   void get_bounds_eq_node_and_obj(int node, BlockType block_type, std::vector<double>& dual_lower_bound, std::vector<double>& dual_upper_bound);

   /** For each inequality row x_i <= rhs + a'y or x_i >= lhs + a'y, updated the implied dual lower bound l^_i = min(l^_i, rhs + inf{a'y}) and implied
    * dual upper bound u^_i = max(u^_i, sup{a'y}). */
   void get_bounds_ineq_node(int node, BlockType block_type, std::vector<double>& dual_lower_bound, std::vector<ROW_INDEX>& dual_lower_bound_row,
         std::vector<double>& dual_upper_bound, std::vector<ROW_INDEX>& dual_upper_bound_row);

   /** Given an inequality and a column x_i, lhs <= a'x +- a_i x_i <= rhs, compute the implied dual bounds on x_i. */
   void update_row_dual_implied_bound(const BLOCK_INDEX& block, const SparseStorageDynamic& col_mat, const DenseVector<double>& lhs,
         const DenseVector<double>& rhs, int column, double lb, double ub, double& dual_lower_bound, ROW_INDEX& dual_lower_bound_row,
         double& dual_upper_bound, ROW_INDEX& dual_upper_bound_row);

   void sync_dual_implied_bounds(std::vector<double>& dual_lower_bound, std::vector<ROW_INDEX>& dual_lower_bound_row,
         std::vector<double>& dual_upper_bound, std::vector<ROW_INDEX>& dual_upper_bound_row);

   /** Apply the dual bound tightening and call the respective postsolve routine. */
   std::pair<int, int> dual_tighten_columns(int node, const std::vector<double>& dual_lower_bound, const std::vector<ROW_INDEX>& dual_lower_bound_row,
         const std::vector<double>& dual_upper_bound, const std::vector<ROW_INDEX>& dual_upper_bound_row);
};

#endif /* #define _PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERDUALFIXING_H_ */
