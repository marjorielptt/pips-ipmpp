// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverBase.h"
#include "StochPresolverDualTightening.h"

#include <vector>

StochPresolverDualTightening::StochPresolverDualTightening(PresolveData& presolve_data, const DistributedProblem& orig_prob)
    : StochPresolverBase(presolve_data, orig_prob) {
}

PresolveStatus StochPresolverDualTightening::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());
   assert(stored_cols_redundant_expr.empty());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   bool infeasible = false;
   int n_tightened = 0;
   int n_fixed = 0;

   /* This presolver tightens column bounds. When lifting these bounds in postsolve, we potentially need to make the bound-implying row slack basic.
    * Currently, we are requiring that the associated row is non-linking, or all processes do this lifting at once. So, no row duals can become
    * outdated. Linking column duals might become changed, however, if a local row was used to derive a dual bound tightening. */
   presolve_data.postsolver->putLinkingVarsSyncEvent();
   presolve_data.postsolver->putLinkingRowIneqSyncEvent();

   auto [n_tightened_root, n_fixed_root] = apply_dual_tightening_node(-1, infeasible);
   if (my_rank == 0) {
      n_fixed += n_fixed_root;
      n_tightened += n_tightened_root;
   }

   for (int i = 0; i < nChildren; ++i) {
      auto [n_tightened_child, n_fixed_child] = apply_dual_tightening_node(i, infeasible);
      n_fixed += n_fixed_child;
      n_tightened += n_tightened_child;
   }

   PIPS_MPIgetSumInPlace(n_fixed);
   PIPS_MPIgetSumInPlace(n_tightened);
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);

   /* During dual tightening, we might have collected a set of non-linking columns that can be used to remove redundant expressions but had non-zeros
    * in linking inequality rows. We move these columns to the root node first and then remove them synchronously. */
   move_redundant_expression_columns_to_linking_columns_and_remove();

   statistics.num_fixed_cols += n_fixed;
   statistics.num_chg_bounds += n_tightened;
   if (n_fixed || n_tightened)
      status = PresolveStatus::SUCCESS;

   if (infeasible)
      status = PresolveStatus::INFEASIBLE;

   if (my_rank == 0 && verbosity >= 1) {
      printf("DuTight: fixed %d and tightened %d columns\n", n_fixed, n_tightened);
   }

   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceObjOffset();
   presolve_data.allreduceAndApplyBoundChanges();

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return status;
}

/** Apply dual tightening at a single node.
 * Dual tightening of linking columns needs communication among the processes. Dual tightening of local columns happens independently. Returns
 * {n_tightened, n_fixed}. */
std::pair<int, int> StochPresolverDualTightening::apply_dual_tightening_node(int node, bool& infeasible) {
   if (presolve_data.nodeIsDummy(node) || infeasible)
      return {0, 0};

   const BLOCK_INDEX block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const int n_vars_block = presolve_data.getSparseGenMatrix(block)->n_columns();

   /* Arrays for storing the tightest column bounds to make all its down/up locks redundant. We also store the row which implied this bound for
    * postsolve.
    *
    * For a column x_i, c_i <= 0, dual_lower_bound l~_i is the maximum value one needs to set x_i to, to make all its up-locking rows redundant. So,
    * given all up-locking rows of x_i
    *
    *   x_i <= rhs_j + a_j'y j \in J
    *   x_i <= u_i
    *
    * we set l~_i = min(u_i, min_j(rhs_j + inf{a_j'y})). This bound is a valid lower bound on x_i.
    *
    * Note: If there are no up locking rows, the bound is u_i and this deduction becomes the standard dual fixing. E.g. we derive the lower bound
    *       l~_i = u_i and for u_i < INF_POS we fix x_i = u_i, for u_i == INF_POS we detect the problem to be unbounded.
    * Note: Equality constraints automatically render such bounds redundant as x_i = rhs + a'y enforces rhs + a'y <= x_i <= rhs + a'y and we get for
    *       l~_i <= rhs + inf{a'y} which is the same bound as obtained by bound tightening with rhs + a'y <= x_i. So, for columns which appear in
    *       equality constraints, we set l~_i = INF_NEG.
    * Note: If there exists a row j \in J for which inf{a_j'y} is unbounded (because one of the y_i is unbounded), the resulting l~_i will be INF_NEG.
    *
    * The dual_upper_bound is derived analogously.
    *
    * For a linking column, these bounds will get allreduced. The minumum lower and maximum upper bound will be valid new bounds on x_i.
    *
    * After detection of the new lower bounds, we have the cases
    *  - l~_i == INF_POS   -> the problem is unbounded.
    *  - l~_i <= l_i       -> no bound tightening happens (l~_i might be INF_NEG).
    *  - l_i < l~i <= u_i  -> tighten the bound of x_i. Here, for postsolve, we need to know which row implied the bound if l~i != u_i.
    */
   std::vector<ROW_INDEX> dual_lower_bound_row(n_vars_block, ROW_INDEX::EMPTY_ROW());
   std::vector<ROW_INDEX> dual_upper_bound_row(n_vars_block, ROW_INDEX::EMPTY_ROW());

   const auto& lb = presolve_data.get_lower_bounds(block);
   const auto& ub = presolve_data.get_upper_bounds(block);

   /* Initialize the best bounds with their potential dual fixing values. */
   std::vector<double> dual_lower_bound(ub.elements(), ub.elements() + n_vars_block);
   std::vector<double> dual_upper_bound(lb.elements(), lb.elements() + n_vars_block);

   /* Call the equality and objective detection first. The equality bound detection also renders the dual bounds of empty and deleted columns invalid.
    * After these calls, all columns in equality constraints/all empty columns/all deleted columns will have l~_i = INF_NEG and u~_i = INF_POS.
    * Additionally, columns with c_i > 0 will have l~_i = INF_NEG, as no lower bound can be derived. For c_i < 0 we have u~_i = INF_POS. */
   get_bounds_eq_node_and_obj(node, BlockType::B_MAT, dual_lower_bound, dual_upper_bound);
   get_bounds_eq_node_and_obj(node, BlockType::BL_MAT, dual_lower_bound, dual_upper_bound);

   /* For node == -1, check D0, Dl0. For nodes >= 0, check Di, Dli. */
   get_bounds_ineq_node(node, BlockType::B_MAT, dual_lower_bound, dual_lower_bound_row, dual_upper_bound, dual_upper_bound_row);
   get_bounds_ineq_node(node, BlockType::BL_MAT, dual_lower_bound, dual_lower_bound_row, dual_upper_bound, dual_upper_bound_row);

   /* For linking columns, also check all local Ai and Ci. */
   if (node == -1) {
      for (int i = 0; i < nChildren; ++i) {
         get_bounds_eq_node_and_obj(i, BlockType::A_MAT, dual_lower_bound, dual_upper_bound);
         get_bounds_ineq_node(i, BlockType::A_MAT, dual_lower_bound, dual_lower_bound_row, dual_upper_bound, dual_upper_bound_row);
      }
   }

   /* If this is a linking column, we need to sum up all locks and synchronize the tightest row bounds + rows. */
   if (node == -1) {
      /* Synchronize the detected dual bounds. If we are dual fixing a column, dual_lower/upper_bound_row should be empty before and after this call.
       * If we are dual tightening a row, then dual_lower_bound_row should be non-empty after this call and contain the row enforcing the weakest
       * bound tightening. This row might not be on our process! */
      sync_dual_implied_bounds(dual_lower_bound, dual_lower_bound_row, dual_upper_bound, dual_upper_bound_row);
   }

   /* Dual fix/tighten all columns that can be tightened. */
   return dual_tighten_columns(node, dual_lower_bound, dual_lower_bound_row, dual_upper_bound, dual_upper_bound_row, infeasible);
}

/** For all columns in equality rows, set the dual lower/upper bounds to INF_NEG/INF_POS respectively, as we cannot deduce tighter dual bounds for
 * these. For columns with positive objective, set the dual_lower_bound to INF_NEG, for columns with negative objective, set dual_upper_bound to
 * INF_POS. Set empty and deleted column dual bounds to INF_NEG/INF_POS. */
void StochPresolverDualTightening::get_bounds_eq_node_and_obj(
      int node, BlockType block_type, std::vector<double>& dual_lower_bound, std::vector<double>& dual_upper_bound) {

   if (presolve_data.nodeIsDummy(node) || (block_type == BlockType::BL_MAT && !presolve_data.hasLinking(SystemType::EQUALITY_SYSTEM)))
      return;

   const BLOCK_INDEX block(SystemType::EQUALITY_SYSTEM, block_type, node);

   /* Iterate the rows of the transposed matrix storage (so the columns of the matrices) and invalidate all bounds that appear in equality rows. */
   const SparseStorageDynamic& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamicTransposed();
   const DenseVector<double>& objective = presolve_data.get_objective(block);

   for (int column = 0; column < mat.n_rows(); ++column) {

      /* Skip invalid bounds. */
      if (dual_lower_bound[column] == INF_NEG && dual_upper_bound[column] == INF_POS)
         continue;

      const COL_INDEX colum_INDEX = block.col_from_block(column);
      /* Invalidate empty and removed columns. This is only done in the equality version of this method. */
      if (presolve_data.was_removed(colum_INDEX) || presolve_data.get_nnz(colum_INDEX) == 0) {
         dual_lower_bound[column] = INF_NEG;
         dual_upper_bound[column] = INF_POS;
         continue;
      }

      /* Cannot deduce bounds for columns in equality rows. */
      if (mat.get_nnz(column) > 0) {
         dual_lower_bound[column] = INF_NEG;
         dual_upper_bound[column] = INF_POS;
         continue;
      }

      /* Finally, check the objective. If c_i > 0, we cannot derive a lower bound. If c_i < 0, we cannot derive an upper bound. */
      const double obj_coeff = objective[column];
      if (obj_coeff > 0.0)
         dual_lower_bound[column] = INF_NEG;
      else if (obj_coeff < 0.0)
         dual_upper_bound[column] = INF_POS;
   }
}

/** For each inequality row x_i <= rhs + a'y or x_i >= lhs + a'y, updated the implied dual lower bound l~_i = min(l~_i, rhs + inf{a'y}) and implied
 * dual upper bound u~_i = max(lhs + u~_i, sup{a'y}). */
void StochPresolverDualTightening::get_bounds_ineq_node(int node, BlockType block_type, std::vector<double>& dual_lower_bound,
      std::vector<ROW_INDEX>& dual_lower_bound_row, std::vector<double>& dual_upper_bound, std::vector<ROW_INDEX>& dual_upper_bound_row) {
   BLOCK_INDEX block(SystemType::INEQUALITY_SYSTEM, block_type, node);

   if (presolve_data.nodeIsDummy(node) || (block_type == BlockType::BL_MAT && !presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM)))
      return;

   /* Iterate the rows of the transposed matrix storage (so the columns of the matrices). */
   const SparseStorageDynamic& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamicTransposed();

   const DenseVector<double>& lhs = presolve_data.get_left_hand_sides(block);
   const DenseVector<double>& rhs = presolve_data.get_right_hand_sides(block);

   const DenseVector<double>& lb = presolve_data.get_lower_bounds(block);
   const DenseVector<double>& ub = presolve_data.get_upper_bounds(block);

   for (int column = 0; column < mat.n_rows(); ++column) {

      /* Skip columns for which no dual implied bounds can be computed. */
      if (dual_lower_bound[column] == INF_NEG && dual_upper_bound[column] == INF_POS)
         continue;

      update_row_dual_implied_bound(block, mat, lhs, rhs, column, lb[column], ub[column], dual_lower_bound[column], dual_lower_bound_row[column],
            dual_upper_bound[column], dual_upper_bound_row[column]);
   }
}

/** Given an inequality block and a column x_i, for each inequality x_i appears in, lhs <= a'x +- a_i x_i <= rhs, compute the implied dual bounds on
 * x_i. Remember the row that implied the weakest lower/upper bound. */
void StochPresolverDualTightening::update_row_dual_implied_bound(const BLOCK_INDEX& block, const SparseStorageDynamic& col_mat,
      const DenseVector<double>& lhs, const DenseVector<double>& rhs, int column, double lb, double ub, double& dual_lower_bound,
      ROW_INDEX& dual_lower_bound_row, double& dual_upper_bound, ROW_INDEX& dual_upper_bound_row) {

   auto col_ptr = col_mat.getRowPtr(column);
   /* Calculate the bounds implied by each row this column appears in. */
   for (int inz = col_ptr.start; inz < col_ptr.end; ++inz) {
      const double coef = col_mat.get_coef(inz);
      const double row = col_mat.get_idx(inz);
      const double row_lhs = lhs[row];
      const double row_rhs = rhs[row];

      ROW_INDEX row_index = block.row_from_block(row);
      auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row_index);

      /* lhs - a'x <= +- a_i x_i <= rhs - a'x */

      if (row_lhs != INF_NEG) {
         if (coef < 0.0 && dual_lower_bound != INF_NEG) {
            /* (lhs - a'x) / -a_i >= x_i -> l~_i = min(l~_i, (inf{a'x} - lhs) / a_i) */

            /* The row has no finite partial activity if 2 columns are unbounded or the unbounded column is not the current one. */
            if (min_unbounded >= 2 || (min_unbounded == 1 && ub != INF_POS)) {
               dual_lower_bound = INF_NEG;
            }
            else {
               /* Compute row minimum activity without the current column. */
               if (ub != INF_POS)
                  min_act -= ub * coef;

               double dual_lower_new = (min_act - row_lhs) / -coef;
               if (dual_lower_new < dual_lower_bound) {
                  dual_lower_bound = dual_lower_new;
                  dual_lower_bound_row = row_index;
               }
            }
         }
         else if (coef > 0.0 && dual_upper_bound != INF_POS) {
            /* (lhs - a'x) / a_i <= x_i -> u~_i = max(u~_i, (lhs - inf{a'x}) / a_i}) */

            /* The row has no finite partial activity if 2 columns are unbounded or the unbounded column is not the current one. */
            if (min_unbounded >= 2 || (min_unbounded == 1 && lb != INF_NEG)) {
               dual_upper_bound = INF_POS;
            }
            else {
               /* Compute row minumum activity without the current column. */
               if (lb != INF_NEG)
                  min_act -= lb * coef;

               double dual_upper_new = (row_lhs - min_act) / coef;
               if (dual_upper_new > dual_upper_bound) {
                  dual_upper_bound = dual_upper_new;
                  dual_upper_bound_row = row_index;
               }
            }
         }
      }

      if (row_rhs != INF_POS) {
         if (coef < 0.0 && dual_upper_bound != INF_POS) {
            /* x_i >= (rhs - a'x) / -a_i -> u~_i = max(u~_i, (sup{a'x} - rhs) / a_i) */

            /* The row has no finite partial activity if 2 columns are unbounded or the unbounded column is not the current one. */
            if (max_unbounded >= 2 || (max_unbounded == 1 && lb != INF_NEG)) {
               dual_upper_bound = INF_POS;
            }
            else {
               /* Compute row maximum activity without the current column. */
               if (lb != INF_NEG)
                  max_act -= lb * coef;

               double dual_upper_new = (max_act - row_rhs) / -coef;
               if (dual_upper_new > dual_upper_bound) {
                  dual_upper_bound = dual_upper_new;
                  dual_upper_bound_row = row_index;
               }
            }
         }
         else if (coef > 0.0 && dual_lower_bound != INF_NEG) {
            /* x_i <= (rhs - a'x) / a_i -> l~_i = min(l~_i, (rhs - sup{a'x}) / a_i) */

            /* The row has no finite partial activity if 2 columns are unbounded or the unbounded column is not the current one. */
            if (max_unbounded >= 2 || (max_unbounded == 1 && ub != INF_POS)) {
               dual_lower_bound = INF_NEG;
            }
            else {
               /* Compute row maximum activity without the current column. */
               if (ub != INF_POS)
                  max_act -= ub * coef;

               double dual_lower_new = (row_rhs - max_act) / coef;
               if (dual_lower_new < dual_lower_bound) {
                  dual_lower_bound = dual_lower_new;
                  dual_lower_bound_row = row_index;
               }
            }
         }
      }
   }
}

/** Given the implied dual lower and upper bounds on all processes, find, for each finite bound a process and a row implying the bound. If all
 * processes store an empty row for a finite implied bound, then this bound is a dual fixing. */
void StochPresolverDualTightening::sync_dual_implied_bounds(std::vector<double>& dual_lower_bound, std::vector<ROW_INDEX>& dual_lower_bound_row,
      std::vector<double>& dual_upper_bound, std::vector<ROW_INDEX>& dual_upper_bound_row) {
   const size_t n_columns = dual_lower_bound.size();

   const BLOCK_INDEX block_link_vars(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1);

   const auto& lb = presolve_data.get_lower_bounds(block_link_vars);
   const auto& ub = presolve_data.get_upper_bounds(block_link_vars);

   std::vector<int> dual_lower_row_index;
   std::vector<int> dual_lower_row_node;
   std::vector<int> dual_upper_row_index;
   std::vector<int> dual_upper_row_node;

   dual_lower_row_index.reserve(n_columns);
   dual_lower_row_node.reserve(n_columns);
   dual_upper_row_index.reserve(n_columns);
   dual_upper_row_node.reserve(n_columns);

   /* Get min lower max upper bounds and their locations. */
   auto dual_lower_minloc = PIPS_MPIminlocArray(dual_lower_bound);
   auto dual_upper_maxloc = PIPS_MPImaxlocArray(dual_upper_bound);

   /* Iterate the min/maxloc arrays and update our local bounds. If a dual bound was found that is better than the current column bound, push a row to
    * dual_lower/upper_row_index/node. If our process found the bound, push our row, else, push negative dummy values for the allreduce. */
   for (size_t column = 0; column < n_columns; ++column) {
      double lb_col = lb[column];
      double ub_col = ub[column];
      auto elem_minloc = dual_lower_minloc[column];
      auto elem_maxloc = dual_upper_maxloc[column];

      dual_lower_bound[column] = elem_minloc.first;
      dual_upper_bound[column] = elem_maxloc.first;

      if (dual_lower_bound[column] > lb_col && dual_lower_bound[column] < ub_col) {
         /* We found a dual lower bound tightening. */
         if (elem_minloc.second == my_rank) {
            const auto row = dual_lower_bound_row[column];
            assert(!row.is_empty());

            dual_lower_row_index.push_back(row.index());
            if (!row.is_linking_row())
               dual_lower_row_node.push_back(row.node());
            else
               dual_lower_row_node.push_back(-2);
         }
         else {
            /* Dummy values for max allreduce. */
            dual_lower_row_index.push_back(0);
            dual_lower_row_node.push_back(-2);
         }
      }

      if (dual_upper_bound[column] < ub_col && dual_upper_bound[column] > lb_col) {
         /* We found a dual upper bound tightening. */
         if (elem_maxloc.second == my_rank) {
            const auto row = dual_upper_bound_row[column];
            assert(!row.is_empty());

            dual_upper_row_index.push_back(row.index());
            if (!row.is_linking_row())
               dual_upper_row_node.push_back(row.node());
            else
               dual_upper_row_node.push_back(-2);
         }
         else {
            /* Dummy values for max allreduce. */
            dual_upper_row_index.push_back(0);
            dual_upper_row_node.push_back(-2);
         }
      }
   }

   PIPS_MPImaxArrayInPlace(dual_lower_row_index);
   PIPS_MPImaxArrayInPlace(dual_lower_row_node);
   PIPS_MPImaxArrayInPlace(dual_upper_row_index);
   PIPS_MPImaxArrayInPlace(dual_upper_row_node);

   /* Extract the rows that will be responsible for postsolving the bound tightenings. */
   size_t pos_lower = 0;
   size_t pos_upper = 0;
   for (size_t column = 0; column < n_columns; ++column) {
      double lb_col = lb[column];
      double ub_col = ub[column];
      auto elem_minloc = dual_lower_minloc[column];
      auto elem_maxloc = dual_upper_maxloc[column];

      if (elem_minloc.first > lb_col && elem_minloc.first < ub_col) {
         int row_index = dual_lower_row_index[pos_lower];
         int row_node = dual_lower_row_node[pos_lower];
         bool linking = (row_node == -2);
         if (linking)
            row_node += 1;

         dual_lower_bound_row[column] = ROW_INDEX(SystemType::INEQUALITY_SYSTEM, row_node, row_index, linking);
         ++pos_lower;
      }

      if (elem_maxloc.first < ub_col && elem_maxloc.first > lb_col) {
         int row_index = dual_upper_row_index[pos_upper];
         int row_node = dual_upper_row_node[pos_upper];
         bool linking = (row_node == -2);
         if (linking)
            row_node += 1;

         dual_upper_bound_row[column] = ROW_INDEX(SystemType::INEQUALITY_SYSTEM, row_node, row_index, linking);
         ++pos_upper;
      }
   }
   assert(pos_lower == dual_lower_row_index.size());
   assert(pos_upper == dual_upper_row_index.size());
}

/** Apply the dual bound tightening and call the respective postsolve routine. Returns {n_tightened, n_fixed}. */
std::pair<int, int> StochPresolverDualTightening::dual_tighten_columns(int node, const std::vector<double>& dual_lower_bound,
      const std::vector<ROW_INDEX>& dual_lower_bound_row, const std::vector<double>& dual_upper_bound,
      const std::vector<ROW_INDEX>& dual_upper_bound_row, bool& infeasible) {
   if (infeasible)
      return {0, 0};

   const BLOCK_INDEX block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);

   size_t n_columns = dual_lower_bound.size();
   const auto& obj = presolve_data.get_objective(block);
   const auto& lb = presolve_data.get_lower_bounds(block);
   const auto& ub = presolve_data.get_upper_bounds(block);
   int n_tightened = 0;
   int n_fixed = 0;

   /* Tighten the column bounds of all columns we found tighter bounds for. If this is a fixing, in postsolve, nothing needs to be done. We simply
    * reintroduce the column, the column bound will stay tight and the dual multiplier of the changed column bound must be zero. If this is a dual
    * bound tightening, in postsolve we need shift the dual of the changed column bound to the row implying the bound (which is necessarily tight). */
   for (size_t column = 0; column < n_columns; ++column) {
      double obj_coef = obj[column];

      assert(dual_lower_bound[column] <= ub[column] && dual_upper_bound[column] >= lb[column]);

      if ((obj_coef < 0.0 && dual_lower_bound[column] == INF_POS) || (obj_coef > 0.0 && dual_upper_bound[column] == INF_NEG)) {
         infeasible_message(
               "Duals fixing found unbounded variable! Unbounded or Infeasible!", "StochPresolverDualTightening.C", "applyDualTighteningNonRoot");
         infeasible = true;
         return {n_tightened, n_fixed};
      }

      /* The column has no objective or locks in either direction. */
      if (dual_lower_bound[column] == INF_POS && dual_upper_bound[column] == INF_NEG)
         continue;

      /* The column has no locks in one direction and zero objective. We can remove it an all rows it appears in and in postsolve, simply set it
       * to satisfy all rows it is involved in. */
      if (dual_lower_bound[column] == INF_POS || dual_upper_bound[column] == INF_NEG) {
         assert(PIPSisZero(obj_coef));

         /* If the dual lower bound is infinity, column has no up-locks. We remove all down-locking rows. If dual_upper_bound[column] is infinity, the
          * column has down-locks and we remove all up locking rows. */
         const auto lock_free_direction = (dual_lower_bound[column] == INF_POS) ? BoundChangeType::UPPER : BoundChangeType::LOWER;

         remove_redundant_expression_with_col(COL_INDEX(node, column), lock_free_direction);
         continue;
      }

      /* Do not tighten because of tiny bound changes. */
      bool tighten_lower = PIPSisLT(lb[column], dual_lower_bound[column], tol_tiny_dual_bound_change);
      bool tighten_upper = PIPSisLT(dual_upper_bound[column], ub[column], tol_tiny_dual_bound_change);

      /* The column has zero objective coefficient and in either direction we can tighten its bounds. Only tighten the lb side for now. */
      if (tighten_lower && tighten_upper && PIPSisZero(obj_coef))
         tighten_upper = false;

      /* Lower bound was tightened. */
      if (tighten_lower) {
         const COL_INDEX col(node, column);
         const ROW_INDEX& row = dual_lower_bound_row[column];
         const bool is_fixing = dual_lower_bound[column] == ub[column];

         /* Do not use linking rows to tighten non-linking columns. This can potentially not be postsolved properly. */
         if (row.is_linking_row() && !col.is_linking_col())
            continue;

         /* If this is a linking column, then each process should be tightening the columns with the same row and at the same time. */
         assert_if_then(node == -1, PIPS_MPIisValueEqual(row.index()));

         bool _, is_infeasible;
         if (is_fixing) {
            assert(row.is_empty());
            PIPSdebugMessage("Dual fixing %s [%g, %g] to its upper bound\n", to_string(col).c_str(), lb[column], ub[column]);

            /* A dual fixing will automatically have zero bound dual in the tightened direction. No special postsolve needed. */
            presolve_data.postsolver->notify_fixed_column(col, lb[column], ub[column], ub[column], obj_coef,
                  presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM), presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

            presolve_data.fix_column(col, ub[column], is_infeasible);
            ++n_fixed;
         }
         else {
            PIPSdebugMessage(
                  "Dual tightening %s [%g, %g] lower bound to %g\n", to_string(col).c_str(), lb[column], ub[column], dual_lower_bound[column]);

            presolve_data.postsolver->notify_dual_tightened_column(col, lb[column], dual_lower_bound[column], BoundChangeType::LOWER,
                  presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM), row);

            presolve_data.update_bound(col, dual_lower_bound[column], BoundChangeType::LOWER, false, _, is_infeasible);
            ++n_tightened;
         }
         assert(!is_infeasible);

         /* Don't do the other if-case if this was a fixing. The column got removed already. */
         if (is_fixing)
            continue;
      }

      /* Upper bound was tightened. */
      if (tighten_upper) {
         const COL_INDEX col(node, column);
         const ROW_INDEX& row = dual_upper_bound_row[column];
         const bool is_fixing = dual_upper_bound[column] == lb[column];

         /* Do not use linking rows to tighten non-linking columns. This can potentially not be postsolved properly. */
         if (row.is_linking_row() && !col.is_linking_col())
            continue;

         /* If this is a linking column, then each process should be tightening the columns with the same row and at the same time. */
         assert_if_then(node == -1, PIPS_MPIisValueEqual(row.index()));

         bool _, is_infeasible;
         if (is_fixing) {
            assert(row.is_empty());
            PIPSdebugMessage("Dual fixing %s [%g, %g] to its lower bound\n", to_string(col).c_str(), lb[column], ub[column]);

            /* A dual fixing will automatically have zero bound dual in the tightened direction. No special postsolve needed. */
            presolve_data.postsolver->notify_fixed_column(col, lb[column], ub[column], lb[column], obj_coef,
                  presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM), presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

            presolve_data.fix_column(col, lb[column], is_infeasible);
            ++n_fixed;
         }
         else {
            PIPSdebugMessage(
                  "Dual tightening %s [%g, %g] upper bound to %g\n", to_string(col).c_str(), lb[column], ub[column], dual_upper_bound[column]);

            presolve_data.postsolver->notify_dual_tightened_column(col, ub[column], dual_upper_bound[column], BoundChangeType::UPPER,
                  presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM), row);

            presolve_data.update_bound(col, dual_upper_bound[column], BoundChangeType::UPPER, false, _, is_infeasible);
            ++n_tightened;
         }
         assert(!is_infeasible);
      }
   }

   return {n_tightened, n_fixed};
}

/** Remove a column and all rows it appears in. The column has no locks in lock_free_direction and zero objective. Store columns that cannot
 * directly be removed into stored_cols_redundant_expr. */
void StochPresolverDualTightening::remove_redundant_expression_with_col(const COL_INDEX& col, BoundChangeType lock_free_direction) {
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));
   /* Try to remove the column and its rows. If the column is a local column and has non-zeros in a linking row, we cannot remove it right now.
    * Instead, we store it for later. Local columns with linking row entries are first all moved to the linking row block and then removed normally.
    * By moving them first we ensure:
    *   a) no two processes remove the same row at the same time using different local columns.
    *   b) in postsolve when computing the values of the removed linking rows, we know that all processes are synchronized.
    */

   if (!col.is_linking_col() && nonlink_column_appears_in_linking_inequality(col)) {
      /* Store the column for later. */
      stored_cols_redundant_expr.push_back(col);
      stored_cols_direction.push_back(static_cast<int>(lock_free_direction));
      return;
   }

   /* Iterate the column and retrieve its rows, the row lhs and rhs on this process. We then push those on the poststack. Then, remove the column and
    * all collected rows. */
   const auto column_rows = collect_local_inequality_rows_of_col(col);
   const auto [lb, ub] = presolve_data.get_bounds(col);

   /* The column together with all its rows can be removed safely. Notify the postsolver and remove the column and rows. */
   presolve_data.postsolver->notify_redundant_expression(col, lb, ub, lock_free_direction, column_rows,
         presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM), presolve_data.get_lhs(SystemType::INEQUALITY_SYSTEM),
         presolve_data.get_rhs(SystemType::INEQUALITY_SYSTEM));

   /* Now, remove the rows and column. */
   for (const auto& row : column_rows) {
      presolve_data.remove_row(row);
   }

   presolve_data.remove_column(col);
}

/** Checks whether the given non-linking column appears in an inequality linking row. */
bool StochPresolverDualTightening::nonlink_column_appears_in_linking_inequality(const COL_INDEX& col) {
   assert(!col.is_linking_col());

   /* Check Dl_i. */
   const SparseStorageDynamic& dli_mat_tp =
         presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()))->getStorageDynamicTransposed();

   return dli_mat_tp.get_nnz(col.index()) > 0;
}

/** Iterate the given block along the given column and retrieve the columns rows. */
void StochPresolverDualTightening::collect_local_inequality_rows_of_col(const BLOCK_INDEX& block, int col, std::vector<ROW_INDEX>& rows) {
   const SparseStorageDynamic& mat_tp = presolve_data.getSparseGenMatrix(block)->getStorageDynamicTransposed();
   const auto col_ptr = mat_tp.getRowPtr(col);

   for (int inz = col_ptr.start; inz < col_ptr.end; ++inz) {
      const int irow = mat_tp.get_idx(inz);
      const ROW_INDEX row = block.row_from_block(irow);

      rows.push_back(row);
   }
}

/** Iterates the given column and retrieve its inequality rows.
 *
 * @note assumes that Dl_i is empty for non-linking rows!
 */
std::vector<ROW_INDEX> StochPresolverDualTightening::collect_local_inequality_rows_of_col(const COL_INDEX& col) {
   std::vector<ROW_INDEX> rows;
   const int nnz = presolve_data.get_nnz(col);
   rows.reserve(nnz);

   if (col.is_linking_col()) {
      /* C0, Dl0. */
      collect_local_inequality_rows_of_col(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1), col.index(), rows);
      collect_local_inequality_rows_of_col(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1), col.index(), rows);

      for (int node = 0; node < nChildren; ++node) {
         if (presolve_data.nodeIsDummy(node))
            continue;
         collect_local_inequality_rows_of_col(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node), col.index(), rows);
      }
   }
   else {
      collect_local_inequality_rows_of_col(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col.index(), rows);
   }

   return rows;
}

/** Append column which is non-zero only in Dl_i to the given arrays. */
void StochPresolverDualTightening::append_local_ineq_linking_part_to_arrays(const COL_INDEX& col, std::vector<double>& col_val_link,
      std::vector<int>& col_idx_link, std::vector<double>& col_lb, std::vector<double>& col_ub, std::vector<double>& col_obj,
      std::vector<int>& col_nnz_link, std::vector<int>& col_nnz_local) {
   assert(col.node() != -1);

   int j_col = col.index();

   const auto& d_matT =
         presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()))->getStorageDynamicTransposed();
   const auto& dl_matT =
         presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()))->getStorageDynamicTransposed();

   auto col_ptr_local = d_matT.getRowPtr(j_col);
   auto col_ptr_link = dl_matT.getRowPtr(j_col);

   /* arrays must be pre-allocated properly */
   assert(col_val_link.capacity() >= col_val_link.size() + (col_ptr_link.end - col_ptr_link.start));

   col_val_link.insert(col_val_link.end(), dl_matT.get_coef() + col_ptr_link.start, dl_matT.get_coef() + col_ptr_link.end);
   col_idx_link.insert(col_idx_link.end(), dl_matT.get_idx() + col_ptr_link.start, dl_matT.get_idx() + col_ptr_link.end);

   const auto [lb, ub] = presolve_data.get_bounds(col);

   col_lb.push_back(lb);
   col_ub.push_back(ub);
   col_obj.push_back(presolve_data.get_column_objective(col));
   col_nnz_link.push_back(col_ptr_link.end - col_ptr_link.start);
   col_nnz_local.push_back(col_ptr_local.end - col_ptr_local.start);
}

/** Move the rows collected in stored_cols_redundant_expr to linking columns. Then, remove these columns and their associated redundant expressions.
 */
void StochPresolverDualTightening::move_redundant_expression_columns_to_linking_columns_and_remove() {
   const int n_cols = static_cast<int>(stored_cols_redundant_expr.size());
   const bool update_row_data = false;

   /* Nothing to do. */
   if (PIPS_MPIgetSum(n_cols) == 0)
      return;

   int64_t nnz = 0;
   for (const auto& col : stored_cols_redundant_expr) {
      const BLOCK_INDEX bli_block = BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node());
      const SparseStorageDynamic& mat_tp = presolve_data.getSparseGenMatrix(bli_block)->getStorageDynamicTransposed();
      nnz += mat_tp.get_nnz(col.index());
   }

   /* We need to communicate the Dl_i part of the columns to all processes. Collect the local Dli part of the column. */
   std::vector<double> col_val_link;
   std::vector<int> col_idx_link;
   std::vector<double> col_lb;
   std::vector<double> col_ub;
   std::vector<double> col_obj;
   std::vector<int> col_nnz_link;
   std::vector<int> col_nnz_local;

   col_val_link.reserve(nnz);
   col_idx_link.reserve(nnz);
   col_lb.reserve(n_cols);
   col_ub.reserve(n_cols);
   col_obj.reserve(n_cols);
   col_nnz_link.reserve(n_cols);
   col_nnz_local.reserve(n_cols);

   /* First, gather values, indices, lb/ub, objective, and non-zeros of all local columns into long arrays. */
   for (const auto& col : stored_cols_redundant_expr) {
      append_local_ineq_linking_part_to_arrays(col, col_val_link, col_idx_link, col_lb, col_ub, col_obj, col_nnz_link, col_nnz_local);
   }

   /* Allreduce the Dl_i arrays. Remember, which ones are 'our' columns. */
   int my_nnz_beg, my_nnz_end;
   auto col_val_link_gathered = PIPS_MPIallgather(col_val_link);
   auto col_idx_link_gathered = PIPS_MPIallgather(col_idx_link);
   auto col_lb_gathered = PIPS_MPIallgather(col_lb);
   auto col_ub_gathered = PIPS_MPIallgather(col_ub);
   auto col_obj_gathered = PIPS_MPIallgather(col_obj);
   auto col_nnz_link_gathered = PIPS_MPIallgather(col_nnz_link);
   auto col_nnz_local_gathered = PIPS_MPIallgather(col_nnz_local, my_nnz_beg, my_nnz_end);
   auto stored_cols_direction_gathered = PIPS_MPIallgather(stored_cols_direction);

   if (my_rank == 0) {
      PIPSdebugMessage("Gathered %zu new C_i/Dl_0 columns.", col_nnz_link_gathered.size());
   }

   /* Append the columns to C_i/Dl_0. */
   std::vector<COL_INDEX> new_cols;
   new_cols.reserve(col_nnz_link_gathered.size());

   int64_t col_pos = 0;
   for (int i_col_gathered = 0; i_col_gathered < static_cast<int>(col_nnz_link_gathered.size()); ++i_col_gathered) {
      COL_INDEX old_col;
      const bool my_col = my_nnz_beg <= i_col_gathered && i_col_gathered < my_nnz_end;

      if (my_col)
         old_col = stored_cols_redundant_expr[i_col_gathered - my_nnz_beg];
      else
         old_col = COL_INDEX::EMPTY_COL();

      /* If this was our local column, our process will append a local B_i column to A_i. All processes append the Dl_i part to Dl_0. */
      COL_INDEX new_col;

      if (my_col) {
         const SparseStorageDynamic& c_mat_tp =
               presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, old_col.node()))
                     ->getStorageDynamicTransposed();

         const auto col_ptr = c_mat_tp.getRowPtr(old_col.index());
         const double* val_c = c_mat_tp.get_coef() + col_ptr.start;
         const int* idx_c = c_mat_tp.get_idx() + col_ptr.start;

         assert(col_ptr.end - col_ptr.start == col_nnz_local_gathered[i_col_gathered]);

         new_col = presolve_data.append_ineq_column_to_linking_columns(old_col.node(), val_c, idx_c, col_nnz_local_gathered[i_col_gathered],
               col_val_link_gathered.data() + col_pos, col_idx_link_gathered.data() + col_pos, col_nnz_link_gathered[i_col_gathered],
               col_lb_gathered[i_col_gathered], col_ub_gathered[i_col_gathered], col_obj_gathered[i_col_gathered], update_row_data);
      }
      else {
         /* Empty columns node == -1, so exactly what we need to pass as the non-owning process. */
         new_col = presolve_data.append_ineq_column_to_linking_columns(old_col.node(), nullptr, nullptr, col_nnz_local_gathered[i_col_gathered],
               col_val_link_gathered.data() + col_pos, col_idx_link_gathered.data() + col_pos, col_nnz_link_gathered[i_col_gathered],
               col_lb_gathered[i_col_gathered], col_ub_gathered[i_col_gathered], col_obj_gathered[i_col_gathered], update_row_data);
      }

      col_pos += col_nnz_link_gathered[i_col_gathered];

      presolve_data.postsolver->notify_column_moved(old_col, new_col);
      new_cols.push_back(new_col);

      /* Remove the local column. */
      if (old_col != COL_INDEX::EMPTY_COL()) {
         presolve_data.remove_column(old_col, update_row_data);
      }
   }
   /* Clear all now removed columns. */
   stored_cols_redundant_expr.clear();

   assert(stored_cols_direction_gathered.size() == stored_cols_direction_gathered.size());
   /* Now, iterate the newly moved columns and remove them together with their redundant rows. */
   for (int j_col = 0; j_col < static_cast<int>(stored_cols_direction_gathered.size()); ++j_col) {
      remove_redundant_expression_with_col(new_cols[j_col], static_cast<BoundChangeType>(stored_cols_direction_gathered[j_col]));
   }

   /* We should not have stored new cols by calling remove_redundant_expression_with_col. */
   assert(stored_cols_redundant_expr.empty());
}
