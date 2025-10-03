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

      /* TODO: the column has no locks in one direction and zero objective. We can remove it an all rows it appears in and in postsolve, simply set it
       * to satisfy all rows it is involved in. */
      if (dual_lower_bound[column] == INF_POS || dual_upper_bound[column] == INF_NEG)
         continue;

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
