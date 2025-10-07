/** Presolver to eliminate singleton rows from the problem.
 *
 * Similar to the singleton columns presolver, we run a loop, eliminating singleton rows alternating between local singleton rows in B/D_i and global
 * singleton rows in B0/D0. The presolver never removes singleton rows appearing in A/C_i, these are permuted to B/D_0 by the permutation presolver.
 * Similarly, it never removes singletons rows appearing in B/Dl_i as these get permuted to B/Dl_0.
 *
 * Singleton row removal works as follows:
 * while (!too_many_rounds && singletons_left)
 *   - collect local singleton rows
 *   - exhaustively remove local singleton rows in B/D_i collecting newly created ones
 *   - allreduce non-zero changes
 *   - collect global (B/D_0 and linking rows) singleton rows
 *   - exhaustively remove singleton rows in B/D_0 and B/Dl_0 collecting newly created ones
 *
 * TODO: this currently has no numerics thresholds. E.g. critical rows 1e-8 x = 1e-7 or 1e10 x = 1e10 are not treated with care.
 */

// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "StochPresolverSingletonRows.h"
#include "DistributedVectorUtilities.h"

#include <limits>
#include <iostream>
#include <algorithm>

StochPresolverSingletonRows::StochPresolverSingletonRows(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb), n_max_removal_rounds(pipsipmpp_options::get_int_parameter("PRESOLVE_SINGLETON_ROWS_MAX_ROUNDS")) {
}

PresolveStatus StochPresolverSingletonRows::applyPresolving() {
   assert(presolve_data.presolve_dataInSync());
   assert(presolve_data.reductionsEmpty());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   bool infeasible = false;

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << "\n";
      std::cout << "--- Before singleton Row Presolving:" << "\n";
   }
   countRowsCols();
#endif

   int n_round = 0;
   int n_removed_last = -1;
   int n_removed_local = 0;
   int n_removed_global = 0;

   while (!infeasible && n_removed_last != 0 && n_round < n_max_removal_rounds) {
      ++n_round;

      /* Collect local singletons and run local singleton removal. */
      std::queue<ROW_INDEX> local_singletons = collect_singletons(false);

      /* Exhaustively remove local singleton rows. */
      while (!local_singletons.empty() && !infeasible) {
         const ROW_INDEX row = local_singletons.front();
         local_singletons.pop();

         /* Only remove local singleton rows, e.g., rows not in node -1. */
         if (row.node() == -1)
            continue;

         /* Remove the singleton row and append newly created singletons to the queue. */
         const bool removed = remove_singleton_row(row, infeasible, local_singletons);
         if (removed)
            ++n_removed_local;
      }

      PIPS_MPIgetLogicOrInPlace(infeasible);

      if (infeasible)
         break;

      /* Communicate non-zero changes to detect more singleton rows in the root node. */
      presolve_data.allreduceAndApplyNnzChanges();

      /* Collect global singletons. */
      std::queue<ROW_INDEX> global_singletons = collect_singletons(true);
      while (!global_singletons.empty() && !infeasible) {
         const ROW_INDEX row = global_singletons.front();
         global_singletons.pop();

         /* Only remove global singleton rows. */
         if (row.node() != -1)
            continue;

         const bool removed = remove_singleton_row(row, infeasible, global_singletons);
         if (removed)
            ++n_removed_global;
      }

      n_removed_last = PIPS_MPIgetSum(n_removed_local) + n_removed_global;
   }

   presolve_data.allreduceAndApplyNnzChanges();

   PIPS_MPIgetSumInPlace(n_removed_local, MPI_COMM_WORLD);

   const int n_removed = n_removed_local + n_removed_global;
   statistics.num_rows_removed += n_removed;

   if (n_removed != 0)
      status = PresolveStatus::SUCCESS;

   if (infeasible)
      status = PresolveStatus::INFEASIBLE;

   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceObjOffset();

   if (my_rank == 0 && verbosity > 1)
      std::cout << "\tRemoved singleton rows during singleton row elimination: " << n_removed << "\n";
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "SinRow:\t removed " << n_removed << " rows" << "\n";

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After singleton row presolving:" << "\n";
   countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << "\n";
#endif

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return status;
}

/** Remove the given singleton row
 *  lhs <= a x <= rhs
 * and replace is with the column bounds
 *  lhs / a <= x <= rhs / a or lhs / a >= x >= rhs / a, for a negative.
 *
 * Appends any newly found singletons to singleton_queue.
 *
 * @note: We only remove singleton rows who's entries lie in B/D_0, B/Dl_0, or B/D_i. For rows with entries in A/C_i and B/Dl_i we wait for the
 * permutation presolver to move these to B/D_i and B/Dl_0, respectively.
 */
bool StochPresolverSingletonRows::remove_singleton_row(const ROW_INDEX& row, bool& infeasible, std::queue<ROW_INDEX>& singleton_queue) {
   assert(!presolve_data.nodeIsDummy(row.node()));

   if (infeasible)
      return false;

   if (presolve_data.get_nnz(row) != 1 || presolve_data.was_removed(row))
      return false;

#ifdef PIPS_DEBUG
   if (row.node() != -1 || my_rank == 0) {
      PIPSdebugMessage("Removing singleton row %s.", to_string(row).c_str());
      presolve_data.writeRowLocalToStreamDense(std::cout, row);
   }
#endif

   PIPSdebugMessage("Checking singleton row %s", to_string(row).c_str());

   /* find the associated column */
   COL_INDEX col = find_suitable_column_for_singleton_row(row);

   if (col.is_empty()) {
      PIPSdebugMessage("Singleton row's entry lies in A/C_i or B/Dl_i. Wait for permutation presolver.");
      return false;
   }

   double lb_implied = INF_NEG;
   double ub_implied = INF_POS;
   const double coef = presolve_data.getRowCoeff(row, col);
   const auto [lhs, rhs] = presolve_data.get_bounds(row);

   assert(!PIPSisZero(coef));

   /* Compute the bounds implied by the singleton row. */
   if (row.is_equality()) {
      lb_implied = ub_implied = rhs / coef;
   }
   else {
      if (coef > 0.0) {
         if (lhs != INF_NEG)
            lb_implied = lhs / coef;

         if (rhs != INF_POS)
            ub_implied = rhs / coef;
      }
      else {
         if (lhs != INF_NEG)
            ub_implied = lhs / coef;

         if (rhs != INF_POS)
            lb_implied = rhs / coef;
      }
   }
   assert(lb_implied != INF_NEG || ub_implied != INF_POS);
   assert_if_then_else(row.is_equality(), lb_implied == ub_implied, lb_implied <= ub_implied);

   if (row.node() != -1 || my_rank == 0) {
      PIPSdebugMessage("Removing singleton row and updating %s bounds to [%g, %g]", to_string(col).c_str(), lb_implied, ub_implied);
   }

   const auto [lb_old, ub_old] = presolve_data.get_bounds(col);

   /* adjust bounds of column */
   bool updated = false;
   bool updated_lb = false;
   bool updated_ub = false;

   if (lb_implied > lb_old) {
      presolve_data.update_bound(col, lb_implied, BoundChangeType::LOWER, false, updated_lb, infeasible);
      if (infeasible) {
         infeasible_message("Detected infeasible bound!", "StochPresolverSingletonRows.C", "remove_singleton_row");
         return false;
      }
   }

   if (ub_implied < ub_old) {
      presolve_data.update_bound(col, ub_implied, BoundChangeType::UPPER, false, updated_ub, infeasible);
      if (infeasible) {
         infeasible_message("Detected infeasible bound!", "StochPresolverSingletonRows.C", "remove_singleton_row");
         return false;
      }
   }

   updated = updated_lb || updated_ub;

   /* notify postsolver */
   if (updated) {
      presolve_data.postsolver->notifySingletonRowBoundsTightened(row, col, lb_old, ub_old, lb_implied, ub_implied, coef);
   }

   const auto [lb_new, ub_new] = presolve_data.get_bounds(col);

   /* Remove the new redundant row. */
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));

   presolve_data.postsolver->notifyRedundantRow(row, lhs != INF_NEG, rhs != INF_POS, lhs, rhs, presolve_data.getSystemMatrix(row.system_type()));
   presolve_data.remove_row(row);

   /* Remove the fixed column and track newly created singleton rows. */
   if (PIPSisEQ(lb_new, ub_new)) {
      const double fixing_value = (lb_new != ub_new) ? (lb_new + ub_new) / 2.0 : lb_new;
      const double obj_coef = presolve_data.get_objective(col);

      presolve_data.postsolver->notify_fixed_column(col, lb_new, ub_new, lb_new, obj_coef, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM),
            presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

      bool is_infeasible;
      presolve_data.fix_column(col, fixing_value, is_infeasible, true, true, &singleton_queue);
      assert(!is_infeasible);
   }

   return true;
}

/** Collect singleton rows in
 *   - A/C_i and B/D_i if collect_global == false.
 *   - B/D_0, B/Dl_0 and collect_global == true.
 */
std::queue<ROW_INDEX> StochPresolverSingletonRows::collect_singletons(bool collect_global) const {
   std::queue<ROW_INDEX> singletons;

   if (collect_global) {
      /* Iterate B/D_0 and the linking rows and collect singleton rows. */
      const BLOCK_INDEX b0_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1);
      const int n_row_b0 = presolve_data.get_nnz_row(b0_block).length();
      for (int i_row = 0; i_row < n_row_b0; ++i_row) {
         const ROW_INDEX row = b0_block.row_from_block(i_row);

         if (presolve_data.get_nnz(row) == 1)
            singletons.push(row);
      }

      const BLOCK_INDEX d0_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1);
      const int n_row_d0 = presolve_data.get_nnz_row(d0_block).length();
      for (int i_row = 0; i_row < n_row_d0; ++i_row) {
         const ROW_INDEX row = d0_block.row_from_block(i_row);

         if (presolve_data.get_nnz(row) == 1)
            singletons.push(row);
      }

      /* Iterate B/Dl_0. */
      const int n_linking_eq = presolve_data.n_linking_rows(SystemType::EQUALITY_SYSTEM);
      for (int i_row = 0; i_row < n_linking_eq; ++i_row) {
         const ROW_INDEX row(SystemType::EQUALITY_SYSTEM, -1, i_row, true);

         if (presolve_data.get_nnz(row) == 1)
            singletons.push(row);
      }

      const int n_linking_ineq = presolve_data.n_linking_rows(SystemType::INEQUALITY_SYSTEM);
      for (int i_row = 0; i_row < n_linking_ineq; ++i_row) {
         const ROW_INDEX row(SystemType::INEQUALITY_SYSTEM, -1, i_row, true);

         if (presolve_data.get_nnz(row) == 1)
            singletons.push(row);
      }
   }
   else {
      /* Iterate all local nodes and collect singleton rows. */
      for (int node = 0; node < nChildren; ++node) {
         if (presolve_data.nodeIsDummy(node))
            continue;

         /* [A_i B_i] */
         const BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
         const int n_row_eq = presolve_data.get_nnz_row(bi_block).length();

         for (int i_row = 0; i_row < n_row_eq; ++i_row) {
            const ROW_INDEX row = bi_block.row_from_block(i_row);

            if (presolve_data.get_nnz(row) == 1) {
               singletons.push(row);
            }
         }

         /* [C_i D_i] */
         const BLOCK_INDEX di_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node);
         const int n_row_ineq = presolve_data.get_nnz_row(di_block).length();
         for (int i_row = 0; i_row < n_row_ineq; ++i_row) {
            const ROW_INDEX row = di_block.row_from_block(i_row);

            if (presolve_data.get_nnz(row) == 1) {
               singletons.push(row);
            }
         }
      }
   }

   return singletons;
}

/** Find the column to a given singleton row. We only look for column in B/D_i, B/D_0, and B/Dl_0. If the respective matrices do not contain the
 * singleton rows's column, return an EMPTY_COL. */
COL_INDEX StochPresolverSingletonRows::find_suitable_column_for_singleton_row(const ROW_INDEX& row) const {
   const int row_index = row.index();

   int col_index = -1;

   assert(!row.is_empty());
   assert(-1 <= row.node() && row.node() < nChildren);
   assert(!presolve_data.nodeIsDummy(row.node()));

   if (row.node() == -1) {
      if (row.is_linking_row()) {
         /* Check B/Dl_0 for the singleton's entry. */
         const BLOCK_INDEX bdl0_block(row.system_type(), BlockType::BL_MAT, -1);
         col_index = find_col_for_singleton_row(bdl0_block, row_index);
         if (col_index != -1)
            return bdl0_block.col_from_block(col_index);
      }
      else {
         /* Check B/D_0 for the singleton's entry. */
         const BLOCK_INDEX bd0_block(row.system_type(), BlockType::B_MAT, -1);
         col_index = find_col_for_singleton_row(bd0_block, row_index);
         if (col_index != -1)
            return bd0_block.col_from_block(col_index);
      }
   }
   else {
      /* Check B/Di for the singleton's entry. */
      const BLOCK_INDEX bdi_block(row.system_type(), BlockType::B_MAT, row.node());
      col_index = find_col_for_singleton_row(bdi_block, row_index);
      if (col_index != -1)
         return bdi_block.col_from_block(col_index);
   }

   return COL_INDEX::EMPTY_COL();
}

/** Check whether the singleton row has its associated column in the specified block. Returns -1 if row is empty in block. */
int StochPresolverSingletonRows::find_col_for_singleton_row(const BLOCK_INDEX& block, int row) const {
   const auto& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();
   assert(0 <= row && row < mat.n_rows());

   if (mat.getRowPtr(row).start != mat.getRowPtr(row).end) {
      assert((mat.getRowPtr(row).end - mat.getRowPtr(row).start) == 1);
      return mat.get_idx(mat.getRowPtr(row).start);
   }
   else
      return -1;
}
