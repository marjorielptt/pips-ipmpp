/** Presolver to aggregate singleton columns.
 *
 * Similar to the singleton rows presolver, we run a loop, trying to eliminate singleton rows alternating between local (B/D_i) and global (B/D_0,
 * B/Dl_0) singleton columns. The presolver never removes singleton columns that appear in A/C_i or B/Dl_i as these get permuted by the permutation
 * presolver to B/D_i and B/Dl_0, respectively.
 *
 * Singleton removal works as follows:
 * while (!too_many_rounds && singletons_left)
 *   - collect local singleton columns
 *   - exhaustively remove local (in B/D_i) singleton columns collecting newly created ones
 *   - allreduce nonzero changes and linking row activity and side changes
 *   - collect linking singleton columns
 *   - exhaustively remove global (in B/D_0 and B/Dl_0) singleton columns collecting newly created ones
 */

// TODO : distinguish between fixing and removals when printing the stats
// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "StochPresolverSingletonColumns.h"
#include "DistributedVectorUtilities.h"

#include <queue>

StochPresolverSingletonColumns::StochPresolverSingletonColumns(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb),
      n_max_removal_rounds(pipsipmpp_options::get_int_parameter("PRESOLVE_SINGLETON_COLUMNS_MAX_ROUNDS")) {
}

PresolveStatus StochPresolverSingletonColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   bool unbounded = false;

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
      std::cout << "--- Before singleton columns presolving:\n";
   }
   countRowsCols();
#endif

   int n_round = 0;
   int n_removed_last = -1;
   int n_removed_local = 0;
   int n_removed_global = 0;

   /* Singleton removal is done in a two stage approach. First, we collect all local singletons and remove them. Newly created singletons are added to
    * the singleton queue. We skip global singletons in the queue. After processing all local singletons, we communicate the non-zero changes and
    * collect and process all global singletons. Again, newly created singletons are added to the queue but when encountering local singletons in the
    * queue, we skip them.
    *
    * This process can probably ping-pong very long. We set a strict limit on the amount of rounds we do.
    *
    * We only process local singletons that appear in B/D_i blocks. Singletons in B/Dl_i are moved by the permutation presolver to B/Dl0.
    * Similarly, we only process global singletons that appear in the B/C_0 and B/Dl_0 blocks. Singletons in the A/C_i blocks are moved by the
    * permutation presolver to B/Di.
    */
   while (!unbounded && n_removed_last != 0 && n_round < n_max_removal_rounds) {
      ++n_round;

      /* Collect local singletons and run local singleton removal. */
      std::queue<COL_INDEX> local_singletons = collect_local_singletons();

      /* Exhaustively remove local singleton columns. */
      while (!local_singletons.empty() && !unbounded) {
         const COL_INDEX col = local_singletons.front();
         local_singletons.pop();

         /* Only remove local singleton columns for now. */
         if (col.is_linking_col())
            continue;

         /* Remove the singleton and append newly created singletons to the queue. */
         const bool removed = try_remove_singleton_column(col, unbounded, local_singletons);
         if (removed)
            ++n_removed_local;
      }

      PIPS_MPIgetLogicOrInPlace(unbounded);

      if (unbounded)
         break;

      /* Communicate the non-zero changes caused by the local column removal. Also update the linking row activities and bounds as we might use them
       * to aggregate B/Dl0 columns. */
      presolve_data.allreduceAndApplyNnzChanges();
      presolve_data.allreduceAndApplyBoundChanges();
      presolve_data.allreduceAndApplyLinkingRowActivities();

      /* Collect global singletons. */
      std::queue<COL_INDEX> global_singletons = collect_global_singletons();

      /* Exhaustively remove global singletons. This is done at the same time by all processes. */
      while (!global_singletons.empty() && !unbounded) {
         const COL_INDEX col = global_singletons.front();
         global_singletons.pop();

         /* Only remove global singletons, e.g., linking columns. */
         if (!col.is_linking_col())
            continue;

         /* Remove the singleton and append newly created singletons to the queue. */
         const bool removed = try_remove_singleton_column(col, unbounded, global_singletons);
         if (removed)
            ++n_removed_global;
      }

      n_removed_last = PIPS_MPIgetSum(n_removed_local) + n_removed_global;
   }

   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();

   PIPS_MPIgetSumInPlace(n_removed_local, MPI_COMM_WORLD);

   const int n_removed = n_removed_local + n_removed_global;
   statistics.num_fixed_cols += n_removed;

   if (n_removed != 0)
      status = PresolveStatus::SUCCESS;

   if (unbounded)
      status = PresolveStatus::UNBOUNDED;

   if (my_rank == 0 && verbosity > 1) {
      std::cout << "--- After singleton columns presolving:\n";
      std::cout << "\tRemoved columns during singleton column elimination: " << n_removed << "\n";
   }
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "SinCol:\t removed " << n_removed << " cols\n";

#ifndef NDEBUG
   countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
#endif

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return status;
}

/** Collect singletons in
 *   - B/D_i and B/Dl_i if collect_global == false.
 *   - B/D_0, B/Dl_0 and A/C_i if collect_global == true.
 */
std::queue<COL_INDEX> StochPresolverSingletonColumns::collect_singletons(bool collect_global) const {
   std::queue<COL_INDEX> singletons;

   if (collect_global) {
      /* Iterate the linking columns and collect the ones with one non-zero. */
      for (int j_col = 0; j_col < presolve_data.n_linking_vars(); ++j_col) {
         const COL_INDEX col(-1, j_col);

         if (presolve_data.get_nnz(col) == 1)
            singletons.push(col);
      }
   }
   else {
      /* Iterate all local nodes and all columns within these nodes and collect columns with one non-zero. */
      for (int node = 0; node < nChildren; ++node) {
         if (presolve_data.nodeIsDummy(node))
            continue;

         const int n_col = presolve_data.get_nnz_col(node).length();
         for (int j_col = 0; j_col < n_col; ++j_col) {
            const COL_INDEX col(node, j_col);

            if (presolve_data.get_nnz(col) == 1)
               singletons.push(col);
         }
      }
   }

   return singletons;
}

/** Given a singleton column y \in [lb, ub] and its row
 *   lhs <= y + a'x <= rhs
 *
 * If the column is implied free by the row:
 *   lb <= min{rhs - a'x}
 * and
 *   max{lhs - a'x} <= ub
 * depending on cost(y) = c_y we either aggregate
 *   y = lhs - a'x for c_y > 0
 * or
 *   y = rhs - a'x for c_y < 0.
 * This includes the case of on bound, lhs, or rhs being infinite. In this case, we might detect unboundedness of the problem. If the column is being
 * aggregated, append newly created singleton columns to singleton_queue.
 *
 * @note: We only remove singleton columns who's rows lie in B/D_0, B/Dl_0, or B/D_i. For columns in A/C_i and B/Dl_i we wait for the permutation
 * presolver.
 */
bool StochPresolverSingletonColumns::try_remove_singleton_column(const COL_INDEX& col, bool& unbounded, std::queue<COL_INDEX>& singleton_queue) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));

   if (unbounded)
      return false;

   if (presolve_data.was_removed(col) || presolve_data.get_nnz(col) != 1)
      return false;

   PIPSdebugMessage("Checking singleton column %s", to_string(col).c_str());

   /* find the associated row */
   ROW_INDEX row = find_suitable_row_for_singleton_column(col);

   if (row.is_empty()) {
      PIPSdebugMessage("Singleton column lies in A/C_i or B/Dl_i. Wait for permutation presolver.");
      return false;
   }

#ifdef PIPS_DEBUG
   if (col.node() != -1 || my_rank == 0) {
      PIPSdebugMessage("Column appears in %s", to_string(row).c_str());
      presolve_data.writeRowLocalToStreamDense(std::cout, row);
   }
#endif

   /* Check whether col is free/implied free. */
   bool lb_implied_free = false;
   bool ub_implied_free = false;
   const auto [lhs, rhs] = presolve_data.get_bounds(row);
   const auto [lb, ub] = presolve_data.get_bounds(col);
   const double obj_coef = presolve_data.get_column_objective(col);
   const double singleton_coef = presolve_data.getRowCoeff(row, col);

   // TODO : we should probably not do anything if the coefficient of the column we are looking at is too small
   check_implied_free(col, row, lb_implied_free, ub_implied_free);
   PIPSdebugMessage("Check column implied free; lb : %s, ub : %s", lb_implied_free ? "true" : "false", ub_implied_free ? "true" : "false");

   if (lb_implied_free && ub_implied_free) {
      BoundChangeType dir;
      if (PIPSisZero(obj_coef))
         dir = (rhs == INF_POS) ? BoundChangeType::LOWER : BoundChangeType::UPPER;
      else
         dir = (obj_coef * singleton_coef > 0.0) ? BoundChangeType::LOWER : BoundChangeType::UPPER;

      const auto [lb, ub] = presolve_data.get_bounds(col);

      /* Check whether problem is unbounded. */
      if (!PIPSisZero(obj_coef) && ((dir == BoundChangeType::LOWER && lhs == INF_NEG && lb == INF_NEG) ||
                                         (dir == BoundChangeType::UPPER && rhs == INF_POS && ub == INF_POS))) {
         infeasible_message("Found unbounded singleton column variable", "StochPresolverSingletonColumns.C", "removeSingletonColumn");
         unbounded = true;
         return false;
      }

      /* Multi-aggregate the singleton with our row. */
      remove_column_singleton(row, col, dir, singleton_coef, obj_coef, singleton_queue);

      return true;
   }
   else if (row.is_equality() && PIPSisZero(obj_coef) && (lb == INF_NEG || ub == INF_POS)) {

      /* Do not use local columns to move linking rows. Wait for the permutation presolver to permute them first. */
      if (row.is_linking_row() && col.node() != -1) {
         PIPSdebugMessage("Column is local column in linking row. Skip removal.");
         return false;
      }

      /* Even if the column is not implied free, we might still be able to remove it. For a row and columns s with cost(s) = 0 and either lb ==
       * INF_NEG or ub == INF_POS, with a'x + a_s s = c we have a'x / a_s = c / a_s - s.
       *
       * The lower/upper bound of s might not be implied free but imply
       *   a'x / a_s <= c / a_s - l
       * if l != INF_NEG or
       *   a'x / a_s >= c / a_s - u
       * if u != INF_POS. Adding the respective inequality to the problem would make s implied free, so we could aggregate s = c - a'x. Since s is a
       * singleton and cost(s) is zero, this effectively removes the row and s. In postsolve we recover s = c - a'x . */
      PIPSdebugMessage("Removing slack variable %s [%g, %g] from row %s\n", to_string(col).c_str(), lb, ub, to_string(row).c_str());
#ifdef PIPS_DEBUG
      presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif

      double lhs_new, rhs_new;
      if (lb != INF_NEG) {
         lhs_new = INF_NEG;
         rhs_new = rhs / singleton_coef - lb;
      }
      else {
         lhs_new = rhs / singleton_coef - ub;
         rhs_new = INF_POS;
      }

      const int n_rows_ineq_node = presolve_data
                                         .getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM,
                                               (row.is_linking_row() ? BlockType::BL_MAT : BlockType::B_MAT), row.node()))
                                         ->n_rows();

      /* Notify the poststack and mark row and col as removed. */
      const ROW_INDEX new_row(SystemType::INEQUALITY_SYSTEM, row.node(), n_rows_ineq_node, row.is_linking_row());
      presolve_data.postsolver->notify_slack_variable(
            col, lb, ub, singleton_coef, row, new_row, rhs, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM));

      /* Remove s and append a'x / a_s <= c /a_s - l or a'x >= c / a_s - u, and remove the original row. */
      presolve_data.remove_column(col);
      const auto new_row_tmp = presolve_data.append_row_to_system(SystemType::INEQUALITY_SYSTEM, row, 1.0 / singleton_coef, lhs_new, rhs_new);

   #ifdef PIPS_DEBUG
         PIPSdebugMessage("Added new row %s to imply the %s bound", to_string(new_row).c_str(), (lb != INF_NEG ? "upper" : "lower"));
         presolve_data.writeRowLocalToStreamDense(std::cout, new_row);
   #endif
      presolve_data.remove_row(row);

      (void)new_row_tmp;
      assert(new_row_tmp == new_row);

      return true;
   }
   else {
      PIPSdebugMessage("Column not implied free. Continuing.");
      return false;
   }
}

/** Find the row to a given singleton. We only look for rows in B/D_i, B/D_0, and B/Dl_0. If the respective matrices do not contain the singleton
 * column's row, return an EMPTY_ROW. */
ROW_INDEX StochPresolverSingletonColumns::find_suitable_row_for_singleton_column(const COL_INDEX& col) const {
   const int col_index = col.index();
   int row_index = -1;

   assert(!col.is_empty());
   assert(-1 <= col.node() && col.node() < nChildren);
   assert(!presolve_data.nodeIsDummy(col.node()));

   if (col.node() == -1) {
      /* Check B/D_0 and B/Dl_0. */
      const BLOCK_INDEX b0_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1);
      row_index = find_row_for_singleton_column(b0_block, col_index);
      if (row_index != -1)
         return b0_block.row_from_block(row_index);

      const BLOCK_INDEX bl0_block(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1);
      row_index = find_row_for_singleton_column(bl0_block, col_index);
      if (row_index != -1)
         return bl0_block.row_from_block(row_index);

      const BLOCK_INDEX d0_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1);
      row_index = find_row_for_singleton_column(d0_block, col_index);
      if (row_index != -1)
         return d0_block.row_from_block(row_index);

      const BLOCK_INDEX dl0_block(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1);
      row_index = find_row_for_singleton_column(dl0_block, col_index);
      if (row_index != -1)
         return dl0_block.row_from_block(row_index);
   }
   else {
      /* Check B/Di. */
      const BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node());
      row_index = find_row_for_singleton_column(bi_block, col_index);
      if (row_index != -1)
         return bi_block.row_from_block(row_index);

      const BLOCK_INDEX di_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node());
      row_index = find_row_for_singleton_column(di_block, col_index);
      if (row_index != -1)
         return di_block.row_from_block(row_index);
   }

   return ROW_INDEX::EMPTY_ROW();
}

/** Check whether the singleton column col has its associated row in the specified block. Returns -1 if col is empty in block. */
int StochPresolverSingletonColumns::find_row_for_singleton_column(const BLOCK_INDEX& block, int col) const {
   const auto& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamicTransposed();
   assert(0 <= col && col < mat.n_rows());

   if (mat.getRowPtr(col).start != mat.getRowPtr(col).end) {
      assert((mat.getRowPtr(col).end - mat.getRowPtr(col).start) == 1);
      return mat.get_idx(mat.getRowPtr(col).start);
   }
   else
      return -1;
}

void StochPresolverSingletonColumns::check_implied_free(const COL_INDEX& col, const ROW_INDEX& row, bool& lb_implied_free, bool& ub_implied_free) {
   assert(!col.is_empty());
   assert(!row.is_empty());

   ub_implied_free = lb_implied_free = false;

   /* check whether free */
   const double ixupp = getSimpleVecFromColStochVec(*presolve_data.getPresProb().primal_upper_bound_indicators, col);
   const double ixlow = getSimpleVecFromColStochVec(*presolve_data.getPresProb().primal_lower_bound_indicators, col);

   if (PIPSisZero(ixupp))
      ub_implied_free = true;
   if (PIPSisZero(ixlow))
      lb_implied_free = true;

   /* check whether bound tightening found bounds from the variables row that make it implied free */
   ub_implied_free = ub_implied_free || presolve_data.varBoundImpliedFreeBy(true, col, row);
   lb_implied_free = lb_implied_free || presolve_data.varBoundImpliedFreeBy(false, col, row);
}

void StochPresolverSingletonColumns::remove_column_singleton(
      const ROW_INDEX& row, const COL_INDEX& col, BoundChangeType dir, double col_coef, double obj_coef, std::queue<COL_INDEX>& singleton_queue) {
   assert(!col.is_empty());
   assert(!row.is_empty());

   const auto [lhs, rhs] = presolve_data.get_bounds(row);
   const auto [lb, ub] = presolve_data.get_bounds(col);

   if (col.node() != -1 || my_rank == 0) {
      PIPSdebugMessage("Aggregating implied free %s \\in [%g, %g], cost %g, with %s to %s", to_string(col).c_str(), lb, ub, obj_coef,
            to_string(row).c_str(), dir == BoundChangeType::LOWER ? "lhs" : "rhs");
   }

   presolve_data.postsolver->notify_singleton_column(
         row, col, lhs, rhs, obj_coef, col_coef, lb, ub, presolve_data.getSystemMatrix(row.system_type()), dir == BoundChangeType::UPPER);

   /* Adapt objective from multi-aggregation. */
   presolve_data.multi_aggregate_in_objective(row, col, obj_coef, col_coef, dir);

   /* Remove row and column. */
   presolve_data.remove_row(row, &singleton_queue);
   presolve_data.remove_column(col);
}
