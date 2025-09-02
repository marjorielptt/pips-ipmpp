/*
 * StochPresolverSingletonColumns.C
 *
 *  Created on: 08.05.2018
 *    Author: bzfuslus
 */

// TODO : distinguish between fixing and removals when printing the stats
// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "StochPresolverSingletonColumns.h"
#include "DistributedVectorUtilities.h"

StochPresolverSingletonColumns::StochPresolverSingletonColumns(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb), local_singletons(false),
      n_linking_rows_eq(dynamic_cast<const DistributedVector<double>&>(*origProb.equality_rhs).last->length()),
      n_linking_rows_ineq(dynamic_cast<const DistributedVector<double>&>(*origProb.inequality_upper_bounds).last->length()),
      local_linking_column_for_row_in_proc(n_linking_rows_eq + n_linking_rows_ineq), fixing_direction(n_linking_rows_eq + n_linking_rows_ineq),
      cols(n_linking_rows_eq + n_linking_rows_ineq), coefs(n_linking_rows_eq + n_linking_rows_ineq) {
}

PresolveStatus StochPresolverSingletonColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   bool unbounded = false;

   resetArrays();

   presolve_data.postsolver->putLinkingVarsSyncEvent();
   presolve_data.postsolver->putLinkingRowIneqSyncEvent();

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
      std::cout << "--- Before singleton columns presolving:\n";
   }
   countRowsCols();
#endif

#ifndef NDEBUG
   if (presolve_data.getSingletonCols().empty()) {
      if (my_rank == 0 && verbosity > 1)
         std::cout << "No more singletons left - exiting\n";
   }
#endif

   int removed_cols_run = 0;

   // main loop:
   while (!presolve_data.getSingletonCols().empty() && !unbounded) {
      const COL_INDEX& col = presolve_data.getSingletonCols().front();
      const bool removed = removeSingletonColumn(col, unbounded);

      if (removed)
         ++removed_cols_run;

      presolve_data.getSingletonCols().pop();
   }

   /* check for local singletons and communicate */
   PIPS_MPIgetLogicOrInPlace(local_singletons);
   if (local_singletons && !unbounded) {
      /* allreduce local singleton columns and coefs */

      // TODO: change this - it should be the process that provides most numerical stability..
      /* allreduce the procs that found a local singleton column in a linking row - the lowest ranking one will get to remove the column */
      PIPS_MPImaxArrayInPlace(local_linking_column_for_row_in_proc);

      /* remove local singleton columns */
      for (unsigned int i = 0; i < local_linking_column_for_row_in_proc.size(); ++i) {
         const int proc_that_removes = local_linking_column_for_row_in_proc[i];

         if (proc_that_removes == -1)
            continue;

         const SystemType system_type = (i < n_linking_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM;
         const int row_index = (i < n_linking_rows_eq) ? i : i - n_linking_rows_eq;
         const ROW_INDEX row(system_type, -1, row_index, true);

         if (my_rank == proc_that_removes) {
            const auto& col = cols[i];

            double coef_obj[2] = {coefs.at(i), presolve_data.get_objective(col)};
            int dir = static_cast<int>(fixing_direction.at(i));

            PIPS_MPIsumArrayInPlace(coef_obj, 2);
            PIPS_MPIgetSumInPlace(dir);

            assert(!col.is_linking_col());
            remove_column_singleton(row, col, static_cast<BoundChangeType>(dir), coef_obj[0], coef_obj[1]);
            ++removed_cols_run;
         }
         else {
            int dir = 0;
            double coef_obj[2] = {0.0, 0.0};
            PIPS_MPIsumArrayInPlace(coef_obj, 2);
            PIPS_MPIgetSumInPlace(dir);

            remove_column_singleton(row, COL_INDEX(), static_cast<BoundChangeType>(dir), coef_obj[0], coef_obj[1]);
         }
      }
   }

   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceLinkingVarBounds();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();

   PIPS_MPIgetSumInPlace(removed_cols_run, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(unbounded, MPI_COMM_WORLD);

   statistics.num_fixed_cols += removed_cols_run;

   if (removed_cols_run != 0)
      status = PresolveStatus::SUCCESS;

   if (unbounded)
      status = PresolveStatus::UNBOUNDED;

   if (my_rank == 0 && verbosity > 1) {
      std::cout << "--- After singleton columns presolving:\n";
      std::cout << "\tRemoved columns during singleton column elimination: " << removed_cols_run << "\n";
   }
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "SinCol:\t removed " << removed_cols_run << " cols\n";

#ifndef NDEBUG
   countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
#endif

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return status;
}

/** Given a singleton column y \in [lb, ub] and its row
 *   lhs <= y + a'x <= rhs
 *
 * If the column is implied free by the row:
 *   lb <= min{rhs - a'x}
 * and
 *   max{lhs - a'x} <= ub
 * depending on cost(y) = c_y we either aggregate y = lhs - a'x for c_y > 0 or y = rhs - a'x for c_y < 0. This includes the case of one bound, lhs, or
 * rhs being infinite. In this case, we might detect unboundedness of the problem.
 */
bool StochPresolverSingletonColumns::removeSingletonColumn(const COL_INDEX& col, bool& unbounded) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(!presolve_data.nodeIsDummy(col.node()));

   if (unbounded)
      return false;

   /* Skip singleton columns that are no longer singleton. They might have been removed by someone else or the aggregation presolver might have used
    * them to aggregate another column. */
   if (presolve_data.was_removed(col) || presolve_data.get_nnz(col) != 1)
      return false;

   PIPSdebugMessage("Checking singleton column %s", to_string(col).c_str());

   bool found = false;
   /* find the associated row via checking transposed matrices */
   ROW_INDEX row = findRowForColumnSingleton(col, found);

#ifdef PIPS_DEBUG
   PIPSdebugMessage("Column appears in %s", to_string(row).c_str());
   if (!row.is_empty())
      presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif

   /* Do not use local rows to remove singleton linking columns. These will be permuted by the column permutation presolver to their respective blocks
    * first, which simplifies removal handling. */
   if (col.is_linking_col() && (row.node() != -1 || row.is_empty())) {
      PIPSdebugMessage("Column is singleton linking column in local row. Skip removal.");
      return false;
   }

   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   /* Check whether col is free/implied free. */
   bool lb_implied_free = false;
   bool ub_implied_free = false;
   auto [lhs, rhs] = presolve_data.get_bounds(row);

   // TODO : we should probably not do anything if the coefficient of the column we are looking at is too small
   check_implied_free(col, row, lb_implied_free, ub_implied_free);
   PIPSdebugMessage("Check column implied free; lb : %s, ub : %s", lb_implied_free ? "true" : "false", ub_implied_free ? "true" : "false");

   if (lb_implied_free && ub_implied_free) {
      const double obj_coef = presolve_data.get_column_objective(col);
      const double singleton_coef = presolve_data.getRowCoeff(row, col);

      BoundChangeType dir;
      if (PIPSisZero(obj_coef))
         dir = (rhs == INF_POS) ? BoundChangeType::LOWER : BoundChangeType::UPPER;
      else
         dir = (obj_coef * singleton_coef > 0.0) ? BoundChangeType::LOWER : BoundChangeType::UPPER;

      const auto [lb, ub] = presolve_data.get_bounds(col);

      /* Check for unboundedness. */
      if (!PIPSisZero(obj_coef) && ((dir == BoundChangeType::LOWER && lhs == INF_NEG && lb == INF_NEG) ||
                                         (dir == BoundChangeType::UPPER && rhs == INF_POS && ub == INF_POS))) {
         infeasible_message("Found unbounded singleton column variable", "StochPresolverSingletonColumns.C", "removeSingletonColumn");
         unbounded = true;
         return false;
      }

      /* Store local singleton columns for later. */
      if (row.is_linking_row() && !col.is_linking_col()) {
         local_singletons = true;

         PIPSdebugMessage("Storing %s, %s for later", to_string(col).c_str(), to_string(row).c_str());

         const int index_row = row.is_equality() ? row.index() : n_linking_rows_eq + row.index();
         local_linking_column_for_row_in_proc.at(index_row) = my_rank;
         fixing_direction.at(index_row) = dir;
         cols.at(index_row) = col;
         coefs.at(index_row) = singleton_coef;

         return false;
      }
      else {
         /* Multi-aggregate the singleton with our row. */
         remove_column_singleton(row, col, dir, singleton_coef, obj_coef);
      }
   }
   else {
      return false;
   }

   const bool at_root = (row.node() == -1 && col.is_linking_col());
   if (!at_root || my_rank == 0)
      return true;
   else
      return false;
}

ROW_INDEX StochPresolverSingletonColumns::findRowForColumnSingleton(const COL_INDEX& col, bool& found) {
   assert(!col.is_empty());
   assert(-1 <= col.node() && col.node() < nChildren);

   if (col.node() == -1)
      return findRowForLinkingSingleton(col.index(), found);
   else
      return findRowForNonlinkingSingelton(col, found);
}

ROW_INDEX StochPresolverSingletonColumns::findRowForLinkingSingleton(int col, bool& found) {
   /* go through all children and check linking variables for the singleton row */

   /* equality part */
   ROW_INDEX row = findRowForLinkingSingletonInSystem(col, SystemType::EQUALITY_SYSTEM, found);
   if (found)
      return row;

   /* inequality part */
   return findRowForLinkingSingletonInSystem(col, SystemType::INEQUALITY_SYSTEM, found);
}

ROW_INDEX StochPresolverSingletonColumns::findRowForNonlinkingSingelton(const COL_INDEX& col, bool& found) {
   assert(!col.is_empty());
   assert(col.node() != -1);

   if (presolve_data.nodeIsDummy(col.node())) {
      found = false;
      return ROW_INDEX();
   }

   /* check Bmat and Blmat for the singleton row */
   SystemType row_system_type = SystemType::EQUALITY_SYSTEM;
   bool row_linking = false;
   const int row_node = col.node();
   int row_index = -1;

   /* equality part */
   updatePointersForCurrentNode(row_node, row_system_type);

   /* Bmat */
   assert(currBmatTrans);

   found = findRowForSingletonColumnInMatrix(*currBmatTrans, row_index, col.index());
   if (found)
      return ROW_INDEX(row_system_type, row_node, row_index, row_linking);

   /* Blmat */
   assert(currBlmatTrans);
   found = findRowForSingletonColumnInMatrix(*currBlmatTrans, row_index, col.index());
   if (found) {
      row_linking = true;
      return ROW_INDEX(row_system_type, -1, row_index, row_linking);
   }

   /* inequality part */
   row_system_type = SystemType::INEQUALITY_SYSTEM;
   updatePointersForCurrentNode(row_node, row_system_type);

   /* Bmat */
   assert(currBmatTrans);
   found = findRowForSingletonColumnInMatrix(*currBmatTrans, row_index, col.index());
   if (found)
      return ROW_INDEX(row_system_type, row_node, row_index, row_linking);

   /* Blmat */
   assert(currBlmatTrans);
   found = findRowForSingletonColumnInMatrix(*currBlmatTrans, row_index, col.index());
   if (found) {
      row_linking = true;
      return ROW_INDEX(row_system_type, -1, row_index, row_linking);
   }

   return ROW_INDEX();
}

ROW_INDEX StochPresolverSingletonColumns::findRowForLinkingSingletonInSystem(int col, SystemType system_type, bool& found) {

   for (int row_node = -1; row_node < nChildren; ++row_node) {
      if (!presolve_data.nodeIsDummy(row_node)) {
         int row_index = -1;
         updatePointersForCurrentNode(row_node, system_type);

         /* check transposed for entry */
         if (row_node == -1) {
            /* Bmat */
            assert(currBmatTrans);
            found = findRowForSingletonColumnInMatrix(*currBmatTrans, row_index, col);
            if (found)
               return ROW_INDEX(system_type, row_node, row_index, false);

            /* Blmat */
            assert(currBlmatTrans);
            found = findRowForSingletonColumnInMatrix(*currBlmatTrans, row_index, col);
            if (found)
               return ROW_INDEX(system_type, row_node, row_index, true);
         }
         else {
            /* Amat */
            assert(currAmatTrans);
            found = findRowForSingletonColumnInMatrix(*currAmatTrans, row_index, col);
            if (found)
               return ROW_INDEX(system_type, row_node, row_index, false);
         }
      }
   }
   assert(found == false);
   return ROW_INDEX();
}

bool StochPresolverSingletonColumns::findRowForSingletonColumnInMatrix(const SparseStorageDynamic& mat, int& row, const int& col) {
   assert(col < mat.n_rows());
   if (mat.getRowPtr(col).start != mat.getRowPtr(col).end) {
      assert((mat.getRowPtr(col).end - mat.getRowPtr(col).start) == 1);
      row = mat.get_idx(mat.getRowPtr(col).start);
      return true;
   }
   return false;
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

void StochPresolverSingletonColumns::resetArrays() {
   std::fill(local_linking_column_for_row_in_proc.begin(), local_linking_column_for_row_in_proc.end(), -1);
   std::fill(cols.begin(), cols.end(), COL_INDEX());
   std::fill(coefs.begin(), coefs.end(), INF_POS);
}

void StochPresolverSingletonColumns::remove_column_singleton(
      const ROW_INDEX& row, const COL_INDEX& col, BoundChangeType dir, double col_coef, double obj_coef) {
   assert_if_then(!row.is_linking_row(), !col.is_empty());
   assert_if_then(col.is_empty(), row.is_linking_row());

   const auto [lhs, rhs] = presolve_data.get_bounds(row);

   double lb = INF_NEG;
   double ub = INF_POS;

   if (!col.is_empty())
      std::tie(lb, ub) = presolve_data.get_bounds(col);

   if (!col.is_empty())
      PIPSdebugMessage("Aggregating implied free %s \\in [%g, %g], cost %g, with %s to %s", to_string(col).c_str(), lb, ub, obj_coef,
            to_string(row).c_str(), dir == BoundChangeType::LOWER ? "lhs" : "rhs");

   presolve_data.postsolver->notify_singleton_column(
         row, col, lhs, rhs, obj_coef, col_coef, lb, ub, presolve_data.getSystemMatrix(row.system_type()), dir == BoundChangeType::UPPER);

   /* Adapt objective from multi-aggregation. */
   presolve_data.multi_aggregate_in_objective(row, col, obj_coef, col_coef, dir);

   /* Remove row and column. */
   presolve_data.remove_row(row);

   if (!col.is_empty()) {
      presolve_data.remove_column(col);
      assert_if_then(col.is_linking_col() && my_rank == 0, PIPSisZero(presolve_data.get_column_objective(col)));
      assert_if_then(!col.is_linking_col(), PIPSisZero(presolve_data.get_column_objective(col)));
   }
}
