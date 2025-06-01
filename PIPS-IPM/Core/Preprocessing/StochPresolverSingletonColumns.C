/*
 * StochPresolverSingletonColumns.C
 *
 *  Created on: 08.05.2018
 *    Author: bzfuslus
 */

// TODO : distinguish between fixing and removals when printing the stats

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "StochPresolverSingletonColumns.h"
#include "DistributedVectorUtilities.h"

StochPresolverSingletonColumns::StochPresolverSingletonColumns(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb), local_singletons(false),
      n_linking_rows_eq(dynamic_cast<const DistributedVector<double>&>(*origProb.equality_rhs).last->length()),
      n_linking_rows_ineq(dynamic_cast<const DistributedVector<double>&>(*origProb.inequality_upper_bounds).last->length()),
      local_linking_column_for_row_in_proc(n_linking_rows_eq + n_linking_rows_ineq), cols(n_linking_rows_eq + n_linking_rows_ineq),
      coeffs(n_linking_rows_ineq) {
}

PresolveStatus StochPresolverSingletonColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   bool infeasible = false;

   resetArrays();
   presolve_data.startSingletonColumnPresolve();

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
   while (!presolve_data.getSingletonCols().empty() && !infeasible) {
      const COL_INDEX& col = presolve_data.getSingletonCols().front();
      const bool removed = removeSingletonColumn(col, infeasible);

      if (removed)
         ++removed_cols_run;

      presolve_data.getSingletonCols().pop();
   }

   /* check for local singletons and communicate */
   PIPS_MPIgetLogicOrInPlace(local_singletons);
   if (local_singletons && !infeasible) {
      /* allreduce local singleton columns and coeffs */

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
            assert(!cols[i].is_linking_col());
            if (row.is_equality())
               presolve_data.removeImpliedFreeColumnSingletonEqualityRowSynced(row, cols[i]);
            else {
               const double iclow = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_lower_bound_indicators, row);
               const double icupp = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_upper_bound_indicators, row);
               const double clow = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_lower_bounds, row);
               const double cupp = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_upper_bounds, row);

               if (!PIPSisZero(iclow) && !PIPSisZero(icupp) && PIPSisEQ(clow, cupp))
                  presolve_data.removeImpliedFreeColumnSingletonEqualityRowSynced(row, cols[i]);
               else
                  presolve_data.removeFreeColumnSingletonInequalityRowSynced(row, cols[i], coeffs.at(row_index));
            }
            ++removed_cols_run;
         }
         else {
            if (row.is_equality())
               presolve_data.removeImpliedFreeColumnSingletonEqualityRowSynced(row, COL_INDEX());
            else {
               const double iclow = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_lower_bound_indicators, row);
               const double icupp = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_upper_bound_indicators, row);
               const double clow = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_lower_bounds, row);
               const double cupp = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_upper_bounds, row);

               if (!PIPSisZero(iclow) && !PIPSisZero(icupp) && PIPSisEQ(clow, cupp))
                  presolve_data.removeImpliedFreeColumnSingletonEqualityRowSynced(row, COL_INDEX());
               else
                  presolve_data.removeFreeColumnSingletonInequalityRowSynced(row, COL_INDEX(), 0.0);
            }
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
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);

   statistics.num_fixed_cols += removed_cols_run;

   if (removed_cols_run != 0)
      status = PresolveStatus::SUCCESS;

   if (infeasible)
      status = PresolveStatus::INFEASIBLE;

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

bool StochPresolverSingletonColumns::removeSingletonColumn(const COL_INDEX& col, bool& infeasible) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(!presolve_data.nodeIsDummy(col.node()));

   if (infeasible)
      return false;

   updatePointersForCurrentNode(col.node(), SystemType::EQUALITY_SYSTEM);
   const DenseVector<int>& nnzs_col = col.is_linking_col() ? *currNnzColParent : *currNnzColChild;

   /* Skip singleton columns that are no longer singleton. They might have been removed by someone else or the aggregation presolver might have used
    * them to aggregate another column. */
   if (presolve_data.was_removed(col) || nnzs_col[col.index()] != 1)
      return false;
   PIPSdebugMessage("Removing singleton column %s", to_string(col).c_str());

   bool found = false;
   /* find the associated row via checking transposed matrices */
   ROW_INDEX row = findRowForColumnSingleton(col, found);

   PIPSdebugMessage("Column appears in %s", to_string(row).c_str());
#ifdef PIPS_DEBUG
   if (!row.is_empty())
      presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif

   /* the singleton is a linking variable located on another process */
   if (!found) {
      assert(row.is_empty());
      assert(col.is_linking_col());
      return false;
   }

   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   if (row.is_linking_row())
      updatePointersForCurrentNode(col.node(), row.system_type());
   else
      updatePointersForCurrentNode(row.node(), row.system_type());

   /* check whether col is free/implied free */
   bool lb_implied_free = false;
   bool ub_implied_free = false;

   // TODO : we should probably not do anything if the coefficient of the column we are looking at is too small
   checkColImpliedFree(col, row, lb_implied_free, ub_implied_free);
   bool implied_free = lb_implied_free && ub_implied_free;

   PIPSdebugMessage("Check column implied free: %s", implied_free ? "true" : "false");
   /* equality singleton variables */
   if (row.is_equality() && implied_free) {
      /* store local singleton cols for later */
      if (row.is_linking_row() && !col.is_linking_col()) {
         local_singletons = true;

         const int index_row = row.index();
         local_linking_column_for_row_in_proc.at(index_row) = my_rank;
         cols.at(index_row) = col;

         return false;
      }
      else
         presolve_data.removeImpliedFreeColumnSingletonEqualityRow(row, col);
   }
   else if (row.is_inequality()) {
      /* inequality singleton variables */
      const double iclow = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_lower_bound_indicators, row);
      const double icupp = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_upper_bound_indicators, row);
      const double clow = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_lower_bounds, row);
      const double cupp = getSimpleVecFromRowStochVec(*presolve_data.getPresProb().inequality_upper_bounds, row);

      if (!PIPSisZero(iclow) && !PIPSisZero(icupp) && PIPSisEQ(clow, cupp)) {
         if (row.is_linking_row() && !col.is_linking_col()) {
            local_singletons = true;

            const int index_row = n_linking_rows_eq + row.index();
            local_linking_column_for_row_in_proc.at(index_row) = my_rank;
            cols.at(index_row) = col;
            return false;
         }
         else
            presolve_data.removeImpliedFreeColumnSingletonEqualityRow(row, col);
      }
      else if (!PIPSisZero(iclow) && !PIPSisZero(icupp)) {
         assert(!PIPSisEQ(clow, cupp));
         return false;
      }
      else {
         assert(!PIPSisEQ(iclow, icupp));

         const double obj_coeff = getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, col);
         const double coeff = presolve_data.getRowCoeff(row, col);

         assert(!PIPSisZero(coeff));

         /* convert row to less equal row */
         const double coeff_le_row = PIPSisZero(iclow) ? coeff : -coeff;
         const double rhs = PIPSisZero(iclow) ? cupp : clow;

         /* coeff_le_row y + a'x <= rhs */

         /* both positive */
         if (PIPSisLE(0.0, coeff_le_row) && PIPSisLE(0.0, obj_coeff)) {
            const double ixlow = getSimpleVecFromColStochVec(*presolve_data.getPresProb().primal_lower_bound_indicators, col);
            const double xlow = getSimpleVecFromColStochVec(*presolve_data.getPresProb().primal_lower_bounds, col);
            if (PIPSisZero(ixlow) && PIPSisLT(0.0, obj_coeff)) {
               infeasible_message("Found unbounded singleton column variable", "StochPresolverSingletonColumns.C", "removeSingletonColumn");
               infeasible = true;
               return false;
            }

            if (PIPSisZero(ixlow) && PIPSisZero(obj_coeff)) {
               /* If the objective of y is zero, we can try aggregating y = (rhs - a'x) / coeff_le_row if the upper bound of y, ub, is implied by
                * the aggregation: ub >= max(rhs - a'x) / coeff_le_row. */

               const auto [lb, ub] = presolve_data.get_bounds(col);
               if (ub != INF_POS) {
                  auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row);

                  /* ixlow is zero and the coefficient is positive, so the one unbounded variable must be the current one. */
                  if (min_unbounded > 1)
                     return false;

                  if (ub < (rhs - min_act) / coeff_le_row)
                     return false;
               }

               if (row.is_linking_row() && !col.is_linking_col()) {
                  local_singletons = true;

                  const int index_row = n_linking_rows_eq + row.index();
                  local_linking_column_for_row_in_proc.at(index_row) = my_rank;
                  cols.at(index_row) = col;
                  coeffs.at(row.index()) = coeff;
                  return false;
               }
               else
                  /* remove variable and associated row from whole system */
                  presolve_data.removeFreeColumnSingletonInequalityRow(row, col, coeff);
            }
            else {
               bool is_infeasible = false;
               /* fix variable to lower bound */
               assert(xlow != INF_NEG);
               presolve_data.fixColumnInequalitySingleton(col, row, xlow, coeff, is_infeasible);
               assert(!is_infeasible);
            }
         }
         /* both negative */
         else if (PIPSisLE(coeff_le_row, 0.0) && PIPSisLE(obj_coeff, 0.0)) {
            const double ixupp = getSimpleVecFromColStochVec(*presolve_data.getPresProb().primal_upper_bound_indicators, col);
            const double xupp = getSimpleVecFromColStochVec(*presolve_data.getPresProb().primal_upper_bounds, col);
            if (PIPSisZero(ixupp) && PIPSisLT(obj_coeff, 0.0)) {
               infeasible_message("Found unbounded singleton column variable", "StochPresolverSingletonColumns.C", "removeSingletonColumn");
               infeasible = true;
               return false;
            }

            if (PIPSisZero(ixupp) && PIPSisZero(obj_coeff)) {
               /* If the objective of y is zero, we can try aggregating y = (rhs - a'x) / coeff_le_row if the lower bound of y, lb, is implied by
                * the aggregation: lb <= min(rhs - a'x) / coeff_le_row. */

               const auto [lb, ub] = presolve_data.get_bounds(col);
               if (lb != INF_NEG) {
                  auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row);

                  /* ixlow is zero and the coefficient is positive, so the one unbounded variable must be the current one. */
                  if (max_unbounded > 1)
                     return false;

                  if (lb > (rhs - max_act) / coeff_le_row)
                     return false;
               }

               if (row.is_linking_row() && !col.is_linking_col()) {
                  local_singletons = true;

                  const int index_row = n_linking_rows_eq + row.index();
                  local_linking_column_for_row_in_proc.at(index_row) = my_rank;
                  cols.at(index_row) = col;
                  coeffs.at(row.index()) = coeff;
                  return false;
               }
               else
                  /* remove variable and associated row from whole system */
                  presolve_data.removeFreeColumnSingletonInequalityRow(row, col, coeff);
            }
            else {
               bool is_infeasible = false;

               /* fix variable to upper bound */
               assert(xupp != INF_POS);
               presolve_data.fixColumnInequalitySingleton(col, row, xupp, coeff, is_infeasible);
               assert(!is_infeasible);
            }
         }
      }
   }
   else
      return false;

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

void StochPresolverSingletonColumns::checkColImpliedFree(const COL_INDEX& col, const ROW_INDEX& row, bool& lb_implied_free, bool& ub_implied_free) {
   assert(!col.is_empty());
   assert(!row.is_empty());

   ub_implied_free = lb_implied_free = false;

   if (row.is_linking_row())
      updatePointersForCurrentNode(col.node(), row.system_type());
   else
      updatePointersForCurrentNode(row.node(), row.system_type());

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
   std::fill(coeffs.begin(), coeffs.end(), INF_POS);
}
