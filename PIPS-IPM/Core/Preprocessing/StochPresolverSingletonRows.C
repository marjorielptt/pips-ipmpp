/*
 * StochPresolverSingletonRows.C
 *
 *  Created on: 09.04.2018
 *      Author: bzfuslus
 *
 * Presolver to eliminate singletons rows from the problem.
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
    : StochPresolverBase(presolve_data, origProb) {
}

StochPresolverSingletonRows::~StochPresolverSingletonRows() {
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

   int removed_rows_local = 0;

   resize_buffers();
   resetBuffers();
   // main loop:
   while (!presolve_data.getSingletonRows().empty() && !infeasible) {
      bool removed = false;
      const ROW_INDEX& row = presolve_data.getSingletonRows().front();
      assert(!row.is_empty());

      removed = applySingletonRowPresolve(row, infeasible);

      if (removed && (row.node() > 0 || my_rank == 0))
         ++removed_rows_local;
      presolve_data.getSingletonRows().pop();
   }

   PIPS_MPIgetSumInPlace(removed_rows_local, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);

   statistics.num_rows_removed += removed_rows_local;
   if (removed_rows_local != 0)
      status = PresolveStatus::SUCCESS;

   if (infeasible)
      status = PresolveStatus::INFEASIBLE;

   assert(infeasible || presolve_data.getSingletonRows().empty());

   /* sync the removal of singleton linking rows in the Ai/Ci blocks */
   applySingletonLinkingColsSyncedPresolve(infeasible);

   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);
   if (infeasible)
      status = PresolveStatus::INFEASIBLE;

   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceLinkingVarBounds();

   if (my_rank == 0 && verbosity > 1)
      std::cout << "\tRemoved singleton rows during singleton row elimination: " << removed_rows_local << "\n";
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "SinRow:\t removed " << removed_rows_local << " rows" << "\n";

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

/** Does one round of singleton row presolving for system A or C
 *
 * the blocks B, D, Fi, Gi (the blocks Bmat and Blmat of both A and C), the fixation and updating
 * of the columns is done. The fixed variables in one of the Amat blocks are stored in the
 * member variable colAdaptParent. Updating the blocks A,C,F0,G0 using colAdaptParent happens
 * in updateLinkingVarsBlocks() which should be called after this method.
 * Returns the number of newly found singleton rows (equality/inequality system) during adaption of B,D,Fi,Gi.
 */
bool StochPresolverSingletonRows::applySingletonRowPresolve(const ROW_INDEX& row, bool& infeasible) {
   assert(!presolve_data.nodeIsDummy(row.node()));

   if (infeasible)
      return false;

   if (presolve_data.get_nnz(row) != 1)
      return false;


   PIPSdebugMessage("Removing singleton row %s.", to_string(row).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif

   double xlow_new = INF_NEG;
   double xupp_new = INF_POS;

   double coeff = 0.0;

   int col_idx = -1;
   int node_col = -2;

   getBoundsAndColFromSingletonRow(row, node_col, col_idx, xlow_new, xupp_new, coeff);

   /* if the singleton entry was not found it was probably linking and someone else will remove it */
   if (node_col == -2 || col_idx == -1)
      assert(row.is_linking_row());

   /* assert that singleton linking rows not in Bl0 are processed at the same time by exactly one process */
   if (row.is_linking_row() && node_col != -1) {
      if (node_col == -2 || col_idx == -1)
         assert(PIPS_MPIgetSum(0) == 1);
      else
         assert(PIPS_MPIgetSum(1) == 1);
   }
   else if (row.is_linking_row())
      assert(PIPS_MPIisValueEqual(row.index()));

   if (row.node() != -1 && node_col == -1) {
      assert(!row.is_linking_row());

      if (PIPSisLT(xupp_new, buffer_xlows[col_idx]) || PIPSisLT(buffer_xupps[col_idx], xlow_new)) {
#ifdef SS_DEBUG
         presolve_data.writeRowLocalToStreamDense(std::cout, row);
         std::cout << "[" << xlow_new << ", " << xupp_new << "] !C [" << buffer_xlows[col_idx] << ", " << buffer_xupps[col_idx] << "]" << "\n";
#endif
         infeasible_message("Found non-matching bounds on linking variables", "StochPresolverSingletonRows.C", "applySingletonRowPresolve");
         infeasible = true;
         return false;
      }

      /* if we already found a row - keep the better one */
      if (row.is_equality()) {
         /* equality rows must be better or we are infeasible */
         if (!buffer_rows_lower[col_idx].is_empty())
            presolve_data.removeRedundantRow(buffer_rows_lower[col_idx]);
         if (!buffer_rows_upper[col_idx].is_empty() && buffer_rows_upper[col_idx].is_inequality())
            presolve_data.removeRedundantRow(buffer_rows_upper[col_idx]);

         buffer_found_singleton_equality[col_idx] = 1;
         buffer_rows_lower[col_idx] = row;
         buffer_rows_upper[col_idx] = row;

         buffer_coeffs_lower[col_idx] = coeff;
         buffer_coeffs_upper[col_idx] = coeff;

         buffer_xlows[col_idx] = xlow_new;
         buffer_xupps[col_idx] = xupp_new;
      }
      else {
         if (buffer_found_singleton_equality[col_idx])
            presolve_data.removeRedundantRow(row);
         else {
            if (xlow_new != INF_NEG) {
               if (PIPSisLT(buffer_xlows[col_idx], xlow_new)) {
                  if (!buffer_rows_lower[col_idx].is_empty())
                     presolve_data.removeRedundantRow(buffer_rows_lower[col_idx]);

                  buffer_rows_lower[col_idx] = row;
                  buffer_coeffs_lower[col_idx] = coeff;
                  buffer_xlows[col_idx] = xlow_new;
               }
               else
                  presolve_data.removeRedundantRow(row);
            }

            if (xupp_new != INF_POS) {
               if (PIPSisLT(xupp_new, buffer_xupps[col_idx])) {
                  if (!buffer_rows_upper[col_idx].is_empty())
                     presolve_data.removeRedundantRow(buffer_rows_upper[col_idx]);

                  buffer_rows_upper[col_idx] = row;
                  buffer_coeffs_upper[col_idx] = coeff;
                  buffer_xupps[col_idx] = xupp_new;
               }
               else
                  presolve_data.removeRedundantRow(row);
            }
         }
      }
      return true;
   }

   const COL_INDEX col (node_col, col_idx);
   PIPSdebugMessage("Removed singleton row and updated %s bounds to [%g, %g]", to_string(col).c_str(), xlow_new, xupp_new);

   assert(!PIPSisZero(coeff));
   removeSingletonRow(row, col, xlow_new, xupp_new, coeff, infeasible);

   if (my_rank == 0 || row.node() != -1)
      return true;
   else
      return false;
}

void StochPresolverSingletonRows::getBoundsAndColFromSingletonRow(const ROW_INDEX& row, int& node_col, int& col_idx, double& xlow_new, double& xupp_new,
      double& coeff) {
   double coeff_singleton = 0.0;

   const int node_row = row.node();
   const int row_index = row.index();
   const SystemType system_type = row.system_type();
   const bool linking = row.is_linking_row();

   node_col = -2;
   col_idx = -1;

   if (!linking) {
      updatePointersForCurrentNode(node_row, system_type);

      if (node_row == -1) {
         assert(currBmat);
         assert(currBmat->getRowPtr(row_index).end - currBmat->getRowPtr(row_index).start == 1);
         coeff_singleton = currBmat->get_coef(currBmat->getRowPtr(row_index).start);
         col_idx = currBmat->get_idx(currBmat->getRowPtr(row_index).start);
         node_col = -1;
      }
      else {
         assert(currAmat);
         assert(currBmat);
         assert(row_index < currAmat->n_rows());
         assert(row_index < currBmat->n_rows());
         assert((currAmat->getRowPtr(row_index).end - currAmat->getRowPtr(row_index).start == 1) ||
                (currBmat->getRowPtr(row_index).end - currBmat->getRowPtr(row_index).start == 1));

         if (currAmat->getRowPtr(row_index).end - currAmat->getRowPtr(row_index).start == 1) {
            coeff_singleton = currAmat->get_coef(currAmat->getRowPtr(row_index).start);
            col_idx = currAmat->get_idx(currAmat->getRowPtr(row_index).start);
            node_col = -1;
         }
         else {
            coeff_singleton = currBmat->get_coef(currBmat->getRowPtr(row_index).start);
            col_idx = currBmat->get_idx(currBmat->getRowPtr(row_index).start);
            node_col = node_row;
         }
      }
   }
   else {
      // todo : implement this more efficiently - we don't want to go through all our children to check whether a singleton entry is on our process or not
      // ideally we already know and also know the child
      // same should hold for singelton columns..

      for (int i = -1; i < presolve_data.getNChildren(); ++i) {
         updatePointersForCurrentNode(i, system_type);

         assert(currBlmat->getRowPtr(row_index).end - currBlmat->getRowPtr(row_index).start == 1 ||
                currBlmat->getRowPtr(row_index).end - currBlmat->getRowPtr(row_index).start == 0);

         if (currBlmat->getRowPtr(row_index).end - currBlmat->getRowPtr(row_index).start == 1) {
            coeff_singleton = currBlmat->get_coef(currBlmat->getRowPtr(row_index).start);
            col_idx = currBlmat->get_idx(currBlmat->getRowPtr(row_index).start);
            node_col = i;
            break;
         }
      }

      /* singleton is not stored on our process */
      if (node_col == -2)
         return;
   }

   assert(!PIPSisEQ(coeff_singleton, 0));

   if (system_type == SystemType::EQUALITY_SYSTEM) {
      const double& rhs = (linking) ? (*currEqRhsLink)[row_index] : (*currEqRhs)[row_index];

      xlow_new = rhs / coeff_singleton;
      xupp_new = rhs / coeff_singleton;
   }
   else {
      const double& iclow = (linking) ? (*currIclowLink)[row_index] : (*currIclow)[row_index];
      const double& icupp = (linking) ? (*currIcuppLink)[row_index] : (*currIcupp)[row_index];
      const double& clow = (linking) ? (*currIneqLhsLink)[row_index] : (*currIneqLhs)[row_index];
      const double& cupp = (linking) ? (*currIneqRhsLink)[row_index] : (*currIneqRhs)[row_index];


      assert(PIPSisEQ(iclow, 1.0) || PIPSisEQ(icupp, 1.0));

      if (PIPSisLT(coeff_singleton, 0.0)) {
         if (PIPSisEQ(icupp, 1.0))
            xlow_new = cupp / coeff_singleton;
         if (PIPSisEQ(iclow, 1.0))
            xupp_new = clow / coeff_singleton;
      }
      else {
         if (PIPSisEQ(iclow, 1.0))
            xlow_new = clow / coeff_singleton;
         if (PIPSisEQ(icupp, 1.0))
            xupp_new = cupp / coeff_singleton;
      }
   }
   coeff = coeff_singleton;
   assert(PIPSisLE(xlow_new, xupp_new));
}

void StochPresolverSingletonRows::applySingletonLinkingColsSyncedPresolve(bool& infeasible) {
   if (infeasible)
      return;

   const auto n_linking_vars = presolve_data.n_linking_vars();

   /* if two procs found bounds on a variable then the better bound and after that the lower process index gets to tighten the variable */

   /* sync procs that found the best equality singleton rows */
   std::vector<int> was_singleton_equality_found(n_linking_vars, 0);
   std::vector<std::pair<int, int> > maxloc_singleton_eqrows = PIPS_MPImaxlocArray(buffer_found_singleton_equality);

   std::vector<std::pair<double, int> > minloc_xlows = PIPS_MPIminlocArray(buffer_xlows);
   std::vector<std::pair<double, int> > maxloc_xupps = PIPS_MPImaxlocArray(buffer_xupps);

   /* check for infeasibility and remove the corresponding rows synced */
   for (int i = 0; i < n_linking_vars; ++i) {
      const double best_xlow = minloc_xlows[i].first;
      const double best_xupp = maxloc_xupps[i].first;

      if (best_xlow == INF_NEG && best_xupp == INF_POS)
         continue;

      const COL_INDEX col(-1, i);
      /* check for feasibility */
      if (PIPSisLT(best_xupp, best_xlow)) {
         infeasible_message("Found non-matching bounds on linking variables", "StochPresolverSingletonRows.C", "removeSingletonLinkingColssSynced");
         infeasible = true;
         return;
      }

      assert(maxloc_singleton_eqrows[i].first == 1 || maxloc_singleton_eqrows[i].first == 0);
      const bool eq_row_found = (maxloc_singleton_eqrows[i].first == 1);

      if (eq_row_found)
         assert(PIPSisEQ(best_xlow, best_xupp));

      if (eq_row_found) {
         const bool i_tighten_bound = maxloc_singleton_eqrows[i].second == my_rank;
         assert(PIPS_MPIgetSum(i_tighten_bound ? 1 : 0) == 1);

         if (i_tighten_bound) {
            assert(buffer_coeffs_lower[i] == buffer_coeffs_upper[i]);

            const ROW_INDEX& row = buffer_rows_lower[i];
            if (row.is_equality())
               assert(best_xlow == best_xupp);
            removeSingletonRowSynced(row, col, best_xlow, best_xupp, buffer_coeffs_upper[i], infeasible);
         }
         else {
            removeSingletonRowSynced(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, -1, false), col, best_xlow, best_xupp, NAN, infeasible);

            // if i found a row that is now redundant - remove it as redundant
            if (!buffer_rows_lower[i].is_empty())
               presolve_data.removeRedundantRow(buffer_rows_lower[i]);
            if (!buffer_rows_upper[i].is_empty() && buffer_rows_upper[i].is_inequality())
               presolve_data.removeRedundantRow(buffer_rows_upper[i]);
         }
      }
      else {
         const bool i_tighten_lower = minloc_xlows[i].second == my_rank;
         const bool i_tighten_upper = maxloc_xupps[i].second == my_rank;
         assert(PIPS_MPIgetSum(i_tighten_lower ? 1 : 0) <= 1);
         assert(PIPS_MPIgetSum(i_tighten_upper ? 1 : 0) <= 1);

         if (best_xlow != INF_NEG) {
            if (i_tighten_lower) {
               assert(buffer_xlows[i] == best_xlow);

               const ROW_INDEX& row = buffer_rows_lower[i];
               removeSingletonRowSynced(row, col, best_xlow, INF_POS, buffer_coeffs_lower[i], infeasible);
            }
            else {
               removeSingletonRowSynced(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, -1, false), col, best_xlow, INF_POS, NAN, infeasible);

               // if i found a row that is now redundant - remove it as redundant
               if (!buffer_rows_lower[i].is_empty())
                  presolve_data.removeRedundantRow(buffer_rows_lower[i]);
            }
         }

         if (best_xupp != INF_POS) {
            if (i_tighten_upper) {
               assert(buffer_xupps[i] == best_xupp);

               const ROW_INDEX& row = buffer_rows_upper[i];
               removeSingletonRowSynced(row, col, INF_NEG, best_xupp, buffer_coeffs_upper[i], infeasible);
            }
            else {
               removeSingletonRowSynced(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, -1, false), col, INF_NEG, best_xupp, NAN, infeasible);

               // if i found a row that is now redundant - remove it as redundant
               if (!buffer_rows_upper[i].is_empty())
                  presolve_data.removeRedundantRow(buffer_rows_upper[i]);
            }
         }

      }
   }
}

/** Adjust linking variable and linking constraint arrays after the amount of linking variables/constraints changed. */
void StochPresolverSingletonRows::resize_buffers() {
   const auto n_linking_vars = presolve_data.n_linking_vars();

   buffer_found_singleton_equality.resize(n_linking_vars);

   buffer_rows_lower.resize(n_linking_vars);
   buffer_rows_upper.resize(n_linking_vars);

   buffer_xlows.resize(n_linking_vars);
   buffer_xupps.resize(n_linking_vars);

   buffer_coeffs_lower.resize(n_linking_vars);
   buffer_coeffs_upper.resize(n_linking_vars);
}

void StochPresolverSingletonRows::resetBuffers() {
   std::fill(buffer_found_singleton_equality.begin(), buffer_found_singleton_equality.end(), 0);

   std::fill(buffer_rows_lower.begin(), buffer_rows_lower.end(), ROW_INDEX());
   std::fill(buffer_rows_upper.begin(), buffer_rows_upper.end(), ROW_INDEX());

   std::fill(buffer_xlows.begin(), buffer_xlows.end(), INF_NEG);
   std::fill(buffer_xupps.begin(), buffer_xupps.end(), INF_POS);

   std::fill(buffer_coeffs_lower.begin(), buffer_coeffs_lower.end(), NAN);
   std::fill(buffer_coeffs_upper.begin(), buffer_coeffs_upper.end(), NAN);
}

/* an empty col indicates that a singleton row is being removed that is not on this process for Ai and Ci call the synced method */
void StochPresolverSingletonRows::removeSingletonRow(
      const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff, bool& infeasible) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert_if_then(col.is_linking_col(), row.node() == -1);
   assert(presolve_data.get_nnz(row) == 1);

   if (!col.is_empty()) {
      assert(xlow_new != INF_NEG || xupp_new != INF_POS);
      tightenColumnBounds(row, col, xlow_new, xupp_new, coeff, infeasible);
   }

   /* remove redundant row */
   presolve_data.removeRedundantRow(row);
}

void StochPresolverSingletonRows::removeSingletonRowSynced(
      const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff, bool& infeasible) {
   assert(col.is_node_valid(nChildren));
   assert(col.is_linking_col());

   assert(PIPS_MPIisValueEqual(col.index()));
   assert(PIPS_MPIisValueEqual(xlow_new));
   assert(PIPS_MPIisValueEqual(xupp_new));
   /* exactly one process should have a non-empty row */
   assert(PIPS_MPIgetSum(row.is_empty() ? 0 : 1) == 1);
   assert_if_then(!row.is_empty(), presolve_data.get_nnz(row) == 1);

   tightenColumnBounds(row, col, xlow_new, xupp_new, coeff, infeasible);

   if (!row.is_empty())
      presolve_data.removeRedundantRow(row);
}

void StochPresolverSingletonRows::tightenColumnBounds(
      const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff, bool& infeasible) {
   assert_if_then_else(row.is_equality(), xlow_new == xupp_new, xlow_new <= xupp_new);
   const auto [xlow_old, xupp_old] = presolve_data.get_bounds(col);

   if (infeasible)
      return;

   /* adjust bounds of column - singletons columns will always be used here since we want to remove the corresponding row */
   bool updated = false;
   bool is_infeasible = false;

   if (xlow_new > xlow_old) {
      bool updated_lb, is_infeasible_lb;
      presolve_data.update_bound(col, xlow_new, BoundChangeType::LOWER, false, updated_lb, is_infeasible_lb);

      updated = updated || updated_lb;
      is_infeasible = is_infeasible || is_infeasible_lb;
   }

   if (xupp_new < xupp_old) {
      bool updated_ub, is_infeasible_ub;
      presolve_data.update_bound(col, xupp_new, BoundChangeType::UPPER, false, updated_ub, is_infeasible_ub);

      updated = updated || updated_ub;
      is_infeasible = is_infeasible || is_infeasible_ub;
   }

   if (is_infeasible) {
      infeasible_message("Detected infeasible bound!", "StochPresolverSingletonRows.C", "tightenColumnBounds");
      infeasible = true;
   }

   /* notify postsolver */
   if (updated) {
      presolve_data.getPostsolver().notifySingletonRowBoundsTightened(row, col, xlow_old, xupp_old, xlow_new, xupp_new, coeff);
   }
}
