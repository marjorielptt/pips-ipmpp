/*
 * StochPresolverBoundStrengthening.C
 *
 *  Created on: 28.05.2018
 *      Author: Svenja Uslu
 */

#include "StochPresolver.h"
#include "StochPresolverBase.h"
#include "StochPresolverBoundStrengthening.h"
#include <limits>
#include <cmath>
#include "StochPresolverDef.h"
#include "pipsdef.h"
#include "PIPSIPMppOptions.h"

StochPresolverBoundStrengthening::StochPresolverBoundStrengthening(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb), limit_iter(pipsipmpp_options::get_int_parameter("PRESOLVE_BOUND_STR_MAX_ITER")),
      limit_entry(pipsipmpp_options::get_double_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_ENTRY")),
      limit_partial_activity(pipsipmpp_options::get_double_parameter("PRESOLVE_BOUND_STR_MAX_PARTIAL_ACTIVITY")),
      limit_bounds(pipsipmpp_options::get_double_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_BOUNDS")),
      limit_max_bound_accepted(pipsipmpp_options::get_double_parameter("PRESOLVE_MAX_BOUND_ACCEPTED")), tightenings(0),
      local_bound_tightenings(false), linking_row_propagation_needed(false) {
}

/** Adjust linking variable arrays after the amount of linking variables increased. */
void StochPresolverBoundStrengthening::resize_arrays() {
   const int n_linking_vars = presolve_data.n_linking_vars();

   ub_linking_var.resize(n_linking_vars);
   lb_linking_var.resize(n_linking_vars);

   rows_ub.resize(n_linking_vars);
   rows_lb.resize(n_linking_vars);

   const int n_linking_eq = presolve_data.n_linking_rows(SystemType::EQUALITY_SYSTEM);
   const int n_linking_ineq = presolve_data.n_linking_rows(SystemType::INEQUALITY_SYSTEM);

   store_linking_row_A.resize(n_linking_eq, 0);
   used_linking_eq_row.resize(n_linking_eq);

   store_linking_row_C.resize(n_linking_ineq, 0);
   used_linking_ineq_row.resize(n_linking_ineq);
}

void StochPresolverBoundStrengthening::resetArrays() {
   /* upper bounds are stored inverted */
   std::fill(ub_linking_var.begin(), ub_linking_var.end(), INF_NEG);
   std::fill(lb_linking_var.begin(), lb_linking_var.end(), INF_NEG);
   std::fill(rows_ub.begin(), rows_ub.end(), ROW_INDEX::EMPTY_ROW());
   std::fill(rows_lb.begin(), rows_lb.end(), ROW_INDEX::EMPTY_ROW());
   std::fill(used_linking_eq_row.begin(), used_linking_eq_row.end(), false);
   std::fill(used_linking_ineq_row.begin(), used_linking_ineq_row.end(), false);
}

PresolveStatus StochPresolverBoundStrengthening::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   bool infeasible = false;

   tightenings = 0;
   local_bound_tightenings = false;

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
      std::cout << "--- Before Bound Strengthening Presolving:\n";
   }
   countRowsCols();
#endif

   if (my_rank == 0 && verbosity > 1)
      std::cout << "Start Bound Strengthening Presolving...\n";


   int iter = 0;
   bool tightened = false;

   resize_arrays();

   do {
      resetArrays();

      /* informing the postsolve that the bound tightening presolve is starting. */
      presolve_data.getPostsolver().beginBoundTightening();

      ++iter;
      tightened = false;
      /* root nodes */
      /* it is important to do the root nodes first - we later communicate around bounds we found in BlockType::A_MAT and want to get all the
       * tightenings we can get from the root node before */
      if (strengthenBoundsInNode(SystemType::EQUALITY_SYSTEM, -1, infeasible))
         tightened = true;
      if (strengthenBoundsInNode(SystemType::INEQUALITY_SYSTEM, -1, infeasible))
         tightened = true;

      // children:
      for (int node = 0; node < nChildren && !infeasible; node++) {
         // dummy child?
         if (!presolve_data.nodeIsDummy(node)) {
            if (strengthenBoundsInNode(SystemType::EQUALITY_SYSTEM, node, infeasible))
               tightened = true;

            if (strengthenBoundsInNode(SystemType::INEQUALITY_SYSTEM, node, infeasible))
               tightened = true;
         }
      }

      /* update bounds on all processors */
      communicateLinkingVarBounds(infeasible);
      resetArrays();

      /* storing the linking rows in A and C that have been modified during the presolve. This is required in the
       * postsolve procedure
       */
      syncLinkingRowsStore();
      presolve_data.getPostsolver().endBoundTightening(store_linking_row_A, store_linking_row_C,
            presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM), presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

      /* clearing the storage */
      std::fill(store_linking_row_A.begin(), store_linking_row_A.end(), 0);
      std::fill(store_linking_row_C.begin(), store_linking_row_C.end(), 0);

      presolve_data.allreduceAndApplyLinkingRowActivities();
      PIPS_MPIgetLogicAndInPlace(tightened);

      assert(!linking_row_propagation_needed);
      assert(presolve_data.reductionsEmpty());
      assert(presolve_data.presolve_dataInSync());
   } while (tightened && iter < limit_iter && !infeasible);

   // TODO : bounds found with linking_rows: mark all rows that need to be stored by all procs and store them after tightening in the postsolver
   // later when postsolving and syncing the linking row multipliers use these rows to adjust all var bounds duals

   tightenings = PIPS_MPIgetSum(tightenings, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);

   statistics.num_chg_bounds += tightenings;
   if (tightened)
      status = PresolveStatus::SUCCESS;

   if (infeasible)
      status = PresolveStatus::INFEASIBLE;

   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After " << iter << " rounds of bound strengthening and " << tightenings << " times of tightening bounds:" << "\n";
   if (my_rank == 0 && verbosity == 1)
      std::cout << "Tight:\t tightened " << tightenings << "\n";
#ifndef NDEBUG
   countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << "\n";
#endif

   return status;
}

void StochPresolverBoundStrengthening::communicateLinkingVarBounds(bool& infeasible) {
   if (infeasible)
      return;

   PIPS_MPIgetLogicOrInPlace(local_bound_tightenings, MPI_COMM_WORLD);

   if (!local_bound_tightenings)
      return;

   const int n_linking_vars = presolve_data.n_linking_vars();

   // TODO : make vector bool
   std::vector<double> lbx_ubx(2 * n_linking_vars);
   std::copy(lb_linking_var.begin(), lb_linking_var.end(), lbx_ubx.begin());
   std::copy(ub_linking_var.begin(), ub_linking_var.end(), lbx_ubx.begin() + n_linking_vars);

   std::vector<std::pair<double, int> > maxloc_bounds = PIPS_MPImaxlocArray(lbx_ubx);

   /* now that the best bounds and the respective processes are determined actually tighten the bounds */
   for (int i = 0; i < 2 * n_linking_vars; ++i) {
      const bool is_lower_bound = (i < n_linking_vars);
      const int best_rank = maxloc_bounds[i].second;
      const double best_bound = maxloc_bounds[i].first;
      const COL_INDEX col = is_lower_bound ? COL_INDEX(-1, i) : COL_INDEX(-1, i - n_linking_vars);

      /* do nothing if not bound was found */
      if (best_bound == INF_NEG) {
         assert(PIPS_MPIisValueEqual(maxloc_bounds[i].second));
      }
      else if (best_rank == my_rank) {
         is_lower_bound ? assert(lb_linking_var[i] == best_bound) : assert(ub_linking_var[i - n_linking_vars] == best_bound);
         const ROW_INDEX& row = is_lower_bound ? rows_lb[i] : rows_ub[i - n_linking_vars];
         const bool propagated =
               rowPropagatedBounds(row, col, is_lower_bound ? best_bound : INF_NEG, is_lower_bound ? INF_POS : -best_bound, infeasible);
         if (propagated)
            ++tightenings;
      }
      else if (best_rank != -1) {
         const bool propagated = rowPropagatedBounds(
               ROW_INDEX::EMPTY_ROW(), col, is_lower_bound ? best_bound : INF_NEG, is_lower_bound ? INF_POS : -best_bound, infeasible);
         if (propagated)
            ++tightenings;
      }
      else
         assert(false && "This cannot happen!");
   }
   local_bound_tightenings = false;
}

bool StochPresolverBoundStrengthening::strengthenBoundsInNode(SystemType system_type, int node, bool& infeasible) {
   assert(-1 <= node && node < nChildren);

   if (infeasible)
      return false;

   bool tightened = false;

   if (strengthenBoundsInBlock(system_type, BlockType::B_MAT, node, infeasible))
      tightened = true;

   if (presolve_data.hasLinking(system_type)) {
      if (strengthenBoundsInBlock(system_type, BlockType::BL_MAT, node, infeasible))
         tightened = true;
   }

   if (node != -1) {
      if (strengthenBoundsInBlock(system_type, BlockType::A_MAT, node, infeasible))
         tightened = true;
   }

   return tightened;
}

bool StochPresolverBoundStrengthening::strengthenBoundsInBlock(SystemType system_type, BlockType block_type, int node, bool& infeasible) {
   if (infeasible)
      return false;

   BLOCK_INDEX block(system_type, block_type, node);

   return strengthenBoundsInBlock(block, infeasible);
}

/**
 * Strengthen the variable bounds in the block matrix. If childBlock==true, then a block B_i or D_i is considered.
 * partMinActivity and partMaxActivity represent the partial row activity of the respective other block.
 */
bool StochPresolverBoundStrengthening::strengthenBoundsInBlock(const BLOCK_INDEX& block, bool& infeasible) {
   if (infeasible)
      return false;

   bool tightened = false;

   const SparseStorageDynamic& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();
   if (mat.n_rows() == 0)
      return tightened;

   const DenseVector<double>& lb = presolve_data.get_lower_bounds(block);
   const DenseVector<double>& ub = presolve_data.get_upper_bounds(block);

   const DenseVector<double>& lhs = presolve_data.get_left_hand_sides(block);
   const DenseVector<double>& rhs = presolve_data.get_right_hand_sides(block);

   const DenseVector<int>& nnzs_row = presolve_data.get_nnz_row(block);

   /* for every row in the current block and every entry in said row check if we can improve on the currently known bounds */
   for (int row = 0; row < mat.n_rows(); ++row) {
      const ROW_INDEX row_INDEX = block.row_from_block(row);

      const auto [actmin_part, actmax_part, actmin_ubndd, actmax_ubndd] = presolve_data.getRowActivities(row_INDEX);

      /* two or more unbounded variables make it impossible to derive new bounds so skip the row completely */
      if (actmin_ubndd >= 2 && actmax_ubndd >= 2)
         continue;

      /* if the partial row activities (so the activities of all bounded variables) exceed some limit we skip the row since no useful
       * and numerically stable bounds will be obtained here
       */
      if (std::fabs(actmin_part) >= limit_partial_activity && std::fabs(actmax_part) >= limit_partial_activity)
         continue;

      for (int64_t j = mat.getRowPtr(row).start; j < mat.getRowPtr(row).end; j++) {
         assert(mat.getRowPtr(row).end - mat.getRowPtr(row).end < nnzs_row[row]);

         // compute the possible new bounds on variable x_colIdx:
         const int col = mat.get_idx(j);
         const double a_ik = mat.get_coef(j);

         assert(!PIPSisZero(a_ik));
         if (PIPSisLT(std::fabs(a_ik), limit_entry))
            continue;

         /* row activities without the entry currently in focus */
         double actmin_row_without_curr = -std::numeric_limits<double>::infinity();
         double actmax_row_without_curr = std::numeric_limits<double>::infinity();

         /* subtract current entry from row activity */
         if (actmin_ubndd == 0)
            actmin_row_without_curr = (PIPSisLE(a_ik, 0)) ? actmin_part - a_ik * ub[col] : actmin_part - a_ik * lb[col];
         else if (actmin_ubndd == 1) {
            /* if the current entry is the unbounded one we can deduce bounds and the partial activity is the row activity excluding the current col
             */
            if ((PIPSisLE(a_ik, 0.0) && ub[col] == INF_POS) || (PIPSisLE(0.0, a_ik) && lb[col] == INF_NEG))
               actmin_row_without_curr = actmin_part;
         }

         if (actmax_ubndd == 0)
            actmax_row_without_curr = (PIPSisLE(a_ik, 0)) ? actmax_part - a_ik * lb[col] : actmax_part - a_ik * ub[col];
         else if (actmax_ubndd == 1) {
            /* if the current entry is the unbounded one we can deduce bounds and the partial activity is the row activity excluding the current col
             */
            if ((PIPSisLE(a_ik, 0.0) && lb[col] == INF_NEG) || (PIPSisLE(0.0, a_ik) && ub[col] == INF_POS))
               actmax_row_without_curr = actmax_part;
         }

         /* a singleton row has zero activity without the current column - we skip it here though - it will be left for the singleton row presolver */
         if (nnzs_row[row] == 1) {
            assert(actmin_ubndd <= 1);
            assert(actmax_ubndd <= 1);
            assert(PIPSisZero(actmin_row_without_curr, feastol));
            assert(PIPSisZero(actmax_row_without_curr, feastol));
            continue;
         }

         double lbx_new = INF_NEG;
         double ubx_new = INF_POS;

         /* l - y <= ax <= u - y; for equalities l == u */

         /* ax <= u - min(y) */
         /* l - max(y) <= ax */
         if (PIPSisLT(0.0, a_ik)) {
            /* x <= [u - min(y)] / a */
            if (rhs[row] != INF_POS)
               ubx_new = (rhs[row] - actmin_row_without_curr) / a_ik;

            /* [l - max(y)] / a <= x */
            if (lhs[row] != INF_NEG)
               lbx_new = (lhs[row] - actmax_row_without_curr) / a_ik;
         }
         else {
            /* [u - min(y)] / a <= x */
            if (rhs[row] != INF_POS)
               lbx_new = (rhs[row] - actmin_row_without_curr) / a_ik;
            /* x <= [l - max(y)] / a */
            if (lhs[row] != INF_NEG)
               ubx_new = (lhs[row] - actmax_row_without_curr) / a_ik;
         }

         if (std::fabs(ubx_new) > limit_bounds)
            ubx_new = INF_POS;
         if (std::fabs(lbx_new) > limit_bounds)
            lbx_new = INF_NEG;

         bool row_propagated = false;
         /* here we have to store and communicate found changes - only one process should change an upper / lower bound of a variable */
         if (block.block_type() == BlockType::A_MAT) {

            /* store found upper bound if better */
            if (ubx_new != INF_POS) {
               /* we store upper bound inverted so that MPI communication can simple do a min over all entries */
               if (ubx_new < ub[col] && PIPSisLT(ub_linking_var[col], -ubx_new)) {
                  local_bound_tightenings = true;
                  ub_linking_var[col] = -ubx_new;
                  rows_ub[col] = row_INDEX;
               }
            }

            /* store found lower bound if better */
            if (lbx_new != INF_NEG) {
               if (lb[col] < lbx_new && PIPSisLT(lbx_new, lb_linking_var[col])) {
                  local_bound_tightenings = true;
                  lb_linking_var[col] = lbx_new;
                  rows_lb[col] = row_INDEX;
               }
            }
         }
         else
            row_propagated = rowPropagatedBounds(row_INDEX, block.col_from_block(col), lbx_new, ubx_new, infeasible);

         if (row_propagated && (block.node() != -1 || my_rank == 0))
            ++tightenings;
         tightened = tightened || row_propagated;
      }
   }

   return tightened;
}

bool StochPresolverBoundStrengthening::rowPropagatedBounds(
      const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, bool& infeasible) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert_if_then(!row.is_empty(), row.is_node_valid(nChildren));
   assert_if_then(!row.is_empty(), !presolve_data.was_removed(row));
   assert(!presolve_data.was_removed(col));

   if (infeasible)
      return false;

   const bool at_root_node = !row.is_empty() && col.is_linking_col() && row.node() == -1;

#ifndef NDEBUG
   if (col.is_linking_col() && !at_root_node) {
      assert(PIPS_MPIisValueEqual(col.index()));
      assert(PIPS_MPIisValueEqual(xlow_new));
      assert(PIPS_MPIisValueEqual(xupp_new));
      assert(PIPS_MPIgetSum(row.is_empty() ? 0 : 1) == 1);
   }
   else if (col.is_linking_col() && at_root_node) {
      assert(PIPS_MPIisValueEqual(col.index()));
      assert(PIPS_MPIisValueEqual(xlow_new));
      assert(PIPS_MPIisValueEqual(xupp_new));
   }
#endif

   if (xlow_new == INF_NEG && xupp_new == INF_POS)
      return false;

   const auto [xlow_old, xupp_old] = presolve_data.get_bounds(col);

   if (presolve_data.isTrackedColumn(col)) {
      std::cout << "TRACKING_COLUMN: new bounds [" << xlow_new << ", " << xupp_new << "] propagated for column " << col << " from row " << row
                << ":\n";
      std::cout << "\tbounds were [" << xlow_old << ", " << xupp_old << "]\n";
   }

   /* adjust bounds */
   bool upper_bound_changed = false;
   bool lower_bound_changed = false;

   const double min_impact_bound_change = feastol;
   // TODO : do not tighten bounds if impact is too low or bound is bigger than threshold_bound_tightening
   // if( fabs(ubx) < 1e8 && (PIPSisZero(ixupp) || feastol * 1e3 <= fabs(xupp- ubx) ) )

   /// set upper bound
   if (xupp_new < xupp_old) {
      if (std::fabs(xupp_new) < limit_max_bound_accepted && min_impact_bound_change <= (xupp_old - xupp_new)) {
         if (std::fabs(xupp_new) < 1e-8) {
            xupp_new = 0.0;
         }

         assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(xupp_new));
         assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(xupp_old));

         bool updated = false;
         bool is_infeasible = false;
         presolve_data.update_bound(col, xupp_new, BoundChangeType::UPPER, false, updated, is_infeasible);

         if (is_infeasible) {
            infeasible_message("Detected infeasible new upper bound!", "StochPresolverBoundStrengthening.C", "rowPropagatedBounds");
            infeasible = true;
         }

         if (updated) {
            /* store node and row that implied the bound (necessary for resetting bounds later on) */
            presolve_data.markRowAsImplyingColumnBound(col, row, true);
            upper_bound_changed = true;
         }
      }
   }
   /// set lower bound
   if (xlow_old < xlow_new) {
      if (std::fabs(xlow_new) < limit_max_bound_accepted && min_impact_bound_change <= (xlow_old - xlow_new)) {
         if (std::fabs(xlow_new) < 1e-8) {
            xlow_new = 0.0;
         }

         assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(xlow_new));
         assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(xlow_old));

         bool updated = false;
         bool is_infeasible = false;
         presolve_data.update_bound(col, xlow_new, BoundChangeType::LOWER, false, updated, is_infeasible);

         if (is_infeasible) {
            infeasible_message("Detected infeasible new lower bound!", "StochPresolverBoundStrengthening.C", "rowPropagatedBounds");
            infeasible = true;
         }

         if (updated) {
            /* store node and row that implied the bound (necessary for resetting bounds later on) */
            presolve_data.markRowAsImplyingColumnBound(col, row, false);
            lower_bound_changed = true;
         }
      }
   }

   /// if a linking variable was tightened (with a row that is not in B0) it's dual has to be communicated in postsolve
   /// if a linking row was used to tighten a bound it has to be stored on all processes and used for postsolve by all processes (if the bound was
   /// tight) for linking variables we need to figure out a row that has been used for it's tightening

   /// every process should have the same root node data thus all of them should propagate their rows similarly

   /// linking rows require a different postsolve event since propagating linking rows need to be stored by every process and need to be postsolved at
   /// the same time
   if (lower_bound_changed)
      presolve_data.getPostsolver().notifyRowPropagatedBound(row, col, xlow_old, xlow_new, false, presolve_data.getSystemMatrix(row.system_type()));
   if (upper_bound_changed)
      presolve_data.getPostsolver().notifyRowPropagatedBound(row, col, xupp_old, xupp_new, true, presolve_data.getSystemMatrix(row.system_type()));

   if (!row.is_empty()) {
      if ((lower_bound_changed || upper_bound_changed) && row.is_linking_row() && !at_root_node) {
         linking_row_propagation_needed = true;

         if (row.is_equality())
            store_linking_row_A[row.index()] = 1;
         else
            store_linking_row_C[row.index()] = 1;
      }
   }

#ifndef NDEBUG
   const auto [xlow_after, xupp_after] = presolve_data.get_bounds(col);
   assert(xlow_after <= xupp_after);
#endif
   return (lower_bound_changed || upper_bound_changed);
}

void StochPresolverBoundStrengthening::syncLinkingRowsStore() {
   PIPS_MPIgetLogicOrInPlace(linking_row_propagation_needed);

   if (!linking_row_propagation_needed)
      return;

   // sync array of rows that propagated
   PIPS_MPIsumArrayInPlace(store_linking_row_A);
   PIPS_MPIsumArrayInPlace(store_linking_row_C);

   linking_row_propagation_needed = false;
}
