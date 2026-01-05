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
#include "PropagationType.h"

StochPresolverBoundStrengthening::StochPresolverBoundStrengthening(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb, "BoundTightening"), limit_iter(pipsipmpp_options::get_int_parameter("PRESOLVE_BOUND_STR_MAX_ITER")),
      limit_entry(pipsipmpp_options::get_double_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_ENTRY")),
      limit_partial_activity(pipsipmpp_options::get_double_parameter("PRESOLVE_BOUND_STR_MAX_PARTIAL_ACTIVITY")),
      limit_bounds(pipsipmpp_options::get_double_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_BOUNDS")),
      limit_max_bound_accepted(pipsipmpp_options::get_double_parameter("PRESOLVE_MAX_BOUND_ACCEPTED")), local_bound_tightenings(false),
      linking_row_propagation_needed(false) {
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

   in_other_queue.resize(n_linking_eq + n_linking_ineq, 0);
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

/** Collect all rows currently marked for propagation. */
void StochPresolverBoundStrengthening::collect_rows_marked_for_propagation() {

   for (int node = 0; node < nChildren; ++node) {
      const auto& propagation_vec_eq = presolve_data.get_row_propagation_status(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node));

      for (int irow = 0; irow < propagation_vec_eq.length(); ++irow) {
         if (propagates_actmin(propagation_vec_eq[irow]) || propagates_actmax(propagation_vec_eq[irow])) {
            rows_for_local_propagation.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, node, irow, false));
         }
      }

      const auto& propagation_vec_ineq = presolve_data.get_row_propagation_status(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node));

      for (int irow = 0; irow < propagation_vec_ineq.length(); ++irow) {
         if (propagates_actmin(propagation_vec_ineq[irow]) || propagates_actmax(propagation_vec_ineq[irow])) {
            rows_for_local_propagation.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, node, irow, false));
         }
      }
   }

   /* B0 */
   const auto& propagation_vec_eq = presolve_data.get_row_propagation_status(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1));

   for (int irow = 0; irow < propagation_vec_eq.length(); ++irow) {
      if (propagates_actmin(propagation_vec_eq[irow]) || propagates_actmax(propagation_vec_eq[irow])) {
         rows_for_global_propagation.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, irow, false));
      }
   }

   /* Bl0 */
   if (presolve_data.hasLinking(SystemType::EQUALITY_SYSTEM)) {
      const auto& propagation_vec_eq_link = presolve_data.get_row_propagation_status(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1));

      for (int irow = 0; irow < propagation_vec_eq_link.length(); ++irow) {
         if (propagates_actmin(propagation_vec_eq_link[irow]) || propagates_actmax(propagation_vec_eq_link[irow])) {
            /* Bl has local and global parts, so push it to both queues. */
            rows_for_global_propagation.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, irow, true));
         }
      }
   }

   /* D0 */
   const auto& propagation_vec_ineq = presolve_data.get_row_propagation_status(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1));

   for (int irow = 0; irow < propagation_vec_ineq.length(); ++irow) {
      if (propagates_actmin(propagation_vec_ineq[irow]) || propagates_actmax(propagation_vec_ineq[irow])) {
         rows_for_global_propagation.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, irow, false));
      }
   }

   /* Dl0 */
   if (presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM)) {
      const auto& propagation_vec_ineq = presolve_data.get_row_propagation_status(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1));

      for (int irow = 0; irow < propagation_vec_ineq.length(); ++irow) {
         if (propagates_actmin(propagation_vec_ineq[irow]) || propagates_actmax(propagation_vec_ineq[irow])) {
            /* Dl has local and global parts, so push it to both queues. */
            rows_for_global_propagation.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, irow, true));
         }
      }
   }
}

/** Propagate the given row in the given block matrix. */
void StochPresolverBoundStrengthening::propagate_row_in_block(
      int irow, int propagation_status, const BLOCK_INDEX& block, bool& infeasible, std::queue<ROW_INDEX>& queue) {
   const ROW_INDEX row = block.row_from_block(irow);

   const auto [actmin_part, actmax_part, actmin_ubndd, actmax_ubndd] = presolve_data.getRowActivities(row);

   const SparseStorageDynamic& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();
   const DenseVector<double>& lb = presolve_data.get_lower_bounds(block);
   const DenseVector<double>& ub = presolve_data.get_upper_bounds(block);

   const auto [lhs, rhs] = presolve_data.get_bounds(row);

   for (int64_t j = mat.getRowPtr(irow).start; j < mat.getRowPtr(irow).end; j++) {
      // compute the possible new bounds on variable x_colIdx:
      const int col = mat.get_idx(j);
      const double a_ik = mat.get_coef(j);

      assert(!PIPSisZero(a_ik));
      if (PIPSisLT(std::fabs(a_ik), limit_entry))
         continue;

      /* row activities without the entry currently in focus */
      double lb_new = INF_NEG;
      double ub_new = INF_POS;

      if (propagates_actmin(propagation_status)) {
         double actmin_row_without_curr = INF_NEG;

         /* subtract current entry from row activity */
         if (actmin_ubndd == 0)
            actmin_row_without_curr = (PIPSisLE(a_ik, 0)) ? actmin_part - a_ik * ub[col] : actmin_part - a_ik * lb[col];
         else if (actmin_ubndd == 1) {
            /* if the current entry is the unbounded one we can deduce bounds and the partial activity is the row activity excluding the current col
             */
            if ((PIPSisLE(a_ik, 0.0) && ub[col] == INF_POS) || (PIPSisLE(0.0, a_ik) && lb[col] == INF_NEG))
               actmin_row_without_curr = actmin_part;
         }

         /* l - y <= ax <= u - y; for equalities l == u */

         /* ax <= u - min(y) */
         /* l - max(y) <= ax */
         if (PIPSisLT(0.0, a_ik)) {
            /* x <= [u - min(y)] / a */
            if (rhs != INF_POS)
               ub_new = (rhs - actmin_row_without_curr) / a_ik;
         }
         else {
            /* [u - min(y)] / a <= x */
            if (rhs != INF_POS)
               lb_new = (rhs - actmin_row_without_curr) / a_ik;
         }
      }

      if (propagates_actmax(propagation_status)) {
         double actmax_row_without_curr = INF_POS;

         if (actmax_ubndd == 0)
            actmax_row_without_curr = (PIPSisLE(a_ik, 0)) ? actmax_part - a_ik * lb[col] : actmax_part - a_ik * ub[col];
         else if (actmax_ubndd == 1) {
            /* if the current entry is the unbounded one we can deduce bounds and the partial activity is the row activity excluding the current col
             */
            if ((PIPSisLE(a_ik, 0.0) && lb[col] == INF_NEG) || (PIPSisLE(0.0, a_ik) && ub[col] == INF_POS))
               actmax_row_without_curr = actmax_part;
         }

         /* l - y <= ax <= u - y; for equalities l == u */

         /* ax <= u - min(y) */
         /* l - max(y) <= ax */
         if (PIPSisLT(0.0, a_ik)) {
            /* [l - max(y)] / a <= x */
            if (lhs != INF_NEG)
               lb_new = (lhs - actmax_row_without_curr) / a_ik;
         }
         else {
            /* x <= [l - max(y)] / a */
            if (lhs != INF_NEG)
               ub_new = (lhs - actmax_row_without_curr) / a_ik;
         }
      }

      if (std::fabs(ub_new) > limit_bounds)
         ub_new = INF_POS;
      if (std::fabs(lb_new) > limit_bounds)
         lb_new = INF_NEG;

      /* here we have to store and communicate found changes - only one process should change an upper / lower bound of a variable */
      if (block.block_type() == BlockType::A_MAT) {
         /* store found upper bound if better */
         if (ub_new != INF_POS) {
            /* we store upper bound inverted so that MPI communication can simple do a min over all entries */
            if (ub_new < ub[col] && PIPSisLT(ub_linking_var[col], -ub_new)) {
               local_bound_tightenings = true;
               ub_linking_var[col] = -ub_new;
               rows_ub[col] = row;
            }
         }

         /* store found lower bound if better */
         if (lb_new != INF_NEG) {
            if (lb[col] < lb_new && PIPSisLT(lb_new, lb_linking_var[col])) {
               local_bound_tightenings = true;
               lb_linking_var[col] = lb_new;
               rows_lb[col] = row;
            }
         }
      }
      else
         rowPropagatedBounds(row, block.col_from_block(col), lb_new, ub_new, infeasible, queue);
   }
}

/** Propagate the given row's global part, so only its B/D0 and Bl/Dl0 matrices. */
void StochPresolverBoundStrengthening::propagate_global_row(const ROW_INDEX& row, bool& infeasible) {
   assert(row.node() == -1);
   const auto [actmin_part, actmax_part, actmin_ubndd, actmax_ubndd] = presolve_data.getRowActivities(row);

   /* two or more unbounded variables make it impossible to derive new bounds so skip the row completely */
   if (actmin_ubndd >= 2 && actmax_ubndd >= 2) {
      return;
   }

   /* if the partial row activities (so the activities of all bounded variables) exceed some limit we skip the row since no useful
    * and numerically stable bounds will be obtained here
    */
   if (std::fabs(actmin_part) >= limit_partial_activity && std::fabs(actmax_part) >= limit_partial_activity) {
      return;
   }

   /* Leave singleton rows for the singleton row presolver. */
   if (presolve_data.get_nnz(row) <= 1) {
      return;
   }

   auto row_propagation_status = presolve_data.get_row_propagation_status(row);

   /* If the row_propagation_status is not set at this point, the row was moved/appended from local to global/global to local propagation. In this
    * case we simply fully propagate the row. */
   if (row_propagation_status == PROPAGATES_NONE)
      row_propagation_status = PROPAGATES_BOTH;

   if (!row.is_linking_row()) {
      /* Propagate B/D0. */
      BLOCK_INDEX bmat(row.system_type(), BlockType::B_MAT, row.node());
      propagate_row_in_block(row.index(), row_propagation_status, bmat, infeasible, rows_for_global_propagation);
   }
   else {
      /* Propagate B/Dl0. */
      BLOCK_INDEX bl0(row.system_type(), BlockType::BL_MAT, -1);
      propagate_row_in_block(row.index(), row_propagation_status, bl0, infeasible, rows_for_global_propagation);
   }
}

/** Propagate the given row's local part, so either the full [A/Ci B/Di] or its local linking parts B/Dli. */
void StochPresolverBoundStrengthening::propagate_row_local(const ROW_INDEX& row, bool& infeasible) {
   assert_if_then(!row.is_linking_row(), row.node() != -1);

   const auto [actmin_part, actmax_part, actmin_ubndd, actmax_ubndd] = presolve_data.getRowActivities(row);

   /* two or more unbounded variables make it impossible to derive new bounds so skip the row completely */
   if (actmin_ubndd >= 2 && actmax_ubndd >= 2) {
      return;
   }

   /* if the partial row activities (so the activities of all bounded variables) exceed some limit we skip the row since no useful
    * and numerically stable bounds will be obtained here
    */
   if (std::fabs(actmin_part) >= limit_partial_activity && std::fabs(actmax_part) >= limit_partial_activity) {
      return;
   }

   /* Leave singleton rows for the singleton row presolver. */
   if (presolve_data.get_nnz(row) <= 1) {
      return;
   }

   auto row_propagation_status = presolve_data.get_row_propagation_status(row);

   /* If the row_propagation_status is not set at this point, the row was moved/appended from local to global/global to local propagation. In this
    * case we simply fully propagate the row. */
   if (row_propagation_status == PROPAGATES_NONE)
      row_propagation_status = PROPAGATES_BOTH;

   if (!row.is_linking_row()) {
      /* Propagate the full [A/Ci B/Di]. */
      BLOCK_INDEX bmat(row.system_type(), BlockType::B_MAT, row.node());
      propagate_row_in_block(row.index(), row_propagation_status, bmat, infeasible, rows_for_local_propagation);

      BLOCK_INDEX amat(row.system_type(), BlockType::B_MAT, row.node());
      propagate_row_in_block(row.index(), row_propagation_status, amat, infeasible, rows_for_local_propagation);
   }
   else {
      /* Propagate everything but B/Dl0. */
      for (int node = 0; node < nChildren; ++node) {
         if (presolve_data.nodeIsDummy(node))
            continue;

         BLOCK_INDEX bli(row.system_type(), BlockType::BL_MAT, node);
         propagate_row_in_block(row.index(), row_propagation_status, bli, infeasible, rows_for_local_propagation);
      }
   }
}

/** Perform activity based bound tightening.
 *
 * First, we collect all rows that are marked for propagation in a queue. We additionally store the rows in B/D0 and B/Dl0 a second time in a second
 * queue. We can first do root node propagation this way, e.g., all processes at once propagate only using B/D0 and B/Dl0 (and the activities of the
 * linking rows). This is safe and done by all processes at once.
 *
 * This type of propagation only resets the the B/D0 row propagation status.
 *
 * When done, we switch to local rows and propagate all A/C_i, B/D_i and the local Bl_i. Whenever we encounter a linking variable bound change
 * however, we apply it locally but also buffer it. After this round of tightening is done, all processes communicate the newly found linking variable
 * bounds and the process having found the tightest bound stores a postsolve operation.
 *
 * A row gets marked for propagation in PresolveData when e.g. the bound of a column in
 * the row changes or the rows right/left-hand side gets tightened.
 *
 * While !done:
 * - Iterate all marked rows (only local parts of linking rows) and propagate new bounds for each column in the row (this might create new rows for
 * propagation!)
 * - Communicate the newly found linking variable bounds (this might create new rows for propagation!)
 * - Store linking rows needed for postsolve
 */
void StochPresolverBoundStrengthening::run(bool& infeasible, bool& unbounded) {
   int iter = 0;
   bool done = false;

   resize_arrays();

   /* Collect all local rows marked for propagation in member rows_for_propagation. */
   collect_rows_marked_for_propagation();

   done = PIPS_MPIgetLogicOr(rows_for_local_propagation.empty() || rows_for_global_propagation.empty());

   while (!done && iter < limit_iter && !infeasible) {
      ++iter;
      resetArrays();

      /* informing the postsolve that the bound tightening presolve is starting. */
      presolve_data.getPostsolver().beginBoundTightening();

      /* Propagate only within B/D0 and B/Dl0. It is important to do the root nodes first as all processes do the same propagation here and we need
       * not worry about postsolve or synchronization. Note that this following propagation loop resets the propagation status of linking rows even
       * though they did not fully propagate. We do this to apply propagation exhaustively in B/Dl0, but later one we need to keep in mind that the
       * propagation status of the linking rows needs to be set again. */
      swap_queues();
      while (!infeasible && !rows_for_global_propagation.empty()) {
         const auto next_root_row = rows_for_global_propagation.front();
         rows_for_global_propagation.pop();

         /* If this is not a root row, it was added during propagation when propagating a root row. Move it to the local queue. */
         if (next_root_row.node() != -1) {
            rows_for_local_propagation.push(next_root_row);
            continue; /* Don't reset the row's status in this case! */
         }

         /* If this is a linking row, push it to the local queue as well. The check is_row_in_other_queue is necessary as we reset the row's
          * propagation status further down. */
         if (next_root_row.is_linking_row() && !is_row_in_other_queue(next_root_row.index())) {
            mark_row_in_other_queue(next_root_row.index());
            rows_for_local_propagation.push(next_root_row);
         }

         propagate_global_row(next_root_row, infeasible);
         presolve_data.reset_row_propagation_status(next_root_row);
      }

      assert(PIPS_MPIisValueEqual((int)infeasible));

      if (infeasible)
         break;

      presolve_data.postsolver->putLinkingVarsSyncEvent();

      /* Propagate local rows and local part of linking rows until none propagate anymore. */
      swap_queues();
      while (!infeasible && !rows_for_local_propagation.empty()) {
         const auto next_local_row = rows_for_local_propagation.front();
         rows_for_local_propagation.pop();

         /* If this is a B/D0 block row, move it to the other queue. */
         if (!next_local_row.is_linking_row() && next_local_row.node() == -1) {
            rows_for_global_propagation.push(next_local_row);
            continue; /* Don't reset the row's status in this case! */
         }

         /* Append the linking row to the local queue as well. The check is_row_in_other_queue is necessary as we reset the row's
          * propagation status further down. */
         if (next_local_row.is_linking_row() && !is_row_in_other_queue(next_local_row.index())) {
            mark_row_in_other_queue(next_local_row.index());
            rows_for_global_propagation.push(next_local_row);
         }

         propagate_row_local(next_local_row, infeasible);
         presolve_data.reset_row_propagation_status(next_local_row);
      }

      PIPS_MPIgetLogicOrInPlace(infeasible);

      if (infeasible)
         break;

      /* Communicate the found linking variable bounds. */
      communicateLinkingVarBounds(infeasible);

      if (infeasible)
         break;

      /* storing the linking rows in A and C that have been modified during the presolve. This is required in the
       * postsolve procedure */
      syncLinkingRowsStore();
      presolve_data.getPostsolver().endBoundTightening(store_linking_row_A, store_linking_row_C,
            presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM), presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

      /* clearing the storage */
      std::fill(store_linking_row_A.begin(), store_linking_row_A.end(), 0);
      std::fill(store_linking_row_C.begin(), store_linking_row_C.end(), 0);

      /* Check whether we need another round of bound tightening. */
      done = PIPS_MPIgetLogicOr(rows_for_global_propagation.empty() && rows_for_local_propagation.empty());
      presolve_data.allreduceAndApplyLinkingRowActivities();

      assert(!infeasible);
      assert(!linking_row_propagation_needed);
      assert(presolve_data.reductionsEmpty());
      assert(presolve_data.presolve_dataInSync());
   }
}

void StochPresolverBoundStrengthening::communicateLinkingVarBounds(bool& infeasible) {
   if (infeasible)
      return;

   PIPS_MPIgetLogicOrInPlace(local_bound_tightenings);

   if (!local_bound_tightenings)
      return;

   const int n_linking_vars = presolve_data.n_linking_vars();

   // TODO : make vector bool
   std::vector<double> lbx_ubx(2 * n_linking_vars);
   std::copy(lb_linking_var.begin(), lb_linking_var.end(), lbx_ubx.begin());
   std::copy(ub_linking_var.begin(), ub_linking_var.end(), lbx_ubx.begin() + n_linking_vars);

   std::vector<std::pair<double, int>> maxloc_bounds = PIPS_MPImaxlocArray(lbx_ubx);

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
         rowPropagatedBounds(
               row, col, is_lower_bound ? best_bound : INF_NEG, is_lower_bound ? INF_POS : -best_bound, infeasible, rows_for_global_propagation);
      }
      else if (best_rank != -1) {
         rowPropagatedBounds(ROW_INDEX::EMPTY_ROW(), col, is_lower_bound ? best_bound : INF_NEG, is_lower_bound ? INF_POS : -best_bound, infeasible,
               rows_for_global_propagation);
      }
      else
         assert(false && "This cannot happen!");
   }
   local_bound_tightenings = false;

   PIPS_MPIgetLogicOrInPlace(infeasible);
}

void StochPresolverBoundStrengthening::rowPropagatedBounds(
      const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, bool& infeasible, std::queue<ROW_INDEX>& queue) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert_if_then(!row.is_empty(), row.is_node_valid(nChildren));
   assert_if_then(!row.is_empty(), !presolve_data.was_removed(row));
   assert(!presolve_data.was_removed(col));

   if (infeasible)
      return;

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
      return;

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
         bool infeasible = false;
         presolve_data.update_bound(col, xupp_new, BoundChangeType::UPPER, false, updated, infeasible, &queue);

         if (infeasible) {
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
         bool infeasible = false;
         presolve_data.update_bound(col, xlow_new, BoundChangeType::LOWER, false, updated, infeasible, &queue);

         if (infeasible) {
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
