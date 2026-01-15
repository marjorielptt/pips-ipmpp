/*
 * StochPresolverModelCleanup.C
 *
 * Presolver to:
 *  - remove redundant rows from the problem
 *  - move inequalities with near equal lhs and rhs to the quality matrix
 *  - fix all columns in forcing rows
 *  - remove tiny coefficients
 */
// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "StochPresolverModelCleanup.h"

#include "PIPSIPMppOptions.h"
#include "StochPresolverParallelColumns.h"

#include <numeric>
#include <cmath>
#include <vector>

StochPresolverModelCleanup::StochPresolverModelCleanup(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb, "Cleanup"),
      limit_min_mat_entry(pipsipmpp_options::get_double_parameter("PRESOLVE_MODEL_CLEANUP_MIN_MATRIX_ENTRY")),
      limit_max_matrix_entry_impact(pipsipmpp_options::get_double_parameter("PRESOLVE_MODEL_CLEANUP_MAX_MATRIX_ENTRY_IMPACT")),
      limit_matrix_entry_impact_feasdist(pipsipmpp_options::get_double_parameter("PRESOLVE_MODEL_CLEANUP_MATRIX_ENTRY_IMPACT_FEASDIST")) {
}

void StochPresolverModelCleanup::run(bool& infeasible, bool& unbounded) {
   bool infeasible_eq, infeasible_ineq;

   /* First, remove all redundant rows. */
   remove_redundant_rows(SystemType::EQUALITY_SYSTEM, infeasible_eq);
   remove_redundant_rows(SystemType::INEQUALITY_SYSTEM, infeasible_ineq);

   infeasible = infeasible_eq || infeasible_ineq;
   PIPS_MPIgetLogicOrInPlace(infeasible);
   if (infeasible) {
      infeasible_message("ModelCleanup detected infeasibility.", "StochPresolverModelCleanup", "remove_redundant_rows");
   }

   /* Next, transform inequalities into equalities if possible. */
   transform_inequalities_to_equalities();

   if (!infeasible) {
      /* Removal of redundant rows might induce non-zero changes. TODO: get rid of this - if all processes remove a linking row at once, non-zero
       * changes need not be buffered. */
      presolve_data.allreduceAndApplyNnzChanges();

      /* Remove forcing rows and all columns within these rows. */

      /* Post-solving local (non-linking/non B/D0) forcing rows reintroduces linking columns selectively on some processes. We put a linking vars sync
       * event onto the postsolve stack here, to communicate changed linking variable duals/slacks. */
      presolve_data.postsolver->putLinkingVarsSyncEvent();

      /* The forcing rows presolver fixed columns. This might affect lhs/rhs of linking rows which might change their slack. Communicate these slack
       * changes in postsolve. */
      presolve_data.postsolver->putLinkingRowIneqSyncEvent();

      remove_forcing_rows(SystemType::EQUALITY_SYSTEM, infeasible_eq);
      remove_forcing_rows(SystemType::INEQUALITY_SYSTEM, infeasible_ineq);

      infeasible = infeasible_eq || infeasible_ineq;
      PIPS_MPIgetLogicOrInPlace(infeasible);
      if (infeasible) {
         infeasible_message("ModelCleanup detected infeasibility.", "StochPresolverModelCleanup", "remove_forcing_rows");
      }
   }

   /* remove entries from A and C matrices and updates transposed systems */
   if (!ran_tiny_entries && !infeasible) {
      removeTinyEntriesFromSystem(SystemType::EQUALITY_SYSTEM);
      removeTinyEntriesFromSystem(SystemType::INEQUALITY_SYSTEM);

      presolve_data.allreduceAndApplyNnzChanges();

      /* Turn off this presolving step. */
      ran_tiny_entries = true;
   }

   fixEmptyColumns(infeasible);

   // update all nnzCounters - set reductionStochvecs to zero afterwards
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceObjOffset();
   presolve_data.allreduceAndApplyLinkingRowActivities();

   if (distributed) {
      PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);
   }
}

/** Remove redundant rows in the constraint system. Compares the minimal and maximal row activity with the row bounds (lhs and rhs). If a row is found
 * to be redundant, it is removed. */
void StochPresolverModelCleanup::remove_redundant_rows(SystemType system_type, bool& infeasible) {
   infeasible = false;

   remove_redundant_rows(system_type, -1, false, infeasible);

   if (infeasible)
      return;

   remove_redundant_rows(system_type, -1, true, infeasible);

   if (infeasible)
      return;

   for (int node = 0; node < nChildren; node++) {
      remove_redundant_rows(system_type, node, false, infeasible);

      if (infeasible)
         return;
   }
}

void StochPresolverModelCleanup::remove_redundant_rows(SystemType system_type, int node, bool linking, bool& infeasible) {
   infeasible = false;

   assert_if_then(linking, node == -1);

   if (presolve_data.nodeIsDummy(node))
      return;

   if (linking && !presolve_data.hasLinking(system_type))
      return;

   updatePointersForCurrentNode(node, system_type);

   const DenseVector<int>& nnzs = linking ? *currNnzRowLink : *currNnzRow;

   for (int irow = 0; irow < nnzs.length(); ++irow) {

      const ROW_INDEX row(system_type, node, irow, linking);

      if (presolve_data.was_removed(row))
         continue;

      auto [actmin_part, actmax_part, actmin_unbounded, actmax_unbounded] = presolve_data.getRowActivities(row);
      const auto [lhs, rhs] = presolve_data.get_bounds(row);
      bool has_min_activity = actmin_unbounded == 0;
      bool has_max_activity = actmax_unbounded == 0;

      if (row.is_equality()) {
         assert(lhs == rhs);

         /* For a'x = rhs, the row is redundant if max{a'x} = min{a'x} = rhs. The row is infeasible if either max{a'x} < rhs or min{a'x} > rhs. */
         if (!has_min_activity || !has_max_activity)
            continue;

         /* rhs < min{a'x} || max{a'x} < rhs */
         if ((PIPSisLTFeas(rhs, actmin_part)) || (PIPSisLTFeas(actmax_part, rhs))) {
            std::cout << "Row " << row << " cannot meet it's rhs with it's computed activities: " << rhs << " \\notin [" << actmin_part << ","
                      << actmax_part << "]\n";
            infeasible = true;
            return;
         }

         /* rhs <= min{a'x} && max{a'x} <= rhs */
         if (PIPSisLEFeas(rhs, actmin_part) && PIPSisLEFeas(actmax_part, rhs)) {
#ifdef PIPS_DEBUG
            PIPSdebugMessage("Removing redundant equality row %s; min/max activity %g/%g; min/max unbounded %d/%d\n", to_string(row).c_str(),
                  actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
            presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif
            remove_redundant_row(row);
         }
      }
      else {
         /* For lhs <= a'x <= rhs we can remove lhs/rhs if lhs < min{a'x}/max{a'x} < rhs. The row is infeasible if max{a'x} < lhs / rhs < min{a'x}. */
         bool has_lhs = lhs != INF_NEG;
         bool has_rhs = rhs != INF_POS;

         /* max{a'x} < lhs or rhs < min{a'x} */
         if ((has_lhs && has_max_activity && PIPSisLTFeas(actmax_part, lhs)) || (has_rhs && has_min_activity && PIPSisLTFeas(rhs, actmin_part))) {
            std::cout << "Row " << row << " cannot meet it's lhs/rhs with it's computed activities: [" << lhs << "," << rhs << "] \\cap ["
                      << actmin_part << "," << actmax_part << "] = \\0\n";
            infeasible = true;
            return;
         }

         bool lhs_is_redundant = !has_lhs || (has_min_activity && PIPSisLEFeas(lhs, actmin_part));
         bool rhs_is_redundant = !has_rhs || (has_max_activity && PIPSisLEFeas(actmax_part, rhs));

         if (lhs_is_redundant && rhs_is_redundant) {
#ifdef PIPS_DEBUG
            PIPSdebugMessage("Removing redundant inequality row %s; min/max activity %g/%g; min/max unbounded %d/%d", to_string(row).c_str(),
                  actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
            presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif
            remove_redundant_row(row);
         }
         else if (has_rhs && rhs_is_redundant) {
#ifdef PIPS_DEBUG
            PIPSdebugMessage("Removing redundant rhs of inequality row %s; min/max activity %g/%g; min/max unbounded %d/%d", to_string(row).c_str(),
                  actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
            presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif
            remove_redundant_side(row, BoundChangeType::UPPER);
         }

         else if (has_lhs && lhs_is_redundant) {
#ifdef PIPS_DEBUG
            PIPSdebugMessage("Removing redundant lhs of inequality row %s; min/max activity %g/%g; min/max unbounded %d/%d", to_string(row).c_str(),
                  actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
            presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif
            remove_redundant_side(row, BoundChangeType::LOWER);
         }
      }
   }
}

/** Transform inequalities with equal lhs and rhs into equalities. */
void StochPresolverModelCleanup::transform_inequalities_to_equalities() {

   transform_inequalities_to_equalities(-1, false);
   transform_inequalities_to_equalities(-1, false);

   for (int node = 0; node < nChildren; ++node) {
      transform_inequalities_to_equalities(node, false);
   }
}

/** For the given node, transform inequalities with equal lhs and rhs into equalities. */
void StochPresolverModelCleanup::transform_inequalities_to_equalities(int node, bool linking) {
   if (presolve_data.nodeIsDummy(node))
      return;

   const BLOCK_INDEX dummy_block(SystemType::INEQUALITY_SYSTEM, linking ? BlockType::BL_MAT : BlockType::B_MAT, node);

   /* Iterate the rows of the current node. If std::abs(lhs - rhs) < eps, transform the row into an equality. */
   const auto& lhs_vec = presolve_data.get_left_hand_sides(dummy_block);
   const auto& rhs_vec = presolve_data.get_right_hand_sides(dummy_block);
   const auto& nnz_vec = presolve_data.get_nnz_row(dummy_block);

   for (int i_row = 0; i_row < lhs_vec.length(); ++i_row) {
      const ROW_INDEX source_row(SystemType::INEQUALITY_SYSTEM, node, i_row, false);

      /* Skip removed rows and leave singletons to the singleton presolver. No need to move those. */
      if (presolve_data.was_removed(source_row) || nnz_vec[i_row] <= 1)
         continue;

      const double lhs = lhs_vec[i_row];
      const double rhs = rhs_vec[i_row];

      if (PIPSisEQ(lhs, rhs)) {
#ifdef PIPS_DEBUG
         if (node != -1 || my_rank == 0) {
            PIPSdebugMessage("Found inequality that can be transformed into an equality: %s.", to_string(source_row).c_str());
            presolve_data.writeRowLocalToStreamDense(std::cout, source_row);
         }
#endif
         double new_rhs = (lhs == rhs) ? lhs : (lhs + rhs) / 2.0;
         auto new_row = presolve_data.append_row_to_system(SystemType::EQUALITY_SYSTEM, source_row, new_rhs, new_rhs, 1.0);

         presolve_data.postsolver->notify_row_transformed_to_equality(source_row, new_row, new_rhs);
         presolve_data.remove_row(source_row);
      }
   }
}

/** Remove forcing rows from system. */
void StochPresolverModelCleanup::remove_forcing_rows(SystemType system_type, bool& infeasible) {
   infeasible = false;

   /* Forcing rows at the root node can be removed directly, as all processes will detect the same rows as forcing. */
   remove_forcing_rows_root(system_type, false, infeasible);

   if (infeasible)
      return;

   if (presolve_data.hasLinking(system_type)) {
      remove_forcing_rows_root(system_type, true, infeasible);
   }

   if (infeasible)
      return;

   /* For local rows, we need to be more careful. We need to ensure that no two rows fix the same linking columns at the same time. Else,
    * postsolving this becomes messy. First, we collect the local forcing rows on this process together with all fixings that will be implied on
    * linking variables. We additionally remember the sequence in which we encountered each column while processing our forcing rows.
    *
    * We offset this sequence ID by the node * n_linking_vars making sure it becomes a globally valid sequence number.
    *
    * If all found bounds are feasible, we allreduce the bounds and min reduce the global sequence number. Then, we iterate all linking columns w.r.t.
    * their sequence number. This way we simulate a sequential forcing rows removal starting with node 0 and finishing with node N-1.
    *
    * This way we automatically determines the process responsible for fixing a certain linking column (if there are multiple candidates). The lower
    * rank process will be assigned to a linking variable that is fixed by two forcing rows in two different nodes.
    *
    * In postsolve, this process is reversed. Each process only postsolves the partial rows it fixed itself, ignoring all other fixed columns. We only
    * need to make sure that the final column dual multipliers + slacks for all re-introduced columns are communicated. */

   /* Collect forcing rows and implied bounds on linking variables. */

   /* Array for storing the collected bounds found for forcing rows. INF_POS means unfixed. */
   const int n_linking_vars = presolve_data.n_linking_vars();
   /* Array for storing a global order in which the columns get fixed. */
   std::vector<double> linking_vars_fixing(n_linking_vars, INF_POS);
   std::vector<int> global_fixing_id(n_linking_vars, -1);
   std::vector<ROW_INDEX> forcing_rows;
   int my_range_start = -1;
   int my_range_end = -1;

   /* Collect forcing rows in all children. */
   for (int node = 0; node < nChildren; node++) {

      if (presolve_data.nodeIsDummy(node))
         return;

      if (my_range_start == -1)
         my_range_start = node * n_linking_vars;

      my_range_end = (node + 1) * n_linking_vars;
      collect_forcing_rows_and_bound_changes(
            system_type, node, forcing_rows, linking_vars_fixing, global_fixing_id, node * n_linking_vars, infeasible);

      if (infeasible)
         break;
   }

   PIPS_MPIgetLogicOrInPlace(infeasible);
   if (infeasible)
      return;

   assert(0 <= my_range_start && my_range_start <= my_range_end);

   /* Allreduce the bounds. If no process found any forcing rows, return early. */
   if (PIPS_MPIgetLogicAnd(forcing_rows.empty()))
      return;

   PIPS_MPIminArrayInPlace(linking_vars_fixing);
   PIPS_MPIminArrayInPlace(global_fixing_id);

   /* Get the sequence in which to iterate the linking variables. */
   std::vector<int> linking_var_indices(n_linking_vars);
   /* Fill with sequential indices: 0, 1, 2, ... */
   std::iota(linking_var_indices.begin(), linking_var_indices.end(), 0);
   /* Sort the indices in ascending order. */
   std::sort(linking_var_indices.begin(), linking_var_indices.end(),
         [&global_fixing_id](size_t i, size_t j) { return global_fixing_id[i] < global_fixing_id[j]; });

   /* Iterate the linking columns in their global order. First, we fix columns that are fixed by lower rank processes. When the sequence counter is
    * within our admissible range (first to last non-zero child times n_linking_vars), we are also responsible for removing the forcing row. After
    * removing our own forcing row we go back to fixing columns fixed by higher rank processes. */
   int iseq;
   for (iseq = 0; iseq < n_linking_vars; ++iseq) {
      const int ilinkvar = linking_var_indices[iseq];
      const double fixing = linking_vars_fixing[ilinkvar];

      if (fixing == INF_POS) {
         assert(global_fixing_id[ilinkvar] == -1);
         continue;
      }

      assert(global_fixing_id[ilinkvar] != -1);

      /* If this process found a different fixing, the problem is infeasible. */
      if (linking_vars_fixing[ilinkvar] != INF_POS && linking_vars_fixing[ilinkvar] != fixing) {
         infeasible = true;
         return;
      }

      /* Break the fixing loop, it is time to fix our local forcing rows. */
      if (my_range_start <= iseq)
         break;

      /* Fix this column if it is on a previous process. */
      bool is_fixing_infeasible;
      COL_INDEX col(-1, ilinkvar);

      /* This process will not postsolve this column removal. We still need to mark it removed. */
      auto [lb, ub] = presolve_data.get_bounds(col);
      auto obj = presolve_data.get_objective(col);
      presolve_data.postsolver->notify_fixed_column(col, lb, ub, fixing, obj, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM),
            presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

#ifdef PIPS_DEBUG
      PIPSdebugMessage("Fixing column %s [%g, %g] to %g", to_string(col).c_str(), lb, ub, fixing);
#endif

      presolve_data.fix_column(col, fixing, is_fixing_infeasible);
      assert(!is_fixing_infeasible);
   }

   /* Remove our forcing rows and apply the rest of the bound changes. */
   for (auto& row : forcing_rows) {
      remove_forcing_row(row, infeasible);
      if (infeasible)
         return;
   }

   /* Already fix and remove all columns that are fixed by other processes. Check for infeasibility with the locally found fixings. */
   for (; iseq < n_linking_vars; ++iseq) {
      const int ilinkvar = linking_var_indices[iseq];

      /* We just fixed these columns. */
      if (iseq < my_range_end) {
         assert(presolve_data.was_removed(COL_INDEX(-1, ilinkvar)));
         continue;
      }

      const double fixing = linking_vars_fixing[ilinkvar];

      if (fixing == INF_POS)
         continue;

      /* If this process found a different fixing, the problem is infeasible. */
      if (linking_vars_fixing[ilinkvar] != INF_POS && linking_vars_fixing[ilinkvar] != fixing) {
         infeasible = true;
         return;
      }

      /* Remove columns that will be fixed (and postsolved) by other processes. */
      bool is_fixing_infeasible;
      COL_INDEX col(-1, ilinkvar);

      /* This process will not postsolve this column removal. We still need to mark it removed. */
      auto [lb, ub] = presolve_data.get_bounds(col);
      auto obj = presolve_data.get_objective(col);
      presolve_data.postsolver->notify_fixed_column(col, lb, ub, fixing, obj, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM),
            presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

#ifdef PIPS_DEBUG
      PIPSdebugMessage("Fixing column %s [%g, %g] to %g", to_string(col).c_str(), lb, ub, fixing);
#endif

      presolve_data.fix_column(col, fixing, is_fixing_infeasible);
      assert(!is_fixing_infeasible);
   }
}

/** Remove forcing rows at the root node. */
void StochPresolverModelCleanup::remove_forcing_rows_root(SystemType system_type, bool linking_rows, bool& infeasible) {
   updatePointersForCurrentNode(-1, system_type);
   const DenseVector<int>& nnzs = linking_rows ? *currNnzRowLink : *currNnzRow;

   for (int row_index = 0; row_index < nnzs.length(); ++row_index) {
      const ROW_INDEX row(system_type, -1, row_index, linking_rows);

      /* Skip deleted and singleton rows */
      if (presolve_data.get_nnz(row, false) <= 1)
         continue;

      const auto forcing_bound = is_row_forcing(row);

      if (forcing_bound != ForcingBound::NONE) {
         remove_forcing_row(row, infeasible);
         if (infeasible)
            return;
      }
   }
}

/** Iterate the given node and collect all forcing rows, as well as the bound changes they imply on linking variables. Should only be done for
 * non-root rows. We additionally remember when (in sequential order), which column has been fixed. This is important for communication in pre and
 * postsolve. */
void StochPresolverModelCleanup::collect_forcing_rows_and_bound_changes(SystemType system_type, int node, std::vector<ROW_INDEX>& forcing_rows,
      std::vector<double>& linking_vars_fixing, std::vector<int>& linking_vars_order, int order_offset, bool& infeasible) {
   assert(0 <= node && node < nChildren);

   infeasible = false;

   updatePointersForCurrentNode(node, system_type);
   assert(currAmat != nullptr);
   assert(currxuppParent != nullptr);
   assert(currxlowParent != nullptr);

   const auto& Amat = *currAmat;
   const auto& lbs = *currxlowParent;
   const auto& ubs = *currxuppParent;

   int seq = order_offset;
   for (int row_index = 0; row_index < Amat.n_rows(); ++row_index) {

      const ROW_INDEX row(system_type, node, row_index, false);

      /* Skip deleted and singleton rows */
      if (presolve_data.get_nnz(row) <= 1)
         continue;

      const auto forcing_bound = is_row_forcing(row);

      if (forcing_bound != ForcingBound::NONE) {
         auto row_ptr = Amat.getRowPtr(row_index);
         const auto* row_idx = Amat.get_idx();
         const auto* row_val = Amat.get_coef();

         forcing_rows.push_back(row);

         /* Iterate the row and set all linking variables to their bound in max activity direction. */
         for (int inz = row_ptr.start; inz < row_ptr.end; ++inz) {
            int jcol = row_idx[inz];
            double coef = row_val[inz];
            double fixing;

            if (coef > 0.0) {
               if (forcing_bound == ForcingBound::LOWER)
                  fixing = ubs[jcol];
               else
                  fixing = lbs[jcol];
            }
            else {
               if (forcing_bound == ForcingBound::LOWER)
                  fixing = lbs[jcol];
               else
                  fixing = ubs[jcol];
            }

            /* Check whether we already found a different fixing for the variable. In this case, the problem is infeasible. */
            if (linking_vars_fixing[jcol] != INF_POS && linking_vars_fixing[jcol] != fixing) {
               infeasible = true;
               std::cout << "Found conflicting fixings in forcing row detection. \n";
               return;
            }

            /* We've not fixed this column before. We need to give it a sequence number. */
            if (linking_vars_order[jcol] == -1) {
               linking_vars_order[jcol] = seq;
               ++seq;
            }

            linking_vars_fixing[jcol] = fixing;
         }
      }
   }
}

/** Return the forcing bound for a given row. Does not check infeasibility with respect to the row activities. */
ForcingBound StochPresolverModelCleanup::is_row_forcing(const ROW_INDEX& row) const {
   /* Check whether the row is forcing. For lhs <= a'x <= rhs either side can be forcing if
    *   max{a'x} = lhs
    * or
    *   min{a'x} = rhs
    * TODO: make tolerance a macro? The tolerance is not really well motivated. */
   const auto [actmin_part, actmax_part, actmin_unbounded, actmax_unbounded] = presolve_data.getRowActivities(row, false);
   const auto [lhs, rhs] = presolve_data.get_bounds(row, false);

   const bool has_min_activity = actmin_unbounded == 0;
   const bool has_max_activitiy = actmax_unbounded == 0;

   PIPSdebugMessage("Checking whether %s is forcing. activity [%g, %g]; counters %d/%d", to_string(row).c_str(), actmin_part, actmax_part,
         actmin_unbounded, actmax_unbounded);

   /* Check whether the lower bound is forcing. */
   if (lhs != INF_NEG && has_max_activitiy && PIPSisEQ(lhs, actmax_part, feastol * 0.01))
      return ForcingBound::LOWER;

   if (rhs != INF_POS && has_min_activity && PIPSisEQ(rhs, actmin_part, feastol * 0.01))
      return ForcingBound::UPPER;

   return ForcingBound::NONE;
}

/** Remove a forcing row form the system. Fix all columns of the row in forcing direction and remove the row.
 *
 * Root node rows need to be removed by all processes at the same time to guarantee correct postsolve. */
void StochPresolverModelCleanup::remove_forcing_row(const ROW_INDEX& row, bool& infeasible) {
   assert(!row.is_empty());
   assert(!presolve_data.was_removed(row));
   assert_if_then(row.node() == -1, PIPS_MPIisValueEqual(row.index()));

   const auto forcing_bound = is_row_forcing(row);
   assert(forcing_bound != ForcingBound::NONE);

#ifdef PIPS_DEBUG
   const auto [actmin_part, actmax_part, actmin_unbounded, actmax_unbounded] = presolve_data.getRowActivities(row, false);

   PIPSdebugMessage("Removing forcing row %s; min/max activity %g/%g; min/max unbounded %d/%d", to_string(row).c_str(), actmin_part, actmax_part,
         actmin_unbounded, actmax_unbounded);
   presolve_data.writeRowLocalToStreamDense(std::cout, row);
#endif

   /* Iterate the row and fix all columns in forcing direction. Then, remove the (now redundant) row. Notify the postsolver of the forcing row
    * removal. We need to first notify the postsolver of the forcing row as this needs to be postsolved after reintroducing the fixed columns. */
   const auto [lhs, rhs] = presolve_data.get_bounds(row, false);
   presolve_data.postsolver->notify_forcing_row(row, forcing_bound == ForcingBound::LOWER, presolve_data.getSystemMatrix(row.system_type()));

   fix_columns_in_forcing_row(row, forcing_bound, infeasible);

   /* Remove the empty row. We don't use get_bounds here as the row could have been a linking row. Linking rows have their lhs/rhs changes buffered
    * and might not be up to date at this point. */
   double lhs_new = INF_NEG;
   double rhs_new = INF_POS;

   if (lhs != INF_NEG)
      lhs_new = (forcing_bound == ForcingBound::LOWER) ? 0.0 : lhs - rhs;
   if (rhs != INF_POS)
      rhs_new = (forcing_bound == ForcingBound::UPPER) ? 0.0 : rhs - lhs;

   presolve_data.postsolver->notify_empty_row(row, lhs_new, rhs_new);
   presolve_data.remove_row(row);
}

void StochPresolverModelCleanup::fix_columns_in_forcing_row(const ROW_INDEX& row, ForcingBound forcing_bound, bool& infeasible) {
   infeasible = false;

   /* Iterate the row and fix all columns to their upper/lower bound. */
   if (row.is_linking_row()) {
      assert(row.node() == -1);

      fix_columns_in_forcing_row_block(row.index(), BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, -1), forcing_bound, infeasible);

      if (infeasible)
         return;

      /* linking rows Bli */
      for (int child = 0; child < nChildren; ++child) {
         {
            if (presolve_data.nodeIsDummy(child))
               continue;

            fix_columns_in_forcing_row_block(row.index(), BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, child), forcing_bound, infeasible);
            if (infeasible)
               return;
         }
      }
   }
   else {
      /* Bmat */
      fix_columns_in_forcing_row_block(row.index(), BLOCK_INDEX(row.system_type(), BlockType::B_MAT, row.node()), forcing_bound, infeasible);
      if (infeasible)
         return;

      /* Amat */
      if (row.node() != -1) {
         fix_columns_in_forcing_row_block(row.index(), BLOCK_INDEX(row.system_type(), BlockType::A_MAT, row.node()), forcing_bound, infeasible);
         if (infeasible)
            return;
      }
   }
}

void StochPresolverModelCleanup::fix_columns_in_forcing_row_block(int row, const BLOCK_INDEX& block, ForcingBound forcing_bound, bool& infeasible) {
   const SparseStorageDynamic& matrix = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();

   infeasible = false;

   assert(forcing_bound != ForcingBound::NONE);

   const auto row_ptr = matrix.getRowPtr(row);

   /* Iterate row from the back to not mess with the entries. */
   for (int iNz = row_ptr.end - 1; iNz >= row_ptr.start; --iNz) {
      const COL_INDEX col = block.col_from_block(matrix.get_idx(iNz));

      double coef = matrix.get_coef(iNz);
      auto [lb, ub] = presolve_data.get_bounds(col);
      double fix_val;

      /* fix column to its upper bound */
      if ((coef > 0.0 && forcing_bound == ForcingBound::LOWER) || (coef < 0.0 && forcing_bound == ForcingBound::UPPER)) {
         assert(ub != INF_POS);
         fix_val = ub;
      }
      /* fix column to its lower bound */
      else {
         assert((coef > 0.0 && forcing_bound == ForcingBound::UPPER) || (coef < 0.0 && forcing_bound == ForcingBound::LOWER));
         assert(lb != INF_NEG);
         fix_val = lb;
      }

      /* Notify the postsolver that this column has been fixed. */
      const double objective = presolve_data.get_objective(col);
      presolve_data.postsolver->notify_fixed_column(col, lb, ub, fix_val, objective, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM),
            presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

#ifdef PIPS_DEBUG
      PIPSdebugMessage("Fixing column %s [%g, %g] to %g", to_string(col).c_str(), lb, ub, fix_val);
#endif

      /* Fix and remove the column. */
      presolve_data.fix_column(col, fix_val, infeasible);

      if (infeasible)
         return;
   }
}

/* removes all small entries from the specified system
 *
 * While removing the reduction vectors in presolve_data get set - nnzVectors are not updated an that must be
 * done using updateNnzFromReductions if needed.
 * Transposed matrices get updated in a subroutine - so after calling this method, that matrix should
 * be in a consistent state.
 */
void StochPresolverModelCleanup::removeTinyEntriesFromSystem(SystemType system_type) {
   assert(dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().equality_jacobian)).children.size() == (size_t)nChildren);
   assert(dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian)).children.size() == (size_t)nChildren);

   assert(!presolve_data.nodeIsDummy(-1));

   /* reductions in root node */
   /* process B0 and Bl0 */
   removeTinyInnerLoop(system_type, -1, BlockType::B_MAT);
   if (presolve_data.hasLinking(system_type))
      removeTinyInnerLoop(system_type, -1, BlockType::BL_MAT);

   // go through the children
   for (int node = 0; node < nChildren; node++) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* Amat */
         removeTinyInnerLoop(system_type, node, BlockType::A_MAT);

         /* Bmat */
         removeTinyInnerLoop(system_type, node, BlockType::B_MAT);

         /* this has to be synchronized */
         /* Blmat */
         if (presolve_data.hasLinking(system_type))
            removeTinyInnerLoop(system_type, node, BlockType::BL_MAT);
      }
   }
}

/** Removes tiny entries in storage and adapts the lhs/rhs accordingly.
 * system type indicates matrix A or C, block_type indicates the block
 */
void StochPresolverModelCleanup::removeTinyInnerLoop(SystemType system_type, int node, BlockType block_type) {
   if (presolve_data.nodeIsDummy(node))
      return;

   updatePointersForCurrentNode(node, system_type);

   const SparseStorageDynamic* mat = nullptr;

   const DenseVector<double>* x_lower = nullptr;
   const DenseVector<double>* x_lower_idx = nullptr;
   const DenseVector<double>* x_upper = nullptr;
   const DenseVector<double>* x_upper_idx = nullptr;
   const DenseVector<int>* nnzRow = nullptr;

   /* set matrix */
   if (block_type == BlockType::B_MAT) {
      mat = currBmat;
      assert(currBmatTrans);
   }
   else if (block_type == BlockType::A_MAT) {
      assert(node != -1);
      mat = currAmat;
      assert(currAmatTrans);
   }
   else if (block_type == BlockType::BL_MAT) {
      mat = currBlmat;
      assert(currBlmatTrans);
   }

   /* set variables */
   x_lower = (block_type == BlockType::A_MAT || node == -1) ? currxlowParent : currxlowChild;
   x_lower_idx = (block_type == BlockType::A_MAT || node == -1) ? currIxlowParent : currIxlowChild;
   x_upper = (block_type == BlockType::A_MAT || node == -1) ? currxuppParent : currxuppChild;
   x_upper_idx = (block_type == BlockType::A_MAT || node == -1) ? currIxuppParent : currIxuppChild;

   /* set reduction vectors */

   /* set non-zero row vectors */
   nnzRow = (block_type == BlockType::BL_MAT) ? currNnzRowLink : currNnzRow;

   const bool linking_row = (block_type == BlockType::BL_MAT);
   const int node_row = linking_row ? -1 : node;
   const int node_col = (block_type == BlockType::A_MAT) ? -1 : node;
   const SparseStorageDynamic* storage = mat;

   /* for every row in row in matrix */
   for (int r = 0; r < storage->n_rows(); r++) {
      double total_sum_modifications_row = 0.0;

      int64_t start = storage->getRowPtr(r).start;
      int64_t end = storage->getRowPtr(r).end;

      /* for every nonzero column in that row */
      for (int64_t col_index = start; col_index < end; ++col_index) {
         const int col = storage->get_idx(col_index);
         const double mat_abs = std::fabs(storage->get_coef(col_index));

         /* remove all small entries */
         if (mat_abs < limit_min_mat_entry) {
            const ROW_INDEX row_INDEX(system_type, node_row, r, linking_row);
            const COL_INDEX col_INDEX(node_col, col);
            presolve_data.deleteEntryAtIndex(row_INDEX, col_INDEX, col_index, true);

            /* since the current entry got deleted we have to step back one entry */
            --col_index;
            --end;
         }
         /* remove entries where their corresponding variables have valid lower and upper bounds, that overall do not have a real influence though */
         else if (!PIPSisZero((*x_upper_idx)[col]) && !PIPSisZero((*x_lower_idx)[col])) {
            const double bux = (*x_upper)[col];
            const double blx = (*x_lower)[col];

            /* don't remove entries in rows that need to be fixed */
            if (PIPSisEQ(bux, blx))
               continue;

            const int nnz = (*nnzRow)[r];
            assert(nnz != 0);

            if (mat_abs < limit_max_matrix_entry_impact && mat_abs * (bux - blx) * nnz < limit_matrix_entry_impact_feasdist * feastol) {
               const ROW_INDEX row_INDEX(system_type, node_row, r, linking_row);
               const COL_INDEX col_INDEX(node_col, col);
               presolve_data.deleteEntryAtIndex(row_INDEX, col_INDEX, col_index);

               /* since the current entry got deleted we have to step back one entry */
               --col_index;
               --end;
            }
            /* for linking constraints this is a slight modification of criterion three that does not require communication but is only a slight
             * relaxation to criterion two
             */
            else if ((block_type == BlockType::BL_MAT && mat_abs * (bux - blx) * nnz < 1.0e-1 * feastol) ||
                     (block_type != BlockType::BL_MAT && total_sum_modifications_row + mat_abs * (bux - blx) < 1.0e-1 * feastol / 2.0)) {
               total_sum_modifications_row += mat_abs * (bux - blx);
               const ROW_INDEX row_INDEX(system_type, node_row, r, linking_row);
               const COL_INDEX col_INDEX(node_col, col);
               presolve_data.deleteEntryAtIndex(row_INDEX, col_INDEX, col_index);

               /* since the current entry got deleted we have to step back one entry */
               --col_index;
               --end;
            }
         }
         /* not removed */
      }
   }
}

/* Go through columns and fix all empty ones to the current variables lower/upper bound (depending on objective)
 * Might detect unboundedness of problem.
 */
void StochPresolverModelCleanup::fixEmptyColumns(bool& infeasible) {
   if (infeasible)
      return;

   for (int node = -1; node < nChildren; ++node) {
      if (presolve_data.nodeIsDummy(node))
         continue;

      updatePointersForCurrentNode(node, SystemType::EQUALITY_SYSTEM);

      const DenseVector<double>& g = (node == -1) ? *currgParent : *currgChild;
      const DenseVector<double>& ixupp = (node == -1) ? *currIxuppParent : *currIxuppChild;
      const DenseVector<double>& ixlow = (node == -1) ? *currIxlowParent : *currIxlowChild;
      const DenseVector<double>& xupp = (node == -1) ? *currxuppParent : *currxuppChild;
      const DenseVector<double>& xlow = (node == -1) ? *currxlowParent : *currxlowChild;
      const DenseVector<int>& nnzs_col = (node == -1) ? *currNnzColParent : *currNnzColChild;

      for (int col_index = 0; col_index < nnzs_col.length(); ++col_index) {
         const COL_INDEX col(node, col_index);

         if (presolve_data.was_removed(col)) {
            assert(nnzs_col[col_index] == 0);
            assert(PIPSisZero(ixlow[col_index]));
            assert(PIPSisZero(ixupp[col_index]));
            assert(xlow[col_index] == INF_NEG);
            assert(xupp[col_index] == INF_POS);
            assert(PIPSisZero(g[col_index]));

            continue;
         }

         if (nnzs_col[col_index] > 0)
            continue;

         PIPSdebugMessage("Removing empty column %s [%g, %g], cost %g", to_string(col).c_str(), xlow[col_index], xupp[col_index], g[col_index]);

         /* column fixation candidate */
         if (PIPSisLT(g[col_index], 0.0)) {
            PIPSdebugMessage("Column has negative objective, fixing to upper bound.");

            if (!PIPSisZero(ixupp[col_index])) {
               fix_empty_column(col, xupp[col_index]);
            }
            else {
               infeasible_message("Found empty column with non-zero objective vector and no bounds in objective direction! Unbounded!",
                     "StochPresolverModelCleanup.C", "fix_empty_columns");
               infeasible = true;
               return;
            }
         }
         else if (PIPSisLT(0.0, g[col_index])) {
            PIPSdebugMessage("Column has positive objective, fixing to lower bound.");

            if (!PIPSisZero(ixlow[col_index])) {
               fix_empty_column(col, xlow[col_index]);
            }
            else {
               infeasible_message("Found empty column with non-zero objective vector and no bounds in objective direction! Unbounded!",
                     "StochPresolverModelCleanup.C", "fix_empty_columns");
               infeasible = true;
               return;
            }
         }
         else {
            assert(PIPSisEQ(g[col_index], 0.0));
            PIPSdebugMessage("Column has no objective");

            if (!PIPSisZero(ixlow[col_index])) {
               PIPSdebugMessage("Fixing to lower bound %g", xlow[col_index]);
               fix_empty_column(col, xlow[col_index]);
            }
            else if (!PIPSisZero(ixupp[col_index])) {
               PIPSdebugMessage("Fixing to upper bound %g", xupp[col_index]);
               fix_empty_column(col, xupp[col_index]);
            }
            else {
               PIPSdebugMessage("Fixing to 0.0");
               fix_empty_column(col, 0.0);
            }
         }
      }
   }
}

void StochPresolverModelCleanup::fix_empty_column(const COL_INDEX& col, double val) {
   const double obj_value = presolve_data.get_objective(col);
   const auto [lb, ub] = presolve_data.get_bounds(col);

   assert(PIPSisLE(lb, val));
   assert(PIPSisLE(val, ub));

   presolve_data.postsolver->notifyFixedEmptyColumn(col, val, obj_value, lb, ub);

   bool infeasible;
   presolve_data.fix_column(col, val, infeasible);
   assert(!infeasible);
}

/* remove upper/lower bound of row; row cannot be an equality (as this would require a reordering) */
void StochPresolverModelCleanup::remove_redundant_side(const ROW_INDEX& row, BoundChangeType side) {
   assert(row.is_inequality());

   const auto [lhs, rhs] = presolve_data.get_bounds(row);

   assert_if_then_else(side == BoundChangeType::UPPER, rhs != INF_POS, lhs != INF_NEG);

   /* if the row is fully redundant after removing the side, remove it completely */
   if ((side == BoundChangeType::UPPER && lhs == INF_NEG) || (side == BoundChangeType::LOWER && rhs == INF_POS)) {
      remove_redundant_row(row);
      return;
   }

   presolve_data.postsolver->notifyRedundantSide(row, side, lhs, rhs);

   if (side == BoundChangeType::LOWER)
      presolve_data.change_row_rhs(row, INF_NEG, rhs);
   else
      presolve_data.change_row_rhs(row, lhs, INF_POS);
}

void StochPresolverModelCleanup::remove_redundant_row(const ROW_INDEX& row) {
   const auto [lhs, rhs] = presolve_data.get_bounds(row);

   presolve_data.postsolver->notifyRedundantRow(row, lhs != INF_NEG, rhs != INF_POS, lhs, rhs, presolve_data.getSystemMatrix(row.system_type()));

   presolve_data.remove_row(row);
}
