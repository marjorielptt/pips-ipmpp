// #define PIPS_DEBUG

#include "StochPresolverAggregation.h"
#include "StochPresolverDef.h"

StochPresolverAggregation::StochPresolverAggregation(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

StochPresolverAggregation::~StochPresolverAggregation() {
}

PresolveStatus StochPresolverAggregation::applyPresolving() {
   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   size_t n_aggr = 0;
   bool is_infeasible;

   /* Aggregating a column might change the max/min activity of linking rows. */
   presolve_data.getPostsolver().putLinkingRowIneqSyncEvent();

   /* Process linking variables and then local nodes. We only aggregate linking variables in the B0 node. For other rows, we expect the permutation
    * presolver to permute these to the B0 block first. */
   for (int node = -1; node < nChildren; ++node) {

      if (presolve_data.nodeIsDummy(node))
         continue;

      const BLOCK_INDEX Bi(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
      const size_t n_aggr_node = apply_aggregation_block(Bi, is_infeasible);

      if (is_infeasible)
         break;

      if (node != -1 || my_rank == 0)
         n_aggr += n_aggr_node;
   }

   if (n_aggr > 0)
      status = PresolveStatus::SUCCESS;

   PIPS_MPIgetLogicOrInPlace(is_infeasible);
   if (is_infeasible) {
      infeasible_message("Aggregation presolver found infeasibility.", "StochPresolverAggregation.C", "apply_aggregation_block");
      status = PresolveStatus::INFEASIBLE;
   }

   /* Aggregating local columns changes non-zeros and right hand sides in linking rows. */
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceObjOffset();

   /* TODO: Aggregate local nodes to linking variables? Needs to communicate the changes in BL_0/DL_0. For now, we do not do this. */
   assert(presolve_data.presolve_dataInSync());
   return status;
}

/** For a given block, iterate all its rows and apply potential aggregations within the block. */
size_t StochPresolverAggregation::apply_aggregation_block(const BLOCK_INDEX& block, bool& is_infeasible) {
   const auto& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();
   const auto& nnzs = presolve_data.get_nnz(block);
   const auto& rhss = presolve_data.get_rhs(block);
   const auto* row_ptrs = mat.getRowPtrs();
   size_t n_aggr = 0;

   is_infeasible = false;

   /* Iterate the rows of the matrix. */
   for (int irow = 0; irow < mat.n_rows(); ++irow) {
      const auto& row_ptr = row_ptrs[irow];

      /* Skip non-doubletons. */
      if (nnzs[irow] > 2)
         continue;

      const int row_beg = row_ptr.start;

      /* Skip rows that are not locally doubletons. */
      if (row_ptr.end - row_ptr.start != 2)
         continue;

      /* Found a candidate row ax + by = rhs. Extract the coefficients and right hand side. */
      const double rhs = rhss[irow];
      const double a = mat.get_coef(row_beg);
      const double b = mat.get_coef(row_beg + 1);
      const int x = mat.get_idx(row_beg);
      const int y = mat.get_idx(row_beg + 1);

      /* Try to aggregate y = rhs/b - a/b x. */
      bool success;
      try_aggregate_columns(block.row_from_block(irow), block.node(), x, y, -a / b, rhs / b, success, is_infeasible);

      if (is_infeasible) {
         return n_aggr;
      }

      if (success) {
         ++n_aggr;
         continue;
      }

      /* Try to aggregate x = rhs/a - b/a y. */
      try_aggregate_columns(block.row_from_block(irow), block.node(), y, x, -b / a, rhs / a, success, is_infeasible);

      if (is_infeasible) {
         return n_aggr;
      }

      if (success)
         ++n_aggr;
   }

   return n_aggr;
}

/** Try to aggregate jcol2 = scalar * jcol1 - constant; jcol2 is removed from the problem. */
void StochPresolverAggregation::try_aggregate_columns(
      const ROW_INDEX& aggr_row, int node, int jcol1, int jcol2, double scalar, double constant, bool& success, bool& is_infeasible) {

   success = false;
   is_infeasible = false;

   if (scalar < min_abs_scalar || max_abs_scalar < scalar)
      return;

   if (constant > max_aggr_const)
      return;

#ifdef PIPS_DEBUG
   PIPSdebugMessage("Trying %s for aggregation", to_string(aggr_row).c_str());
   presolve_data.writeRowLocalToStreamDense(std::cout, aggr_row);
#endif

   const COL_INDEX col1_INDEX(node, jcol1);
   const COL_INDEX col2_INDEX(node, jcol2);
   const auto [lb1, ub1] = presolve_data.get_bounds(col1_INDEX);
   const auto [lb2, ub2] = presolve_data.get_bounds(col2_INDEX);

   /* First, propagate the aggregation and check whether the bound changes implied by the aggregation are feasible. Update col1's bounds wrt col2. */
   double lb1_implied;
   double ub1_implied;

   if (scalar > 0.0) {
      if (lb2 == INF_NEG)
         lb1_implied = INF_NEG;
      else
         lb1_implied = (lb2 - constant) / scalar;

      if (ub2 == INF_POS)
         ub1_implied = INF_POS;
      else
         ub1_implied = (ub2 - constant) / scalar;
   }
   else {
      if (ub2 == INF_POS)
         lb1_implied = INF_NEG;
      else
         lb1_implied = (ub2 - constant) / scalar;

      if (lb2 == INF_NEG)
         ub1_implied = INF_POS;
      else
         ub1_implied = (ub2 - constant) / scalar;
   }

   PIPSdebugMessage("Implied bounds on %s: [%g, %g]", to_string(col1_INDEX).c_str(), lb1_implied, ub1_implied);

   if (lb1 < lb1_implied) {
      bool updated;

      PIPSdebugMessage("Updating lower bound of %s from %g to %g", to_string(col1_INDEX).c_str(), lb1, lb1_implied);

      presolve_data.update_bound(col1_INDEX, lb1_implied, BoundChangeType::LOWER, false, updated, is_infeasible);

      if (is_infeasible) {
         PIPSdebugMessage("Aggregation %s [%g, %g] = %g * %s [%g, %g] + %g is infeasible!", to_string(col2_INDEX).c_str(), lb2, ub2, scalar,
               to_string(col1_INDEX).c_str(), lb1, ub1, constant);
         return;
      }

      if (updated) {
         PIPSdebugMessage("Aggregation %s [%g, %g] = %g * %s [%g, %g] + %g propagated tighter lower bound on %s; new bounds [%g, %g]!",
               to_string(col2_INDEX).c_str(), lb2, ub2, scalar, to_string(col1_INDEX).c_str(), lb1, ub1, constant, to_string(col1_INDEX).c_str(),
               lb1_implied, std::min(ub1_implied, ub1));

         presolve_data.getPostsolver().notifyRowPropagatedBound(
               aggr_row, col1_INDEX, lb1, lb1_implied, false, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM));
      }
   }

   if (ub1_implied < ub1) {
      bool updated;

      PIPSdebugMessage("Updating upper bound of %s from %g to %g", to_string(col1_INDEX).c_str(), ub1_implied, ub1);

      presolve_data.update_bound(col1_INDEX, ub1_implied, BoundChangeType::UPPER, false, updated, is_infeasible);

      if (is_infeasible) {
         PIPSdebugMessage("Aggregation %s [%g, %g] = %g * %s [%g, %g] + %g is infeasible!", to_string(col2_INDEX).c_str(), lb2, ub2, scalar,
               to_string(col2_INDEX).c_str(), lb1, ub1, constant);
         return;
      }

      if (updated) {
         PIPSdebugMessage("Aggregation %s [%g, %g] = %g * %s [%g, %g] + %g propagated tighter upper bound on %s; new bounds [%g, %g]!",
               to_string(col2_INDEX).c_str(), lb2, ub2, scalar, to_string(col1_INDEX).c_str(), lb1, ub1, constant, to_string(col1_INDEX).c_str(),
               std::max(lb1, lb1_implied), ub1_implied);

         presolve_data.getPostsolver().notifyRowPropagatedBound(
               aggr_row, col1_INDEX, ub1, ub1_implied, true, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM));
      }
   }

   PIPSdebugMessage("Aggregating using row %s.", to_string(aggr_row).c_str());
   success = true;
   presolve_data.getPostsolver().notify_aggregation(aggr_row, col1_INDEX, col2_INDEX, lb2, ub2, presolve_data.get_column_objective(col2_INDEX),
         scalar, constant, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM), presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

   presolve_data.aggregate_columns(col1_INDEX, col2_INDEX, scalar, constant);

   assert(presolve_data.get_nnz(aggr_row) == 0);
   presolve_data.remove_row(aggr_row);
}