// #define PIPS_DEBUG

#include "StochPresolverAggregation.h"

StochPresolverAggregation::StochPresolverAggregation(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

StochPresolverAggregation::~StochPresolverAggregation() {
}

bool StochPresolverAggregation::applyPresolving() {
   size_t n_aggr = 0;

   /* Process linking variables and then local nodes. We only aggregate linking variables in the B0 node. For other rows, we expect the permutation
    * presolver to permute these to the B0 block first. */
   for (int iNode = -1; iNode < nChildren; ++iNode) {
      const size_t n_aggr_node = apply_aggregation_block(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, iNode));
      n_aggr += n_aggr_node;
   }

   /* TODO: local nodes to linking variables? Needs to communicate the changes in BL_0/DL_0. For now, we do not do this. */
   return n_aggr > 0;
}

/** For a given block, iterate all its rows and apply potential aggregations within the block. */
size_t StochPresolverAggregation::apply_aggregation_block(const BLOCK_INDEX& block) {
   size_t n_aggr = 0;
   const auto& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();
   const auto& nnzs = presolve_data.get_nnz(block);
   const auto& rhss = presolve_data.get_rhs(block);

   const auto* row_ptrs = mat.getRowPtrs();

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
      bool success, is_infeasible;
      try_aggregate_columns(block.node(), x, y, a / b, rhs / b, success, is_infeasible);

      if (is_infeasible) {
         // TODO
      }

      if (success) {
         ++n_aggr;
         continue;
      }

      /* Try to aggregate x = rhs/a - b/a y. */
      try_aggregate_columns(block.node(), y, x, b / a, rhs / a, success, is_infeasible);

      if (is_infeasible) {
         // TODO
      }

      if (success)
         ++n_aggr;
   }

   return n_aggr;
}

/** Try to aggregate jcol2 = scalar * jcol1 - constant; jcol2 is removed from the problem. */
void StochPresolverAggregation::try_aggregate_columns(
      int node, int jcol1, int jcol2, double scalar, double constant, bool& success, bool& is_infeasible) {

   success = false;
   is_infeasible = false;

   if (scalar < min_abs_scalar || max_abs_scalar < scalar)
      return;

   if (constant > max_aggr_const)
      return;

   const COL_INDEX col1_INDEX(node, jcol1);
   const COL_INDEX col2_INDEX(node, jcol2);

   success = true;
   // presolve_data.getPostsolver().notify_aggregation()
   presolve_data.aggregate_columns(col1_INDEX, col2_INDEX, scalar, constant, is_infeasible);
}