/* Aggregation presolver.
 *
 *
 * Implements simple aggregations ax + b = y
 *
 * For any row
 *   a_ij x_j + a_ik x_k = c_i
 * l_j <= x_j <= u_j, l_k <= x_k <= u_k
 *
 * try to aggregate
 *   x_j = c_i / a_ij - a_ik / a_ij x_k
 * and tighten the bounds of x_k to
 *   l_j <= c_i / a_ij - a_ik / a_ij x_k <= u_j
 *
 * The aggregation might fail if
 *  - a_ik / a_ij > max_abs_scalar
 *  - a_ik / a_ij < min_abs_scalar
 *  - c_i / a_ij > max_aggr_const
 *
 * TODO: relative tolerance? E.g. depending on the min/max of the column?
 *
 * In that case, also try to aggregate
 *   x_k = c_i / a_ik - a_ij / a_ik x_j
 *
 * For aggregation, we always allow aggregations within a column block.
 * TODO: also allow aggregations from local columns to linking columns.
 * TODO: consider implicit equalities for aggregations as well (rows which are the only up-/down-lock of a column).
 */

#ifndef PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERAGGREGATION_H_
#define PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERAGGREGATION_H_

#include "StochPresolverBase.h"

class StochPresolverAggregation : public StochPresolverBase {
public:
   StochPresolverAggregation(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverAggregation() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "Aggregation"; }

protected:
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   /** For a given block, iterate all its rows and apply potential aggregations within the block. */
   void apply_aggregation_block(const BLOCK_INDEX& block, bool& is_infeasible);

   /** Try to aggregate jcol2 = scalar * jcol1 - constant; jcol2 is removed from the problem. */
   void try_aggregate_columns(
         const ROW_INDEX& aggr_row, int node, int jcol1, int jcol2, double scalar, double constant, bool& success, bool& is_infeasible);

   const double max_abs_scalar = 10000.0;
   const double min_abs_scalar = 1e-5;

   const double max_aggr_const = 10000.0;
};

#endif /* PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERAGGREGATION_H_ */
