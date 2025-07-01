/*
 * StochPresolverBoundStrengthening.h
 *
 *  Created on: 28.05.2018
 *      Author: bzfuslus
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBOUNDSTRENGTHENING_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBOUNDSTRENGTHENING_H_

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"

class StochPresolverBoundStrengthening : public StochPresolverBase {
public:
   StochPresolverBoundStrengthening(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverBoundStrengthening() override = default;

   PresolveStatus applyPresolving() override;

private:
   /** limit for rounds of bound strengthening per call of presolver */
   const int limit_iter;
   /** min entry to devide by in order to derive a bound */
   const double limit_entry;
   /** max activity to be devided */
   const double limit_partial_activity;
   /** max bounds proposed from bounds strengthening presolver */
   const double limit_bounds;

   const double limit_max_bound_accepted;


   long long tightenings;

   bool local_bound_tightenings;
   const unsigned int n_linking_vars;
   const unsigned int n_eq_linking_rows;
   const unsigned int n_ineq_linking_rows;

   /// vectors for syncing linking variable tightenings
   std::vector<double> ub_linking_var;
   std::vector<double> lb_linking_var;
   std::vector<ROW_INDEX> rows_ub;
   std::vector<ROW_INDEX> rows_lb;

   std::vector<bool> used_linking_eq_row;
   std::vector<bool> used_linking_ineq_row;

   std::vector<int> store_linking_row_A;
   std::vector<int> store_linking_row_C;

   bool linking_row_propagation_needed;

   void resetArrays();
   void communicateLinkingVarBounds(PIPS_Bool& infeasible);

   bool strengthenBoundsInNode(SystemType system_type, int node, PIPS_Bool& infeasible);
   bool strengthenBoundsInBlock(SystemType system_type, BlockType block_type, int node, PIPS_Bool& infeasible);
   bool strengthenBoundsInBlock(const BLOCK_INDEX& block, PIPS_Bool& infeasible);

   bool rowPropagatedBounds(const ROW_INDEX& row, const COL_INDEX& col, double ubx, double lbx, PIPS_Bool& infeasible);
   void syncLinkingRowsStore();
};


#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBOUNDSTRENGTHENING_H_ */
