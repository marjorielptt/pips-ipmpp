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

protected:
   /** Execution method of the presolver. The presolver needs to make sure that infeasible and unbounded are synchronised between all MPI processes.
    */
   void run(bool& infeasible, bool& unbounded) override;

private:
   /** limit for rounds of bound strengthening per call of presolver */
   const int limit_iter;
   /** min entry to devide by in order to derive a bound */
   const double limit_entry;
   /** max activity to be divided */
   const double limit_partial_activity;
   /** max bounds proposed from bounds strengthening presolver */
   const double limit_bounds;

   const double limit_max_bound_accepted;

   bool local_bound_tightenings;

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

   /** Adjust linking variable and linking constraint arrays after the amount of linking variables/constraints changed. */
   void resize_arrays();
   void resetArrays();
   void communicateLinkingVarBounds(bool& infeasible);

   bool strengthenBoundsInNode(SystemType system_type, int node, bool& infeasible);
   bool strengthenBoundsInBlock(SystemType system_type, BlockType block_type, int node, bool& infeasible);
   bool strengthenBoundsInBlock(const BLOCK_INDEX& block, bool& infeasible);

   bool rowPropagatedBounds(const ROW_INDEX& row, const COL_INDEX& col, double ubx, double lbx, bool& infeasible);
   void syncLinkingRowsStore();
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBOUNDSTRENGTHENING_H_ */
