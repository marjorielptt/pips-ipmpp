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

#include <queue>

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

   /* Queue of rows that are marked for propagation. */
   std::queue<ROW_INDEX> rows_for_global_propagation;
   std::queue<ROW_INDEX> rows_for_local_propagation;

   /* For linking rows (which appear in local and global queues), whether the row has been put into the other queue. */
   std::vector<int> in_other_queue;
   /* Marker used for marking whether a row is in the other queue (gets incremented when we switch both queues). */
   int in_other_queue_marker{};

   void mark_row_in_other_queue(int irow) {
      assert(0 <= irow && irow < static_cast<int>(in_other_queue.size()));
      in_other_queue[irow] = in_other_queue_marker;
   }

   bool is_row_in_other_queue(int irow) const {
      assert(0 <= irow && irow < static_cast<int>(in_other_queue.size()));
      return in_other_queue[irow] == in_other_queue_marker;
   }

   void swap_queues() { ++in_other_queue_marker; }

   /** Adjust linking variable and linking constraint arrays after the amount of linking variables/constraints changed. */
   void resize_arrays();
   void resetArrays();
   void communicateLinkingVarBounds(bool& infeasible);

   /** Collect all rows currently marked for propagation. */
   void collect_rows_marked_for_propagation();

   /** Propagate the given row in the given block matrix. */
   void propagate_row_in_block(int row, int propagation_status, const BLOCK_INDEX& block, bool& infeasible, std::queue<ROW_INDEX>& queue);

   /** Propagate the given row's global part, so only its B/D0 and Bl/Dl0 matrices. */
   void propagate_global_row(const ROW_INDEX& row, bool& infeasible);

   /** Propagate the given row's local part, so either the full [A/Ci B/Di] or its local linking parts B/Dli. */
   void propagate_row_local(const ROW_INDEX& row, bool& infeasible);

   void rowPropagatedBounds(const ROW_INDEX& row, const COL_INDEX& col, double ubx, double lbx, bool& infeasible, std::queue<ROW_INDEX>& queue);
   void syncLinkingRowsStore();
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBOUNDSTRENGTHENING_H_ */
