/*
 * StochPresolverColumnFixation.h
 *
 *  Created on: 15.05.2019
 *      Author: bzfkempk
 */
#include "StochPresolverBase.h"
#include "StochPresolverColumnFixation.h"

#include "pipsdef.h"
#include "PIPSIPMppOptions.h"
#include <cmath>

StochPresolverColumnFixation::StochPresolverColumnFixation(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb, "ColumnFixation"),
      limit_fixation_max_fixing_impact(pipsipmpp_options::get_double_parameter("PRESOLVE_COLUMN_FIXATION_MAX_FIXING_IMPACT")) {
}

/* scan through columns and fix those that have tight bounds */
void StochPresolverColumnFixation::run(bool& is_infeasible, bool& is_unbounded) {
   presolve_data.postsolver->putLinkingRowIneqSyncEvent();

   /* remove fixed columns from system */
   updatePointersForCurrentNode(-1, SystemType::EQUALITY_SYSTEM);

   /* linking variables */
   for (int col = 0; col < currgParent->length(); ++col) {
      const COL_INDEX col_index = COL_INDEX(-1, col);

      if (presolve_data.was_removed(col_index))
         continue;

      // TODO : make criterion numerically more stable
      // if the column is fixed to a value I want abs(xlow - xupp) to be low enough such that
      // in the whole column for each aij != 0 abs(xlow - xupp) * abs(aij) < epsilon <= feastol
      // this way we ensure that even if the fixing is not quite accurate the column stays valid
      // TODO : include also objective coefficient into this criterion ? - so that fixing the column somehow inaccurately will not majorly impact the
      // objective value
      double absmax_row = 1.0;

      if (!PIPSisZero((*currIxlowParent)[col]) && !PIPSisZero((*currIxuppParent)[col])) {

         assert(PIPSisLE(0.0, (*currxuppParent)[col] - (*currxlowParent)[col]));

         if (PIPSisLT(fabs((*currxuppParent)[col] - (*currxlowParent)[col]) * absmax_row, limit_fixation_max_fixing_impact)) {
            // verify if one of the bounds is integer:
            double intpart = 0.0;
            double value = 0.0;
            if (std::modf((*currxlowParent)[col], &intpart) == 0.0)
               value = (*currxlowParent)[col];
            else if (std::modf((*currxuppParent)[col], &intpart) == 0.0)
               value = (*currxuppParent)[col];
            else // set the variable to the arithmetic mean:
               value = ((*currxlowParent)[col] + (*currxuppParent)[col]) / 2.0;

            remove_fixed_column(col_index, value);
         }
      }
   }

   /* child nodes */
   for (int node = 0; node < nChildren; ++node) {
      if (presolve_data.nodeIsDummy(node))
         continue;

      updatePointersForCurrentNode(node, SystemType::EQUALITY_SYSTEM);

      /* linking variables */
      for (int col = 0; col < currgChild->length(); ++col) {
         // TODO : make criterion numerically more stable
         // if the column is fixed to a value I want abs(xlow - xupp) to be low enough such that
         // in the whole column for each aij != 0 abs(xlow - xupp) * abs(aij) < epsilon <= feastol
         // this way we ensure that even if the fixing is not quite accurate the column stays valid
         // TODO : include also objective coefficient into this criterion ?
         double absmax_row = 1.0;

         if (!PIPSisZero((*currIxlowChild)[col]) && !PIPSisZero((*currIxuppChild)[col])) {
            assert(PIPSisLE(0.0, (*currxuppChild)[col] - (*currxlowChild)[col]));

            if (PIPSisLT(((*currxuppChild)[col] - (*currxlowChild)[col]) * absmax_row, limit_fixation_max_fixing_impact)) {
               // verify if one of the bounds is integer:
               double intpart = 0.0;
               double value = 0.0;
               if (std::modf((*currxlowChild)[col], &intpart) == 0.0)
                  value = (*currxlowChild)[col];
               else if (std::modf((*currxuppChild)[col], &intpart) == 0.0)
                  value = (*currxuppChild)[col];
               else // set the variable to the arithmetic mean:
                  value = ((*currxlowChild)[col] + (*currxuppChild)[col]) / 2.0;
               remove_fixed_column(COL_INDEX(node, col), value);
            }
         }
      }
   }

   /* communicate the local changes */
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceObjOffset();
}

void StochPresolverColumnFixation::remove_fixed_column(const COL_INDEX& col, double value) {
   const double obj_coeff = presolve_data.get_objective(col);
   const auto [lb, ub] = presolve_data.get_bounds(col);
   bool is_infeasible;

   presolve_data.postsolver->notify_fixed_column(col, lb, ub, value, obj_coeff, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM),
         presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

   presolve_data.fix_column(col, value, is_infeasible);
   assert(!is_infeasible);
}
