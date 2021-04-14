/*
 * StochPresolverDualFixing.h
 *
 *  Created on: 02.05.2018
 *      Author: bzfkempk
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERDUALFIXING_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERDUALFIXING_H_

#include "StochPresolverBase.h"

enum class FIXING_DIRECTION{ DUAL_FIXING_NOT_SET = -1, CANNOT_DUAL_FIX = 0, DUAL_FIX_DOWN = 1, DUAL_FIX_UP = 2 };


class StochPresolverDualFixing : public StochPresolverBase
{
   public:
      StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& origProb);

      ~StochPresolverDualFixing() override = default;

      // check for dual fixing in all columns
      bool applyPresolving() override;

   private:
      int fixed_columns{};

      int applyDualFixingNode(int node);

      int applyDualFixingRoot();
      int applyDualFixingChild(int child);

   void checkEqualitiesEmpty(int node, BlockType block_type, std::vector<int>& lower_blocking,
      std::vector<int>& upper_blocking, std::vector<bool>& equalities_empty);
   void checkInequalitiesUpperLowerBlocking(int node, BlockType block_type, std::vector<int>& lower_blocking,
      std::vector<int>& upper_blocking );
   void checkDualBoundTightening(int node, BlockType block_type, std::vector<double>& dual_lower_bounds,
      std::vector<double>& dual_upper_bounds, const std::vector<bool>& equalities_empty);

   int dualFixColumns(int node, const std::vector<int>& lower_blocking, const std::vector<int>& upper_blocking);
};


#endif /* PIPS_IPM_CORE_STOCHPRESOLVERDUALFIXING_H */
