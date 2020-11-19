/*
 * StochPresolverDualFixing.h
 *
 *  Created on: 02.05.2018
 *      Author: bzfkempk
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERDUALFIXING_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERDUALFIXING_H_

#include "StochPresolverBase.h"

class StochPresolverDualFixing : public StochPresolverBase
{
   public:
      StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& origProb);

      virtual ~StochPresolverDualFixing() = default;

      // check for dual fixing in all columns
      bool applyPresolving() override;

   private:
      int fixed_columns{};


      int applyDualFixingNode(int node);

      int applyDualFixingRoot();
      int applyDualFixingNonRoot(int node);

      void checkEqualitiesEmpty( int node, BlockType block_type, std::vector<int>& fixing_candidates );
      void checkInequalitiesForDualFixing( int node, BlockType block_type, std::vector<int>& fixing_candidates );
      int dualFixColumns( int node, std::vector<int>& fixing_candidates );
};


#endif /* PIPS_IPM_CORE_STOCHPRESOLVERDUALFIXING_H */
