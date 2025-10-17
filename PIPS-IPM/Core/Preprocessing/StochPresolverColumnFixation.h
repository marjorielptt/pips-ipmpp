/*
 * StochPresolverColumnFixation.h
 *
 *  Created on: 15.05.2019
 *      Author: bzfkempk
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERCOLUMNFIXATION_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERCOLUMNFIXATION_H_

#include "StochPresolverBase.h"

class StochPresolverColumnFixation : public StochPresolverBase {
public:
   StochPresolverColumnFixation(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverColumnFixation() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "ColumnFixation"; }

protected:
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   void remove_fixed_column(const COL_INDEX& col, double value);

   /** limit on the possible impact a column can have on the problem */
   const double limit_fixation_max_fixing_impact;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERCOLUMNFIXATION_H_ */
