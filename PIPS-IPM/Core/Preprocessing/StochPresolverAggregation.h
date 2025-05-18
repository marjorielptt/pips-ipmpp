/* Aggregation presolver.
 *
 *
 * Implements simple aggregations ax + b = y
 *
 */

#ifndef PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERAGGREGATION_H_
#define PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERAGGREGATION_H_

#include "StochPresolverBase.h"

class StochPresolverAggregation : public StochPresolverBase {
public:

   StochPresolverAggregation(PresolveData& presolve_data, const DistributedProblem& origProb);

   virtual ~StochPresolverAggregation();

   bool applyPresolving() override;

private:
    /* TODO: limits on coefficients to be used for aggregations. */
};


#endif /* PIPS_IPM_CORE_PREPROCESSING_STOCHPRESOLVERAGGREGATION_H_ */
