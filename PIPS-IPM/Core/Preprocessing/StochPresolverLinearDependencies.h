#pragma once

#include "StochPresolverBase.h"

class StochPresolverLinearDependencies : public StochPresolverBase {
public:

   StochPresolverLinearDependencies(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverLinearDependencies() override = default;

   PresolveStatus applyPresolving() override;

private:
};
