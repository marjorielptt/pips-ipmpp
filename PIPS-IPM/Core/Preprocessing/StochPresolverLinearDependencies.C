#include "StochPresolverLinearDependencies.h"

StochPresolverLinearDependencies::StochPresolverLinearDependencies(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

PresolveStatus StochPresolverLinearDependencies::applyPresolving() {
    PresolveStatus status = PresolveStatus::DIDNOTFIND;

    return status;
}