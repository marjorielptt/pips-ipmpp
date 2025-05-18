// #define PIPS_DEBUG

#include "StochPresolverAggregation.h"

StochPresolverAggregation::StochPresolverAggregation(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

StochPresolverAggregation::~StochPresolverAggregation() {
}

bool StochPresolverAggregation::applyPresolving() {
    return false;
}