#pragma once

#include "StochPresolverBase.h"

#include <map>
#include <string>
#include <chrono>

class presolve_statistics
{
public:
    presolve_statistics() = default;
    void presolver_started(const StochPresolverBase* presolver);
    void presolver_finished();

    void print_statistics() const;

private:

    struct statistics
    {
        statistics() = default;
        // TODO: add changed row types? nFixedCols/nLBsUbs changed/aggregations?
        double total_time{};
        size_t ncalls{};
        long long ncols_deleted{};
        long long nrows_deleted{};
    };

    std::map<std::string, statistics> presolver_stats{};

    std::chrono::steady_clock::time_point current_presolver_start{};
    statistics current_presolver_stats;
    const StochPresolverBase* current_presolver{};
    long long current_presolver_nrows_deleted{};
    long long current_presolver_ncols_deleted{};
};
