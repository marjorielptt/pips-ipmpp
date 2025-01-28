#include "PresolveStatistics.h"
#include "PresolveData.h"
#include "pipsdef.h"

#include <iostream>

void presolve_statistics::presolver_started(const StochPresolverBase* presolver)
{
    assert(!current_presolver);
    assert(presolver->synced());

    current_presolver = presolver;

    presolver_stats[presolver->name()];
    current_presolver_start = std::chrono::steady_clock::now();
    auto [nrows_deleted, ncols_deleted] = presolver->n_deleted();
    current_presolver_nrows_deleted = nrows_deleted;
    current_presolver_ncols_deleted = ncols_deleted;
}

/** method to execute before a presolving step to collect statistics (done automatically) */
void presolve_statistics::presolver_finished()
{
    assert(current_presolver->synced());

    const double elapsed_seconds = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - current_presolver_start).count() / 1000.0;

    const auto [nrows_deleted, ncols_deleted] = current_presolver->n_deleted();

    auto& stats = presolver_stats[current_presolver->name()];

    stats.total_time += elapsed_seconds;
    ++stats.ncalls;
    stats.nrows_deleted += nrows_deleted - current_presolver_nrows_deleted;
    stats.ncols_deleted += ncols_deleted - current_presolver_ncols_deleted;

    current_presolver = nullptr;
}

void presolve_statistics::print_statistics() const
{
    if (PIPS_MPIgetRank() == 0)
        printf("\n%-12s : %8s %9s %9s %9s\n", "Presolver", "Time [s]", "#calls", "#col del", "#row del");

    for (const auto& stats : presolver_stats)
    {
        long long ncols_deleted = stats.second.ncols_deleted;
        long long nrows_deleted = stats.second.nrows_deleted;

        PIPS_MPIgetSumInPlace(ncols_deleted);
        PIPS_MPIgetSumInPlace(nrows_deleted);

        if (PIPS_MPIgetRank() == 0)
            printf("  %-10s : %8.2f %9ld %9lld %9lld\n", stats.first.c_str(), stats.second.total_time, stats.second.ncalls, ncols_deleted, nrows_deleted);
    }
    if (PIPS_MPIgetRank() == 0)
        printf("\n");
}
