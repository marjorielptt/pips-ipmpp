/*
 * StochPresolver.h
 *
 *  Created on: 26.01.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVER_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVER_H_

#include "Presolver.hpp"
#include "PresolveData.h"
#include "StochPresolverBase.h"

#include "../InteriorPointMethod/TerminationStatus.hpp"
#include <vector>
#include <memory>

class DistributedTree;

class StochPresolverBase;

/**  * @defgroup QpPreprocess
 *
 * QP presolver
 * @{
 */

/**
 * Derived class for QP presolvers.
 */
class StochPresolver : public Presolver {
private:
   const int my_rank{-1};
   /** limit for max rounds to apply all presolvers */
   const int limit_max_rounds{-1};
   /** required row/column reductions as a fraction of rows/columns to start another presolving round */
   const double new_round_frac_required{0.0};
   /** should free variables' bounds be reset after presolve (given the row implying these bounds was not removed */
   const bool reset_free_variables_after_presolve{false};
   /** should the problem be written to std::cout before and after presolve */
   const bool print_problem{false};
   /** should all inequalites be transformed into equalites + respecitve slack variables - will add on slack variable per inequality */
   const bool transform_inequalities_to_equalities{false};

   const int verbosity{-1};

   /* tree belonging to origData and presolve_data */
   DistributedTree& tree;
   const DistributedProblem& original_problem;

   PresolveData presolve_data;

   std::vector<std::unique_ptr<StochPresolverBase>> presolvers;

   void run_presolve_loop();
   void resetFreeVariables();
   void write_presolved_problem_to_file(const DistributedProblem& prob) const;

public:
   StochPresolver(DistributedTree& tree, const Problem& prob, Postsolver* postsolver);
   ~StochPresolver() override = default;

   TerminationStatus presolve() override;
   Problem* get_presolved_problem() override;

private:
   void assert_matching_statistics(const DistributedProblem& presolved_prob) const;

   /** Print the header for the round statistics. */
   void print_statistics_header() const;

   /** Print the presolve statistics of this presolving round. */
   void print_round_statistics(int round, double seconds) const;

   /** Print the statistics of all presolvers into a table. */
   void print_final_statistics(
         const StochPresolverBase& presol_cleanup, const StochPresolverBase& presol_perm, const StochPresolverBase& presol_lindep) const;

   /** Returns whether a new presolving round should be started and increases n_rounds by 1. */
   bool if_new_round(int& n_rounds, PresolveStatus status, const PresolveStatistics& presolve_statistics_last_round,
         const PresolveStatistics& presolve_statistics);

   /* updates the presolve status based on the local status from a presolve rule */
   void update_presolve_status(PresolveStatus loc_status);

   PresolveStatus status;
};

//@}

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVER_H_ */
