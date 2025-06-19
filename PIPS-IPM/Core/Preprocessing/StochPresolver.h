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
   bool apply_presolving(StochPresolverBase* presolver);

   bool update_presolve_statistics(int new_fixed_cols, int new_aggr_cols, int new_chg_bounds,
      int new_rows_removed, int new_rows_tightened);
   int num_fixed_cols;
   int num_aggr_cols;
   int num_chg_bounds;
   int num_rows_removed;
   int num_rows_tightened;
};

//@}

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVER_H_ */
