/*
 * StochPresolver.C
 *
 *  Created on: 26.01.2018
 *      Author: bzfrehfe
 */

#include "StochPresolver.h"
#include <cassert>
#include <iostream>
#include <string>
#include <memory>
#include "DistributedProblem.hpp"
#include "DistributedTreeCallbacks.h"
#include "PIPSIPMppOptions.h"
#include "DistributedMatrix.h"
#include "Vector.hpp"
#include "StochPostsolver.h"

#include "StochPresolverBoundStrengthening.h"
#include "StochPresolverColumnFixation.h"
#include "StochPresolverDualTightening.h"
#include "StochPresolverModelCleanup.h"
#include "StochPresolverSingletonColumns.h"
#include "StochPresolverSingletonRows.h"
#include "StochPresolverParallelColumns.h"
#include "StochPresolverParallelRows.h"
#include "StochPresolverPermutation.h"

StochPresolver::StochPresolver(DistributedTree& tree_, const Problem& prob, Postsolver* postsolver = nullptr) : Presolver(prob, postsolver),
      my_rank(PIPS_MPIgetRank(MPI_COMM_WORLD)), limit_max_rounds(pipsipmpp_options::get_int_parameter("PRESOLVE_MAX_ROUNDS")),
      reset_free_variables_after_presolve(pipsipmpp_options::get_bool_parameter("PRESOLVE_RESET_FREE_VARIABLES")),
      print_problem(pipsipmpp_options::get_bool_parameter("PRESOLVE_PRINT_PROBLEM")),
      transform_inequalities_to_equalities{pipsipmpp_options::get_bool_parameter("PRESOLVE_TRANSFROM_INEQUALITIES_INTO_EQUALITIES")},
      verbosity(pipsipmpp_options::get_int_parameter("PRESOLVE_VERBOSITY")), tree(tree_), original_problem(dynamic_cast<const DistributedProblem&>(prob)),
      presolve_data(dynamic_cast<const DistributedProblem&>(original_problem), dynamic_cast<StochPostsolver*>(postsolver)) {
   const auto& sorigprob = dynamic_cast<const DistributedProblem&>(original_problem);

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_SINGLETON_ROWS"))
      presolvers.emplace_back(std::make_unique<StochPresolverSingletonRows>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_COLUMN_FIXATION"))
      presolvers.emplace_back(std::make_unique<StochPresolverColumnFixation>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_PARALLEL_ROWS"))
      presolvers.emplace_back(std::make_unique<StochPresolverParallelRows>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_PARALLEL_COLUMNS"))
      presolvers.emplace_back(std::make_unique<StochPresolverParallelColumns>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_SINGLETON_COLUMNS"))
      presolvers.emplace_back(std::make_unique<StochPresolverSingletonColumns>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_BOUND_STRENGTHENING"))
      presolvers.emplace_back(std::make_unique<StochPresolverBoundStrengthening>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_PERMUTATION"))
      presolvers.emplace_back(std::make_unique<StochPresolverPermutation>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_DUAL_TIGHTENING"))
      presolvers.emplace_back(std::make_unique<StochPresolverDualTightening>(presolve_data, original_problem));
}

TerminationStatus StochPresolver::presolve() {
   if (my_rank == 0)
      std::cout << "starting distributed presolving\n";
   presolve_data.printRowColStats();
   original_problem.print_ranges();

   assert(original_problem.isRootNodeInSync());
   assert(presolve_data.getPresProb().isRootNodeInSync());
   if (print_problem)
      original_problem.write_to_streamDense(std::cout);

   run_presolve_loop();

   if (reset_free_variables_after_presolve) {
      resetFreeVariables();
   }

   if (transform_inequalities_to_equalities) {
      if (my_rank == 0)
         std::cout << "Transforming all inequality rows to equalities + slack variable...";
      presolve_data.transfrom_ineqalities_to_equalities();
      if (my_rank == 0)
         std::cout << " done\n";
   }

   /* finalize data and switch tree to new presolved data */
   auto* finalPreDistributedQP = dynamic_cast<DistributedProblem*>(presolve_data.finalize());

   assert(&tree == finalPreDistributedQP->stochNode);

   auto& callbackTree = dynamic_cast<DistributedTreeCallbacks&>(tree);
   callbackTree.initPresolvedData(*finalPreDistributedQP);
   callbackTree.switchToPresolvedData();

   /* change original bounds and set ixlow ixupp */
//   finalPreDistributedQP->xlowerBound().setNotIndicatedEntriesToVal( -1e10, *finalPreDistributedQP->ixlow );
//   finalPreDistributedQP->xupperBound().setNotIndicatedEntriesToVal( 1e10, *finalPreDistributedQP->ixupp );
//
//   Vector<double>* ixupp_inv = finalPreDistributedQP->ixupp->clone();
//   ixupp_inv->setToZero();
//   ixupp_inv->setNotIndicatedEntriesToVal(1.0, *finalPreDistributedQP->ixupp);
//
//   Vector<double>* ixlow_inv = finalPreDistributedQP->ixlow->clone();
//   ixlow_inv->setToZero();
//   ixlow_inv->setNotIndicatedEntriesToVal(1.0, *finalPreDistributedQP->ixlow);
//
//   finalPreDistributedQP->ixlow->setToConstant(1);
//   finalPreDistributedQP->ixupp->setToConstant(1);

   assert(finalPreDistributedQP);
   assert(finalPreDistributedQP->isRootNodeInSync());

   if (print_problem)
      finalPreDistributedQP->write_to_streamDense(std::cout);

   if (my_rank == 0)
      std::cout << "finished distributed presolving\n";
   presolve_data.printRowColStats();
   finalPreDistributedQP->print_ranges();

   return TerminationStatus::SUCCESSFUL_TERMINATION;
}

Problem* StochPresolver::get_presolved_problem() {
   return dynamic_cast<DistributedProblem*>(presolve_data.getPresProbPtr());
}

void StochPresolver::resetFreeVariables() {
   if (my_rank == 0)
      std::cout << "Resetting bounds found in bound strengthening\n";

   const auto& sorigprob = dynamic_cast<const DistributedProblem&>(original_problem);

   presolve_data.resetOriginallyFreeVarsBounds(sorigprob);
}

void StochPresolver::run_presolve_loop() {
   /* initialize model clean up (necessary presolver) */
   StochPresolverModelCleanup presolverCleanup(presolve_data, original_problem);

   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- Before Presolving:\n";
   presolverCleanup.countRowsCols();

   // some while iterating over the list over and over until either every presolver says I'm done or some iterlimit is reached?
  apply_presolving(dynamic_cast<StochPresolverBase*>(&presolverCleanup));

   for (int i = 0; i < limit_max_rounds; ++i) {
      bool success = false;
      for (auto & presolver : presolvers) {
         bool presolver_success = apply_presolving(presolver.get());
         success = success || presolver_success;
      }

      apply_presolving(dynamic_cast<StochPresolverBase*>(&presolverCleanup));
   }

   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After Presolving:\n";
   presolverCleanup.countRowsCols();
   if (my_rank == 0)
      std::cout << "Objective offset: " << presolve_data.getObjOffset() << "\n";
   assert(presolve_data.getPresProb().isRootNodeInSync());
}

bool StochPresolver::apply_presolving(StochPresolverBase* presolver) {
   int num_fixed_cols_loc = 0;
   int num_aggr_cols_loc = 0;
   int num_chg_bounds_loc = 0;
   int num_rows_removed_loc = 0;
   int num_rows_tightened_loc = 0;

   presolver->applyPresolving(num_fixed_cols_loc, num_aggr_cols_loc, num_chg_bounds_loc,
      num_rows_removed_loc, num_rows_tightened_loc);

   return update_presolve_statistics(num_fixed_cols_loc, num_aggr_cols_loc, num_chg_bounds_loc, num_rows_removed_loc, num_rows_tightened_loc);
}

bool StochPresolver::update_presolve_statistics(int new_fixed_cols, int new_aggr_cols, int new_chg_bounds,
   int new_rows_removed, int new_rows_tightened) {
   num_fixed_cols += new_fixed_cols;
   num_aggr_cols += new_aggr_cols;
   num_chg_bounds += new_chg_bounds;
   num_rows_removed += new_rows_removed;
   num_rows_tightened += new_rows_tightened;

   /* if there has been any update, then we return true */
   return (new_fixed_cols || new_aggr_cols || new_chg_bounds || new_rows_removed || new_rows_tightened);
}
