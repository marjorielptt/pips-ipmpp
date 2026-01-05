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

#include "Timer.h"
#include "DistributedProblem.hpp"
#include "DistributedTreeCallbacks.h"
#include "PIPSIPMppOptions.h"
#include "DistributedMatrix.h"
#include "StochPresolverBase.h"
#include "Vector.hpp"
#include "StochPostsolver.h"

#include "StochPresolverAggregation.h"
#include "StochPresolverBoundStrengthening.h"
#include "StochPresolverColumnFixation.h"
#include "StochPresolverDualTightening.h"
#include "StochPresolverLinearDependencies.h"
#include "StochPresolverModelCleanup.h"
#include "StochPresolverSingletonColumns.h"
#include "StochPresolverSingletonRows.h"
#include "StochPresolverParallelColumns.h"
#include "StochPresolverParallelRows.h"
#include "StochPresolverPermutation.h"

StochPresolver::StochPresolver(DistributedTree& tree_, const Problem& prob, Postsolver* postsolver = nullptr)
    : Presolver(prob, postsolver), my_rank(PIPS_MPIgetRank(MPI_COMM_WORLD)),
      limit_max_rounds(pipsipmpp_options::get_int_parameter("PRESOLVE_MAX_ROUNDS")),
      new_round_frac_required(pipsipmpp_options::get_double_parameter("PRESOLVE_ABORTFRAC")),
      reset_free_variables_after_presolve(pipsipmpp_options::get_bool_parameter("PRESOLVE_RESET_FREE_VARIABLES")),
      print_problem(pipsipmpp_options::get_bool_parameter("PRESOLVE_PRINT_PROBLEM")),
      transform_inequalities_to_equalities{pipsipmpp_options::get_bool_parameter("PRESOLVE_TRANSFROM_INEQUALITIES_INTO_EQUALITIES")},
      verbosity(pipsipmpp_options::get_int_parameter("PRESOLVE_VERBOSITY")), tree(tree_),
      original_problem(dynamic_cast<const DistributedProblem&>(prob)),
      presolve_data(dynamic_cast<const DistributedProblem&>(original_problem), dynamic_cast<StochPostsolver*>(postsolver)),
      status(PresolveStatus::DIDNOTRUN) {
   const auto& sorigprob = dynamic_cast<const DistributedProblem&>(original_problem);

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_SINGLETON_ROWS"))
      presolvers.emplace_back(std::make_unique<StochPresolverSingletonRows>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_PARALLEL_ROWS"))
      presolvers.emplace_back(std::make_unique<StochPresolverParallelRows>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_PARALLEL_COLUMNS"))
      presolvers.emplace_back(std::make_unique<StochPresolverParallelColumns>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_SINGLETON_COLUMNS"))
      presolvers.emplace_back(std::make_unique<StochPresolverSingletonColumns>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_BOUND_STRENGTHENING"))
      presolvers.emplace_back(std::make_unique<StochPresolverBoundStrengthening>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_DUAL_TIGHTENING"))
      presolvers.emplace_back(std::make_unique<StochPresolverDualTightening>(presolve_data, original_problem));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_AGGREGATION"))
      presolvers.emplace_back(std::make_unique<StochPresolverAggregation>(presolve_data, sorigprob));

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE_COLUMN_FIXATION"))
      presolvers.emplace_back(std::make_unique<StochPresolverColumnFixation>(presolve_data, sorigprob));
}

/** Assert that the difference in rows and columns of the presolved problem, matches the presolve statistics. */
void StochPresolver::assert_matching_statistics(const DistributedProblem& presolved_prob) const {
#ifndef NDEBUG
   const auto statistics = presolve_data.get_statistics();

   const auto [m_eq_before, n_eq_before] = dynamic_cast<const DistributedMatrix&>(*original_problem.equality_jacobian).n_rows_columns_global();
   const auto [m_ineq_before, n_ineq_before] = dynamic_cast<const DistributedMatrix&>(*original_problem.inequality_jacobian).n_rows_columns_global();
   assert(n_eq_before == n_ineq_before);

   const auto [m_eq_after, n_eq_after] = dynamic_cast<const DistributedMatrix&>(*presolved_prob.equality_jacobian).n_rows_columns_global();
   const auto [m_ineq_after, n_ineq_after] = dynamic_cast<const DistributedMatrix&>(*presolved_prob.inequality_jacobian).n_rows_columns_global();
   assert(n_eq_after == n_ineq_after);

   assert(m_eq_before + m_ineq_before == m_eq_after + m_ineq_after + statistics.num_rows_removed - statistics.num_rows_added);
   assert(n_eq_before == n_eq_after + statistics.num_cols_fixed - statistics.num_cols_added);
#endif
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

   /* running the presolve loop. The status of the presolve is set during the execution of the loop */
   run_presolve_loop();

   if (status == PresolveStatus::INFEASIBLE) {
      if (my_rank == 0) {
         std::cout << "presolve detected infeasibility\n";
         std::cout << "finished distributed presolving\n";
      }

      return TerminationStatus::INFEASIBLE;
   }
   else if (status == PresolveStatus::UNBOUNDED) {
      if (my_rank == 0) {
         std::cout << "presolve detected unboundedness\n";
         std::cout << "finished distributed presolving\n";
      }

      return TerminationStatus::UNBOUNDED;
   }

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

   assert_matching_statistics(*finalPreDistributedQP);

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

/** Returns whether a new presolving round should be started and increases n_rounds by 1. */
bool StochPresolver::if_new_round(
      int& n_rounds, PresolveStatus status, const PresolveStatistics& presolve_statistics_last_round, const PresolveStatistics& presolve_statistics) {
   assert(n_rounds >= 0);
   /* Problem is infeasible/unbounded, stop presolve. */
   if (status == PresolveStatus::INFEASIBLE || status == PresolveStatus::UNBOUNDED)
      return false;

   /* We have exceeded our allocated presolving rounds. */
   if (n_rounds >= limit_max_rounds)
      return false;

   ++n_rounds;

   /* Skip reductions check for the first round. */
   if (n_rounds == 1)
      return true;

   /* Evalute number of changed rows/columns. */
   long long diff_cols_added = presolve_statistics.num_cols_added - presolve_statistics_last_round.num_cols_added;
   long long diff_cols_fixed = presolve_statistics.num_cols_fixed - presolve_statistics_last_round.num_cols_fixed;
   /* We don't count bound changes for new round determination as these are a) bounds being extremely tight is not as important for IPMs and b) bound
    * tightening is expensive. */
   long long diff_rows_added = presolve_statistics.num_rows_added - presolve_statistics_last_round.num_rows_added;
   long long diff_rows_removed = presolve_statistics.num_rows_removed - presolve_statistics_last_round.num_rows_removed;
   long long diff_rows_rhs_changed = presolve_statistics.num_rows_rhs_changed - presolve_statistics_last_round.num_rows_rhs_changed;

   assert(diff_cols_added >= 0);
   assert(diff_cols_fixed >= 0);
   assert(diff_rows_added >= 0);
   assert(diff_rows_removed >= 0);
   assert(diff_rows_rhs_changed >= 0);

   const long long n_col_changes = diff_cols_added + diff_cols_fixed;
   if (n_col_changes > original_problem.nx * new_round_frac_required)
      return true;

   const long long n_row_changes = diff_rows_added + diff_rows_removed + diff_rows_rhs_changed;
   if (n_row_changes > (original_problem.my + original_problem.mz) * new_round_frac_required)
      return true;

   return false;
}

void StochPresolver::run_presolve_loop() {
   status = PresolveStatus::DIDNOTFIND;
   PresolveStatus loc_status;
   LocalTimer timer;
   int n_rounds = 0;

   /* initialize model clean up (necessary presolver) */
   StochPresolverModelCleanup presolverCleanup(presolve_data, original_problem);
   StochPresolverLinearDependencies presolver_lindep(presolve_data, original_problem);
   StochPresolverPermutation presolver_permutation(presolve_data, original_problem);

   const bool run_permutation = pipsipmpp_options::get_bool_parameter("PRESOLVE_PERMUTATION");

   if (my_rank == 0 && verbosity > 1)
      std::cout << "\n--- Before Presolving:\n";
   presolverCleanup.countRowsCols();

   // printing statistics changes the formatting flags of std::cout, without restoring it
   // so we store the current state and restore it after each call to a print function
   std::ios coutstate(nullptr);
   coutstate.copyfmt(std::cout);

   print_statistics_header();
   std::cout.copyfmt(coutstate);

   status = presolverCleanup.apply_presolver();
   PresolveStatistics presolve_statistics_last_round;

   while (if_new_round(n_rounds, status, presolve_statistics_last_round, presolve_data.get_statistics())) {
      presolve_statistics_last_round = presolve_data.get_statistics();
      print_round_statistics(n_rounds, timer.elapsed());

      for (auto& presolver : presolvers) {
         loc_status = presolver->apply_presolver();
         update_presolve_status(loc_status);

         if (status == PresolveStatus::INFEASIBLE || status == PresolveStatus::UNBOUNDED)
            break;
      }

      if (status != PresolveStatus::INFEASIBLE && status != PresolveStatus::UNBOUNDED && run_permutation) {
         loc_status = presolver_permutation.apply_presolver();
         update_presolve_status(loc_status);
      }

      if (status != PresolveStatus::INFEASIBLE && status != PresolveStatus::UNBOUNDED) {
         loc_status = presolverCleanup.apply_presolver();
         update_presolve_status(loc_status);
      }
   }

   /* Run the linear dependency presolver at the very end. */
   if (status != PresolveStatus::INFEASIBLE && status != PresolveStatus::UNBOUNDED &&
         pipsipmpp_options::get_bool_parameter("PRESOLVE_LINEAR_DEPENDENCIES") && limit_max_rounds > 0) {

      /* Run the child nodes (see comment for StochPresolverLinearDependencies::apply_presolver()). */
      loc_status = presolver_lindep.apply_presolver();
      update_presolve_status(loc_status);

      /* Run the permutation presolver to move linearly dependent rows from the child nodes to the root node. */
      if (status != PresolveStatus::INFEASIBLE && status != PresolveStatus::UNBOUNDED && run_permutation) {
         loc_status = presolver_permutation.apply_presolver();
         update_presolve_status(loc_status);
      }

      if (status != PresolveStatus::INFEASIBLE && status != PresolveStatus::UNBOUNDED) {
         /* Run the root node (see comment for StochPresolverLinearDependencies::apply_presolver()). */
         loc_status = presolver_lindep.apply_presolver();
         update_presolve_status(loc_status);
      }
   }

   print_round_statistics(n_rounds, timer.elapsed());
   if (my_rank == 0)
      std::cout << "Objective offset: " << presolve_data.getObjOffset() << "\n";
   std::cout.copyfmt(coutstate);

   print_final_statistics(presolverCleanup, presolver_permutation, presolver_lindep);

   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After Presolving:\n";
   presolverCleanup.countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "\n";
   std::cout.copyfmt(coutstate);
}

/* updates the presolve status based on the local status from a presolve rule */
void StochPresolver::update_presolve_status(PresolveStatus loc_status) {
   if (loc_status == PresolveStatus::SUCCESS || loc_status == PresolveStatus::INFEASIBLE || loc_status == PresolveStatus::UNBOUNDED)
      status = loc_status;
}

void StochPresolver::print_statistics_header() const {
   if (my_rank == 0) {
      std::cout << "\n  " << std::left << std::setw(19) << "Round" << std::right << std::setw(10) << "Time";
      presolve_data.get_statistics().print_statistics_header(std::cout);
      std::cout << "\n";
   }
}

/** Print the presolve statistics of this presolving round. */
void StochPresolver::print_round_statistics(int round, double seconds) const {
   if (my_rank == 0) {
      if (verbosity > 1)
         std::cout << "\n";
      std::cout << "   " << std::left << std::setw(18) << round << std::right << std::setw(10) << std::fixed << std::setprecision(2) << seconds
                << presolve_data.get_statistics() << "\n";
      if (verbosity > 1)
         std::cout << "\n";
   }
}

void StochPresolver::print_final_statistics(
      const StochPresolverBase& presol_cleanup, const StochPresolverBase& presol_perm, const StochPresolverBase& presol_lindep) const {
   if (my_rank != 0)
      return;

   /** The presolver-name should not be longer than 15 digits. We leave 2 before and after each name. */
   constexpr size_t LEN_TABLE = (NUM_STATISTICS_FIELDS + 1) * N_DIGITS + 19;
   const std::string divider(LEN_TABLE, '-');

   std::cout << "\n";
   std::cout << divider << "\n";
   std::cout << " Presolve statistics\n";
   std::cout << divider << "\n";
   std::cout << std::left << std::setw(17) << "Presolver name" << " :" << std::right << std::setw(12) << "Time";
   presolve_data.get_statistics().print_statistics_header(std::cout);
   std::cout << "\n";

   std::cout << "  " << std::left << std::setw(15) << presol_cleanup.name() << " :" << std::right << std::setw(12) << std::fixed
             << std::setprecision(2) << presol_cleanup.elapsed() << presol_cleanup.get_statistics() << "\n";
   std::cout << "  " << std::left << std::setw(15) << presol_perm.name() << " :" << std::right << std::setw(12) << std::fixed << std::setprecision(2)
             << presol_perm.elapsed() << presol_perm.get_statistics() << "\n";
   std::cout << "  " << std::left << std::setw(15) << presol_lindep.name() << " :" << std::right << std::setw(12) << std::fixed
             << std::setprecision(2) << presol_lindep.elapsed() << presol_lindep.get_statistics() << "\n";

   for (const auto& presolver : presolvers) {
      std::cout << "  " << std::left << std::setw(15) << presolver->name() << " :" << std::right << std::setw(12) << std::fixed
                << std::setprecision(2) << presolver->elapsed() << presolver->get_statistics() << "\n";
   }
   std::cout << divider << "\n\n";
}
