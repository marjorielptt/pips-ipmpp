//
// Created by charlie on 12.05.21.
//

#include "PIPSIPMppInterface.hpp"
#include "DistributedFactory.hpp"
#include "DistributedProblem.hpp"
#include "DistributedResiduals.hpp"
#include "DistributedVariables.h"
#include "StochPresolver.h"
#include "StochPostsolver.h"
#include "Scaler.hpp"
#include "PIPSIPMppOptions.h"
#include "PIPSIPMppSolver.hpp"
#include "DistributedTreeCallbacks.h"
#include "PIPSIPMppVersion.h"
#include "pipsdef.h"

#include <functional>
#include <limits>
#include <memory>

using namespace pipsipmpp;

PIPSIPMppInterface::PIPSIPMppInterface(DistributedInputTree* tree, MPI_Comm comm, const std::string& settings)
    : comm(comm), my_rank(PIPS_MPIgetRank(comm)) {
   try {
      factory = std::make_unique<DistributedFactory>(tree, comm);
   }
   catch (const std::exception& e) {
      std::cerr << e.what() << std::endl;
      result = TerminationStatus::READ_ERROR;
   }

   /* performing a reduction on the result. At this stage it should either be DID_NOT_RUN or READ_ERROR */
   assert(result == TerminationStatus::READ_ERROR || result == TerminationStatus::DID_NOT_RUN);
   int int_result = static_cast<int>(result);
   PIPS_MPIgetMinInPlace(int_result, comm);
   result = static_cast<TerminationStatus>(int_result);

   if (my_rank == 0)
   {
      if (result == TerminationStatus::READ_ERROR)
         std::cout << "Error creating the problem." << std::endl;

      std::cout << std::endl;
   }

   if (result == TerminationStatus::DID_NOT_RUN) {
      pipsipmpp_options::set_options(settings);
      pipsipmpp_options::adjust_options();
      if (my_rank == 0) {
         pipsipmpp_options::print_modified_options(std::cout);
         std::cout << std::endl;
      }

      factory->process_configuration(my_rank == 0 ? &std::cout : nullptr);
   }

   MPI_Barrier(comm);

#ifdef TIMING
   if( my_rank == 0 ) printf("factory created\n");
#endif
}

PIPSIPMppInterface::~PIPSIPMppInterface() = default;

TerminationStatus PIPSIPMppInterface::run() {
   /* the termination status could have been set before the run due to a read error. In this case, we need to terminate */
   if (result == TerminationStatus::READ_ERROR)
      return result;

   /* running presolve to create the problem and initialise solving data */
   TerminationStatus presolve_result = presolve();

   if (presolve_result != TerminationStatus::SUCCESSFUL_TERMINATION) {
      if (my_rank == 0)
         std::cout << "Instance found to be infeasible or unbounded in presolve.\n";
      result = presolve_result;
      return result;
   }

   if (pipsipmpp_options::get_bool_parameter("STOP_AFTER_PRESOLVE")) {
      if (my_rank == 0)
         std::cout << "Terminating after presolve.\n";
      result = TerminationStatus::STOPPED_AFTER_PRESOLVE;
      return result;
   }

   /* Solved in presolve. */
   if (PIPS_MPIgetLogicAnd(presolved_problem->is_empty())) {
      /* The presolved problem should be completely empty. Model cleanup is called at the end of presolve, so if the problem has no rows/columns, it
       * should be empty after cleanup. */
      assert(PIPS_MPIgetSum(presolved_problem->my) == 0 && PIPS_MPIgetSum(presolved_problem->mz) == 0 && PIPS_MPIgetSum(presolved_problem->nx) == 0);
      if (my_rank == 0)
         printf("Problem was solved in presolve!\n");

      ran_solver = true;
      result = TerminationStatus::SUCCESSFUL_TERMINATION;
      if (postsolver && !postsolved_variables)
         postsolveComputedSolution();
      return result;
   }

   if (my_rank == 0)
      std::cout << std::endl << "solving ...\n";

   if (my_rank == 0) {
      const auto& qp_presolved_problem = dynamic_cast<DistributedProblem&>(*presolved_problem);
      // TODO : use unlifted data....
      if (!pipsipmpp_options::get_bool_parameter("HIERARCHICAL")) {
         std::cout << "1st stage " << qp_presolved_problem.getLocalnx() << " variables, " << qp_presolved_problem.getLocalmy()
                   << " equality constraints, " << qp_presolved_problem.getLocalmz() << " inequality constraints.\n";

         const size_t nblocks = qp_presolved_problem.children.size();
         if (nblocks) {
            std::cout << "2nd stage " << qp_presolved_problem.children[0]->getLocalnx() << " variables, "
                      << qp_presolved_problem.children[0]->getLocalmy() << " equality constraints, " << qp_presolved_problem.children[0]->getLocalmz()
                      << " inequality constraints.\n";

            std::cout << nblocks << " blocks." << "\n";
            std::cout << "Total " << qp_presolved_problem.getLocalnx() + nblocks * qp_presolved_problem.children[0]->getLocalnx() << " variables, "
                      << qp_presolved_problem.getLocalmy() + nblocks * qp_presolved_problem.children[0]->getLocalmy() << " equality constraints, "
                      << qp_presolved_problem.getLocalmz() + nblocks * qp_presolved_problem.children[0]->getLocalmz() << " inequality constraints.\n";
         }
      }
   }

#if defined(PRESOLVE_POSTSOLVE_ONLY) && !defined(NDEBUG)
   result = TerminationStatus::DID_NOT_RUN;
#else
   //---------------------------------------------
   result = solver->solve(*presolved_problem, *variables, *residuals);
   //---------------------------------------------
#endif

   if (result != TerminationStatus::SUCCESSFUL_TERMINATION && my_rank == 0)
      std::cout << "failed to solve instance, result code: " << result << "\n";

   ran_solver = true;

#if !defined(NDEBUG) && defined(PRESOLVE_POSTSOLVE_ONLY)
   if (postsolver && !postsolved_variables)
      postsolveComputedSolution();
#endif

   return result;
}

TerminationStatus PIPSIPMppInterface::presolve() {
   TerminationStatus status = TerminationStatus::SUCCESSFUL_TERMINATION;

   MPI_Barrier(comm);
   const double t0_reading = MPI_Wtime();

   if (my_rank == 0)
      std::cout << std::endl << "starting reading ...\n";

   // read original problem
   original_problem = factory->make_problem();

   MPI_Barrier(comm);
   const double t1_reading = MPI_Wtime();
   if (my_rank == 0)
      std::cout << "Reading time: " << t1_reading - t0_reading << std::endl;

   // write original problem to file
   const std::string writeorig = pipsipmpp_options::get_string_parameter("WRITE_ORIGINAL_PROBLEM_TO_LP");
   if (!writeorig.empty())
      dynamic_cast<DistributedProblem&>(*original_problem).write_lp_format(writeorig);

   // create pre- and postsolvers
   presolver = factory->make_prepostsolver(*original_problem, postsolver);

   // presolving activated?
   if (presolver) {
      if (my_rank == 0)
         std::cout << std::endl << "starting presolve ..." << std::endl;

      MPI_Barrier(comm);
      const double t0_presolve = MPI_Wtime();

      // calling the presolver
      status = presolver->presolve();

      // this changes the tree and switches it to the one of the presolved data!
      if (status == TerminationStatus::SUCCESSFUL_TERMINATION)
         presolved_problem.reset(dynamic_cast<DistributedProblem*>(presolver->get_presolved_problem()));

      MPI_Barrier(comm);
      const double t_presolve = MPI_Wtime();
      if (my_rank == 0)
         std::cout << "presolve time: " << t_presolve - t0_presolve << std::endl;

      // if presolve doesn't terminate successfully, then we return the termination status
      // this typically occurs if presolve detects infeasibility or unboundedness
      if (status != TerminationStatus::SUCCESSFUL_TERMINATION)
         return status;

      // write presolved problem to file
      std::string writepresolved = pipsipmpp_options::get_string_parameter("WRITE_PRESOLVED_PROBLEM_TO_LP");
      if (!writepresolved.empty())
         dynamic_cast<DistributedProblem&>(*presolved_problem).write_lp_format(writepresolved);
   }
   else {
      // if no presolve, then the presolved problem is the original problem
      presolved_problem.swap(original_problem);
   }
   assert(presolved_problem);

#ifdef TIMING
   if( my_rank == 0 ) printf("data created and presolved\n");
#endif

   dataUnpermNotHier = presolved_problem->clone_full();

   // after identifying the linking structure switch to hierarchical data structure
   if (pipsipmpp_options::get_bool_parameter("PARDISO_FOR_GLOBAL_SC"))
      dynamic_cast<DistributedProblem&>(*presolved_problem).activate_link_structure_exploitation();

   // TODO : save "old" data somewhere?
   if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL")) {
      presolved_problem.reset(dynamic_cast<DistributedProblem*>(factory->switchToHierarchicalData(dynamic_cast<DistributedProblem*>(presolved_problem.release()))));

      if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL_PRINT_HIER_DATA"))
         presolved_problem->write_to_streamDense(std::cout);
   }

   variables = factory->make_variables(*presolved_problem);
#ifdef TIMING
   if( my_rank == 0 ) printf("variables created\n");
#endif

   residuals = factory->make_residuals(*presolved_problem);
#ifdef TIMING
   if( my_rank == 0 ) printf("resids created\n");
#endif

   scaler = factory->make_scaler(*presolved_problem);
#ifdef TIMING
   if( my_rank == 0 ) printf("scaler created\n");
#endif

   if (scaler) {
      MPI_Barrier(comm);
      const double t0_scaling = MPI_Wtime();

      if (my_rank == 0)
         std::cout << std::endl << "starting scaling ...\n";

      scaler->scale();

      MPI_Barrier(comm);
      const double t_scaling = MPI_Wtime();
      if (my_rank == 0) {
         std::cout << "scaling time: " << t_scaling - t0_scaling << std::endl;
      }
      presolved_problem->print_ranges();
   }

   solver = std::make_unique<PIPSIPMppSolver>(*factory, *presolved_problem, scaler.get());
#ifdef TIMING
   if( my_rank == 0 ) printf("solver created\n");
#endif

   return status;
}

TerminationStatus PIPSIPMppInterface::termination_status() const {
   return result;
}

int PIPSIPMppInterface::n_iterations() const {
   if (result != TerminationStatus::SUCCESSFUL_TERMINATION && !ran_solver) {
      return -1;
   }

   if(!ran_solver)
      throw std::logic_error("Must call run() and start solution process before trying to retrieve the iteration count!");

   return solver->n_iterations();
}

/** Reset the printing behavior of PIPS. Many components (such as linear solvers, linear systems ...) track via static variables that print exactly
 * once during a run. In order to reset these, call reset_print() between PIPS runs. */
void PIPSIPMppInterface::reset_print() {
   DistributedFactory::reset_print();
}

void PIPSIPMppInterface::print_banner(std::ostream& out) {
   out << "PIPS-IPM++ version " << PIPSIPMPP_VERSION_MAJOR << '.' << PIPSIPMPP_VERSION_MINOR << '.' << PIPSIPMPP_VERSION_PATCH;
   out << " (githash: " << PIPSIPMPP_GIT_HASH << ")" << std::endl;
   out << "A parallel interior-point solver for doubly bordered block diagonal linear programs (https://pips-ipmpp.gitlab.io)" << std::endl;
}

double PIPSIPMppInterface::getObjective() {
   if (result != TerminationStatus::SUCCESSFUL_TERMINATION) {
      return std::numeric_limits<double>::infinity();
   }

   if (!ran_solver)
      throw std::logic_error("Must call run() and start solution process before trying to retrieve original solution");

   if (postsolver && !postsolved_variables)
      this->postsolveComputedSolution();

   double obj;
   if (postsolved_variables != nullptr)
      obj = original_problem->evaluate_objective(*postsolved_variables);
   else {
      obj = presolved_problem->evaluate_objective(*variables);
      if (scaler)
         obj = scaler->get_unscaled_objective(obj);
   }

   return obj;
}

double PIPSIPMppInterface::getRootObjective() const {
   const auto& x = *(dynamic_cast<DistributedVector<double>&>(*variables->primals).first);
   const auto& c = *(dynamic_cast<DistributedVector<double>&>(*presolved_problem->objective_gradient).first);

   return c.dotProductWith(x);
}

void PIPSIPMppInterface::getVarsUnscaledUnperm() {
   assert(!unscaleUnpermNotHierVars);
   assert(dataUnpermNotHier);

   const auto& qp_presolved_problem = dynamic_cast<DistributedProblem&>(*presolved_problem);

   if (!ran_solver)
      throw std::logic_error("Must call run() and start solution process before trying to retrieve unscaled unpermuted solution");
   if (scaler) {
      std::unique_ptr<DistributedVariables> unscaled_vars = std::make_unique<DistributedVariables>(dynamic_cast<const DistributedVariables&>(*variables));
      scaler->unscale_variables(*unscaled_vars);
      unscaleUnpermNotHierVars.reset(qp_presolved_problem.getVarsUnperm(*unscaled_vars, *dataUnpermNotHier));
   }
   else
      unscaleUnpermNotHierVars.reset(qp_presolved_problem.getVarsUnperm(*variables, *dataUnpermNotHier));

}

void PIPSIPMppInterface::getResidsUnscaledUnperm() {
   assert(!unscaleUnpermNotHierResids);
   assert(dataUnpermNotHier);

   const auto& qp_presolved_problem = dynamic_cast<DistributedProblem&>(*presolved_problem);

   if (!ran_solver)
      throw std::logic_error("Must call run() and start solution process before trying to retrieve unscaled unpermuted residuals");
   if (scaler) {
      std::unique_ptr<DistributedResiduals> unscaled_residuals = std::make_unique<DistributedResiduals>(dynamic_cast<const DistributedResiduals&>(*residuals));
      scaler->unscale_residuals(*unscaled_residuals);
      unscaleUnpermNotHierResids.reset(qp_presolved_problem.getResidsUnperm(*unscaled_residuals, *dataUnpermNotHier));
   }
   else
      unscaleUnpermNotHierResids.reset(qp_presolved_problem.getResidsUnperm(*residuals, *dataUnpermNotHier));
}

std::vector<double> PIPSIPMppInterface::gatherFromSolution(std::unique_ptr<Vector<double>> Variables::* member_to_gather) {
   if (!unscaleUnpermNotHierVars)
      this->getVarsUnscaledUnperm();

   if (postsolver && !postsolved_variables)
      this->postsolveComputedSolution();

   std::vector<double> vec;
   if (!postsolver)
      vec = dynamic_cast<const DistributedVector<double>&>(*(*unscaleUnpermNotHierVars.*member_to_gather)).gatherStochVector();
   else
      vec = dynamic_cast<const DistributedVector<double>&>(*(*postsolved_variables.*member_to_gather)).gatherStochVector();

   return vec;
}

std::vector<double> PIPSIPMppInterface::gatherFromResiduals(std::unique_ptr<Vector<double>> Residuals::* member_to_gather) {
   if(!unscaleUnpermNotHierResids)
      this->getResidsUnscaledUnperm();

   if(postsolver && !postsolved_variables)
      this->postsolveComputedSolution();

   std::vector<double> vec;
   if(!postsolver)
      vec = dynamic_cast<const DistributedVector<double>&>(*(*unscaleUnpermNotHierResids.*member_to_gather)).gatherStochVector();
   else
      vec = dynamic_cast<const DistributedVector<double>&>(*(*postsolvedResids.*member_to_gather)).gatherStochVector();

   return vec;
}

std::vector<double> PIPSIPMppInterface::gatherPrimalSolution() {
   return gatherFromSolution(&DistributedVariables::primals);
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionEq() {
   return gatherFromSolution(&DistributedVariables::equality_duals);
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionIneq() {
   return gatherFromSolution(&DistributedVariables::inequality_duals);
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionIneqUpp() {
   return gatherFromSolution(&DistributedVariables::slack_upper_bound_gap_dual);
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionIneqLow() {
   return gatherFromSolution(&DistributedVariables::slack_lower_bound_gap_dual);
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionVarBounds() {
   std::vector<double> duals_varbounds_upp = gatherDualSolutionVarBoundsUpp();
   std::vector<double> duals_varbounds_low = gatherDualSolutionVarBoundsLow();

   assert(duals_varbounds_low.size() == duals_varbounds_upp.size());

   std::vector<double> duals_varbounds;
   duals_varbounds.reserve(duals_varbounds_low.size());

   std::transform(duals_varbounds_low.begin(), duals_varbounds_low.end(), duals_varbounds_upp.begin(), std::back_inserter(duals_varbounds),
         std::minus<>());

   return duals_varbounds;
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionVarBoundsUpp() {
   return gatherFromSolution(&DistributedVariables::primal_upper_bound_gap_dual);
}


std::vector<double> PIPSIPMppInterface::gatherDualSolutionVarBoundsLow() {
   return gatherFromSolution(&DistributedVariables::primal_lower_bound_gap_dual);
}

std::vector<double> PIPSIPMppInterface::gatherEqualityConsValues() {
   if (unscaleUnpermNotHierResids == nullptr)
      this->getResidsUnscaledUnperm();

   if (postsolver != nullptr && postsolved_variables == nullptr)
      this->postsolveComputedSolution();

   DistributedVector<double>* eq_vals = (postsolved_variables == nullptr)
                                        ? dynamic_cast<DistributedVector<double>*>(unscaleUnpermNotHierResids->equality_residuals->clone_full())
                                        : dynamic_cast<DistributedVector<double>*>(postsolvedResids->equality_residuals->clone_full());

   if (!original_problem || !postsolved_variables)
      eq_vals->add(1.0, *presolved_problem->equality_rhs);
   else
      eq_vals->add(1.0, *original_problem->equality_rhs);

   std::vector<double> eq_vals_vec = eq_vals->gatherStochVector();

   delete eq_vals;

   return eq_vals_vec;
}

std::vector<double> PIPSIPMppInterface::gatherInequalityConsValues() {
   if (unscaleUnpermNotHierVars == nullptr)
      this->getVarsUnscaledUnperm();

   if (unscaleUnpermNotHierResids == nullptr)
      this->getResidsUnscaledUnperm();

   if (postsolver != nullptr && postsolved_variables == nullptr)
      this->postsolveComputedSolution();

   DistributedVector<double>* ineq_vals = (postsolved_variables == nullptr)
                                          ? dynamic_cast<DistributedVector<double>*>(unscaleUnpermNotHierResids->inequality_residuals->clone_full())
                                          : dynamic_cast<DistributedVector<double>*>(postsolvedResids->inequality_residuals->clone_full());

   if (postsolved_variables == nullptr)
      ineq_vals->add(1.0, *unscaleUnpermNotHierVars->slacks);
   else
      ineq_vals->add(1.0, *postsolved_variables->slacks);

   std::vector<double> ineq_vals_vec = ineq_vals->gatherStochVector();

   delete ineq_vals;

   return ineq_vals_vec;
}

std::vector<double> PIPSIPMppInterface::gatherSlacksInequalityUp() {
   return gatherFromSolution(&DistributedVariables::slack_upper_bound_gap);
}

std::vector<double> PIPSIPMppInterface::gatherSlacksInequalityLow() {
   return gatherFromSolution(&DistributedVariables::slack_lower_bound_gap);
}

std::vector<double> PIPSIPMppInterface::gatherSlacksVarsUp() {
   return gatherFromSolution(&DistributedVariables::primal_upper_bound_gap);
}

std::vector<double> PIPSIPMppInterface::gatherSlacksVarsLow() {
   return gatherFromSolution(&DistributedVariables::primal_lower_bound_gap);

}

std::vector<double> PIPSIPMppInterface::gatherPrimalResidsEQ() {
   return gatherFromResiduals(&DistributedResiduals::equality_residuals);
}

std::vector<double> PIPSIPMppInterface::gatherPrimalResidsIneqUp() {
   return gatherFromResiduals(&DistributedResiduals::ru);
}

std::vector<double> PIPSIPMppInterface::gatherPrimalResidsIneqLow() {
   return gatherFromResiduals(&DistributedResiduals::rt);
}

std::vector<double> PIPSIPMppInterface::gatherDualResids() {
   return gatherFromResiduals(&DistributedResiduals::lagrangian_gradient);
}

std::vector<double> PIPSIPMppInterface::getRootPrimalColSolution() const {
   auto const& v = dynamic_cast<const DenseVector<double>&>(*dynamic_cast<DistributedVector<double> const&>(*variables->primals).first);
   return std::vector<double>(&v[0], &v[0] + v.length());
}

std::vector<double> PIPSIPMppInterface::getBlockPrimalColSolution(int block) const {
   auto const& v = dynamic_cast<const DenseVector<double>&>(*dynamic_cast<DistributedVector<double> const&>(*variables->primals).children[block]->first);
   if (!v.length())
      return std::vector<double>(); //this vector is not on this processor
   else
      return std::vector<double>(&v[0], &v[0] + v.length());
}

void PIPSIPMppInterface::allgatherBlocksizes(std::vector<unsigned int>& block_lengths_col,
   std::vector<unsigned int>& block_lengths_A, std::vector<unsigned int>& block_lengths_C) const
{
   /// gather col lengths
   const auto& col_vec = presolver ? dynamic_cast<const DistributedVector<double>&>(*original_problem->objective_gradient) :
      dynamic_cast<const DistributedVector<double>&>(*presolved_problem->objective_gradient);

   assert( block_lengths_col.size() == col_vec.children.size() + 1);
   assert( !col_vec.last );

   if( my_rank == 0 )
      block_lengths_col[0] = col_vec.first->length();

   for( unsigned int i = 0; i < col_vec.children.size(); ++i )
   {
      if( !col_vec.children[i]->isKindOf(kStochDummy) )
      {
         assert( col_vec.children[i]->first );
         assert( !col_vec.children[i]->last );
         block_lengths_col[i + 1] = col_vec.children[i]->first->length();
      }
   }

   PIPS_MPIsumArrayInPlace(block_lengths_col, MPI_COMM_WORLD);

   /// gather row lengths
   const auto& row_A_vec = presolver ? dynamic_cast<const DistributedVector<double>&>(*original_problem->equality_rhs) :
      dynamic_cast<const DistributedVector<double>&>(*presolved_problem->equality_rhs);
   const auto& row_C_vec = presolver ? dynamic_cast<const DistributedVector<double>&>(*original_problem->inequality_upper_bound_indicators) :
      dynamic_cast<const DistributedVector<double>&>(*presolved_problem->inequality_upper_bound_indicators);

   assert( block_lengths_A.size() == row_A_vec.children.size() + 2);
   assert( block_lengths_C.size() == row_C_vec.children.size() + 2);
   assert( block_lengths_A.size() == block_lengths_C.size() );

   if( my_rank == 0 )
   {
      assert( row_A_vec.last );
      assert( row_C_vec.last );
      assert( row_A_vec.first );
      assert( row_C_vec.first );

      block_lengths_A[0] = row_A_vec.first->length();
      block_lengths_C[0] = row_C_vec.first->length();
      block_lengths_A[ row_A_vec.children.size() + 1] = row_A_vec.last->length();
      block_lengths_C[ row_C_vec.children.size() + 1] = row_C_vec.last->length();
   }

   for( unsigned int i = 0; i < row_A_vec.children.size(); ++i )
   {
      if (!row_A_vec.children[i]->isKindOf(kStochDummy)) {
         assert(row_A_vec.children[i]->first);
         assert(row_C_vec.children[i]->first);
         assert(!row_A_vec.children[i]->last);
         assert(!row_C_vec.children[i]->last);

         block_lengths_A[i + 1] = row_A_vec.children[i]->first->length();
         block_lengths_C[i + 1] = row_C_vec.children[i]->first->length();
      }
   }

   PIPS_MPIsumArrayInPlace(block_lengths_A, MPI_COMM_WORLD);
   PIPS_MPIsumArrayInPlace(block_lengths_C, MPI_COMM_WORLD);
}

void PIPSIPMppInterface::printComplementarityResiduals(const Variables& svars, double dnorm) {
   const int my_rank = PIPS_MPIgetRank();

   std::unique_ptr<Vector<double>> t_clone{svars.slack_lower_bound_gap->clone_full()};
   std::unique_ptr<Vector<double>> u_clone{svars.slack_upper_bound_gap->clone_full()};
   std::unique_ptr<Vector<double>> v_clone{svars.primal_lower_bound_gap->clone_full()};
   std::unique_ptr<Vector<double>> w_clone{svars.primal_upper_bound_gap->clone_full()};

   t_clone->componentMult(*svars.slack_lower_bound_gap_dual);
   t_clone->selectNonZeros(*svars.inequality_lower_bound_indicators);

   u_clone->componentMult(*svars.slack_upper_bound_gap_dual);
   u_clone->selectNonZeros(*svars.inequality_upper_bound_indicators);

   v_clone->componentMult(*svars.primal_lower_bound_gap_dual);
   v_clone->selectNonZeros(*svars.primal_lower_bound_indicators);

   w_clone->componentMult(*svars.primal_upper_bound_gap_dual);
   w_clone->selectNonZeros(*svars.primal_upper_bound_indicators);

   const double rlambda_infnorm = t_clone->inf_norm();
   const double rpi_infnorm = u_clone->inf_norm();
   const double rgamma_infnorm = v_clone->inf_norm();
   const double rphi_infnorm = w_clone->inf_norm();

   if (my_rank == 0) {
      std::cout << " rl norm = " << rlambda_infnorm << "\n";
      std::cout << " rp norm = " << rpi_infnorm << "\n";
      std::cout << " rg norm = " << rgamma_infnorm << "\n";
      std::cout << " rf norm = " << rphi_infnorm << "\n";
      std::cout << "\n";
   }

   assert(rlambda_infnorm <= 1e-4 * dnorm);
   assert(rpi_infnorm <= 1e-4 * dnorm);
   assert(rgamma_infnorm <= 1e-4 * dnorm);
   assert(rphi_infnorm <= 1e-4 * dnorm);
}

void PIPSIPMppInterface::postsolveComputedSolution() {
   const bool print_residuals = pipsipmpp_options::get_bool_parameter("POSTSOLVE_PRINT_RESIDS");

   assert(original_problem);
   assert(presolved_problem);
   assert(postsolver);

#if !defined(NDEBUG) && defined(PRESOLVE_POSTSOLVE_ONLY) // todo : resids for C also need recomputation.. - s variable
   /* todo: randomize all vectors x since it has not actually been set to anything */
   vars->x->setToConstant(0.1);
   resids->evaluate(data, vars);
#endif

   if (!unscaleUnpermNotHierVars)
      this->getVarsUnscaledUnperm();

   if (!unscaleUnpermNotHierResids)
      this->getResidsUnscaledUnperm();

   if (postsolved_variables || postsolvedResids)
      return;

   if (my_rank == 0)
      std::cout << std::endl << "starting postsolve..." << std::endl;

   double data_norm = original_problem->datanorm();

   if (print_residuals) {
      if (my_rank == 0) {
         printf("problem norm: %g; feasibility tol: %g\n", data_norm, 1e-4 * data_norm);
         std::cout << "\n" << "Residuals before postsolve:\n";
      }
      residuals->evaluate(*presolved_problem, *variables, print_residuals);
      printComplementarityResiduals(*variables, data_norm);

      MPI_Barrier(comm);
      if (my_rank == 0)
         std::cout << "Residuals after unscaling/permuting:\n";
      unscaleUnpermNotHierResids->evaluate(*dataUnpermNotHier, *unscaleUnpermNotHierVars, print_residuals);
      printComplementarityResiduals(*unscaleUnpermNotHierVars, data_norm);
   }

   MPI_Barrier(comm);
   const double t0_postsolve = MPI_Wtime();

   if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL"))
      factory->switchToOriginalTree();

   dynamic_cast<DistributedTreeCallbacks&>(*factory->tree).switchToOriginalData();

   postsolved_variables = factory->make_variables(*original_problem);

   postsolvedResids = factory->make_residuals(*original_problem);
   postsolver->postsolve(*unscaleUnpermNotHierVars, *postsolved_variables, data_norm, result);

   double obj_postsolved = original_problem->evaluate_objective(*postsolved_variables);

   MPI_Barrier(comm);
   const double t_postsolve = MPI_Wtime();

   if (print_residuals) {
      if (my_rank == 0)
         std::cout << "\n" << "Residuals after postsolve:\n";
      // compute residuals for postprocessed solution and check for feasibility
      postsolvedResids->evaluate(*original_problem, *postsolved_variables, print_residuals);
      printComplementarityResiduals(*postsolved_variables, data_norm);
   }

   if (my_rank == 0) {
      std::cout << "objective value after postsolve: " << obj_postsolved << "\n";
      std::cout << "postsolve time: " << t_postsolve - t0_postsolve << "\n";
   }
}
