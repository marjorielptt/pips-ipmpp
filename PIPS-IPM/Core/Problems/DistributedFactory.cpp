/* PIPS
   Authors: Cosmin Petra
   See license and copyright information in the documentation */

#include <memory>
#include "DistributedFactory.hpp"
#include "DistributedProblem.hpp"
#include "DistributedTreeCallbacks.h"
#include "DistributedInputTree.h"
#include "DistributedSymmetricMatrix.h"
#include "DistributedMatrix.h"
#include "DistributedVector.h"
#include "DistributedVariables.h"
#include "DistributedResiduals.hpp"
#include "DistributedRootLinearSystem.h"
#include "DistributedLeafLinearSystem.h"
#include "PIPSIPMppOptions.h"
#include "mpi.h"
#include "EquilibriumScaler.h"
#include "GeometricMeanScaler.h"
#include "CurtisReidScaler.h"
#include "StochPresolver.h"
#include "StochPostsolver.h"
#include "sLinsysRootAug.h"
#include "sLinsysRootAugHierInner.h"
#include "sLinsysRootBordered.h"

#include "IpoptRegularization.hpp"
#include "FriedlanderOrbanRegularization.hpp"

#include "Ma57Solver.h"
#include "Ma27Solver.h"

#ifdef WITH_PARDISO

#include "sLinsysLeafSchurSlv.h"
#include "PardisoProjectSolver.h"
#include "../LinearSolvers/PardisoSolver/PardisoSchurSolver/PardisoProjectSchurSolver.h"

#endif

#ifdef WITH_MKL_PARDISO
#include "sLinsysLeafSchurSlv.h"
#include "PardisoMKLSolver.h"
#include "../LinearSolvers/PardisoSolver/PardisoSchurSolver/PardisoMKLSchurSolver.h"
#endif

#ifdef WITH_MUMPS
#include "sLinsysLeafMumps.h"
#include "../LinearSolvers/MumpsSolver/MumpsSolverLeaf.h"
#endif


DistributedFactory::DistributedFactory(DistributedInputTree* inputTree, MPI_Comm comm) : tree(
   new DistributedTreeCallbacks(inputTree)) {
   tree->assignProcesses(comm);
   tree->computeGlobalSizes();
   // now the sizes of the problem are available, set them for the parent class
   tree->getGlobalSizes(nx, my, mz);

   hslloader.reset(new LibraryLoader(PIPS_SHAREDLIBPRE "coinhsl" PIPS_SHAREDLIBEXT));
}

void DistributedFactory::process_configuration(std::ostream* out) const {
   bool sc_blockwise = pipsipmpp_options::get_bool_parameter("SC_COMPUTE_BLOCKWISE");
   SolverType leaf_solver = pipsipmpp_options::get_solvertype_parameter("LINEAR_LEAF_SOLVER");

   if (!sc_blockwise && leaf_solver != SolverType::SOLVER_MKL_PARDISO && leaf_solver != SolverType::SOLVER_PARDISO && leaf_solver != SOLVER_MUMPS) {
      if (out)
         *out << "Neither (MKL_)PARDISO nor MUMPS as leaf solvers enables blockwise Schur complement computation. Setting SC_COMPUTE_BLOCKWISE=true."
              << std::endl;
      pipsipmpp_options::set_bool_parameter("SC_COMPUTE_BLOCKWISE", true);
      sc_blockwise = true;
   }

   // blockwise SC disables distributed sparsification preconditioner
   if (sc_blockwise && pipsipmpp_options::get_bool_parameter("PRECONDITION_SPARSIFY")) {
      if (out)
         *out << "Blockwise Schur complement disables sparsify preconditioner. Setting PRECONDITION_SPARSIFY=false." << std::endl;
      pipsipmpp_options::set_bool_parameter("PRECONDITION_SPARSIFY", false);
   }

   if (pipsipmpp_options::get_bool_parameter("PRESOLVE") && !pipsipmpp_options::get_bool_parameter("POSTSOLVE")) {
      if (out)
         *out << "Presolving requires postsolving. Setting POSTSOLVE=true." << std::endl;
      pipsipmpp_options::set_bool_parameter("POSTSOLVE", true);
   }
   else if (pipsipmpp_options::get_bool_parameter("POSTSOLVE") && !pipsipmpp_options::get_bool_parameter("PRESOLVE")) {
      if (out)
         *out << "Postsolving requires presolving. Setting POSTSOLVE=false." << std::endl;
      pipsipmpp_options::set_bool_parameter("POSTSOLVE", false);
   }

   if (!out)
      return;

   *out << "Presolve: " << (pipsipmpp_options::get_bool_parameter("PRESOLVE") ? "yes" : "no") << std::endl;

   *out << "Scaler: " << pipsipmpp_options::get_string_parameter_value_description("SCALER") << std::endl;

   *out << "Interior Point: " << pipsipmpp_options::get_string_parameter_value_description("IP_METHOD") << std::endl;

   *out << "Regularization: "
        << (pipsipmpp_options::get_bool_parameter("REGULARIZATION")
                       ? pipsipmpp_options::get_string_parameter_value_description("REGULARIZATION_STRATEGY")
                       : "no")
        << std::endl;

   bool hierarchical = pipsipmpp_options::get_bool_parameter("HIERARCHICAL");

   *out << "Schur Complement:" << std::endl;
   *out << "  Hierarchical: " << (hierarchical ? " yes" : "no") << std::endl;
   *out << "  Blockwise: ";
   if (hierarchical && pipsipmpp_options::get_bool_parameter("SC_HIERARCHICAL_COMPUTE_BLOCKWISE"))
      *out << "yes (blocksize " << pipsipmpp_options::get_int_parameter("SC_BLOCKSIZE_HIERARCHICAL") << " times # OMP threads)" << std::endl;
   else if (!hierarchical && sc_blockwise)
      *out << "yes (blocksize " << pipsipmpp_options::get_int_parameter("SC_BLOCKWISE_BLOCKSIZE_MAX") << ')' << std::endl;
   else
      *out << "no" << std::endl;

   *out << "  Sparsifier: " << (pipsipmpp_options::get_bool_parameter("PRECONDITION_SPARSIFY") ? "yes" : "no") << std::endl;

   *out << "Error correction outer: " << pipsipmpp_options::get_string_parameter_value_description("OUTER_SOLVE") << std::endl;
   *out << "                 inner: " << pipsipmpp_options::get_string_parameter_value_description("INNER_SC_SOLVE") << std::endl;

   *out << "Linear Solvers:" << std::endl;
   *out << "  Root: " << pipsipmpp_options::get_string_parameter_value_description("LINEAR_LEAF_SOLVER") << std::endl;
   *out << "  Sub-Root: " << pipsipmpp_options::get_string_parameter_value_description("LINEAR_SUB_ROOT_SOLVER") << std::endl;
   *out << "  Leaf: " << pipsipmpp_options::get_string_parameter_value_description("LINEAR_ROOT_SOLVER") << std::endl;
   *out << "  Dense: " << pipsipmpp_options::get_string_parameter_value_description("LINEAR_DENSE_SOLVER") << std::endl;

   *out << "Postsolve: " << (pipsipmpp_options::get_bool_parameter("POSTSOLVE") ? "yes" : "no") << std::endl;
}

std::unique_ptr<DoubleLinearSolver> DistributedFactory::make_leaf_solver(const AbstractMatrix* kkt_) const {
   const auto& kkt = dynamic_cast<const SparseSymmetricMatrix&>(*kkt_);

   const SolverType leaf_solver = pipsipmpp_options::get_solvertype_parameter("LINEAR_LEAF_SOLVER");

   if (!pipsipmpp_options::get_bool_parameter("SC_COMPUTE_BLOCKWISE")) {
      if (leaf_solver == SolverType::SOLVER_MUMPS) {
#ifdef WITH_MUMPS
         return std::make_unique<MumpsSolverLeaf>(kkt);
#endif
      } else if (leaf_solver == SolverType::SOLVER_PARDISO) {
#ifdef WITH_PARDISO
         return std::make_unique<PardisoProjectSchurSolver>(kkt);
#endif
      } else if (leaf_solver == SolverType::SOLVER_MKL_PARDISO) {
#ifdef WITH_MKL_PARDISO
         return std::make_unique<PardisoMKLSchurSolver>(kkt);
#endif
      }
      PIPS_MPIabortIf(true, "No leaf solver for Schur Complement computation could be found - should not happen..");
   } else {
      if (leaf_solver == SolverType::SOLVER_PARDISO) {
#ifdef WITH_PARDISO
         return std::make_unique<PardisoProjectSolver>(kkt);
#endif
      } else if (leaf_solver == SolverType::SOLVER_MKL_PARDISO) {
#ifdef WITH_MKL_PARDISO
         return std::make_unique<PardisoMKLSolver>(kkt);
#endif
      } else if (leaf_solver == SolverType::SOLVER_MA57) {
         return std::make_unique<Ma57Solver>(kkt, hslloader);
      } else if (leaf_solver == SolverType::SOLVER_MA27) {
         return std::make_unique<Ma27Solver>(kkt, hslloader);
      } else if (leaf_solver == SolverType::SOLVER_MUMPS) {
#ifdef WITH_MUMPS
         return std::make_unique<MumpsSolverLeaf>(kkt);
#endif
      }
      PIPS_MPIabortIf(true,
         "No leaf solver for Blockwise Schur Complement computation could be found - should not happen..");
   }
   return nullptr;
}

std::unique_ptr<DistributedLeafLinearSystem> DistributedFactory::make_linear_system_leaf(DistributedProblem* problem,
      std::shared_ptr<Vector<double>> primal_diagonal, std::shared_ptr<Vector<double>> dq, std::shared_ptr<Vector<double>> nomegaInv,
      std::shared_ptr<Vector<double>> primal_regularization, std::shared_ptr<Vector<double>> dual_equality_regularization,
      std::shared_ptr<Vector<double>> dual_inequality_regularization, std::shared_ptr<Vector<double>> rhs) const {
   assert(problem);
   assert(primal_diagonal);
   const SolverType leaf_solver = pipsipmpp_options::get_solvertype_parameter("LINEAR_LEAF_SOLVER");

   assert_if_then(!pipsipmpp_options::get_bool_parameter("SC_COMPUTE_BLOCKWISE"),
         leaf_solver == SolverType::SOLVER_PARDISO || leaf_solver == SolverType::SOLVER_MUMPS || leaf_solver == SolverType::SOLVER_MKL_PARDISO);

   if (!pipsipmpp_options::get_bool_parameter("SC_COMPUTE_BLOCKWISE")) {
      assert(leaf_solver == SolverType::SOLVER_MUMPS || leaf_solver == SolverType::SOLVER_MKL_PARDISO || leaf_solver == SolverType::SOLVER_PARDISO);

      if (leaf_solver == SolverType::SOLVER_MUMPS) {
#ifdef WITH_MUMPS
         return std::make_unique<sLinsysLeafMumps>(*this, problem, primal_diagonal, dq, nomegaInv, primal_regularization,
               dual_equality_regularization, dual_inequality_regularization, rhs);
#endif
      }
      else {
#if defined(WITH_PARDISO) or defined(WITH_MKL_PARDISO)
         return std::make_unique<sLinsysLeafSchurSlv>(*this, problem, std::move(primal_diagonal), std::move(dq), std::move(nomegaInv),
               std::move(primal_regularization), std::move(dual_equality_regularization), std::move(dual_inequality_regularization), std::move(rhs));
#endif
      }
   }
   else {
      // blockwise SC should have disabled distributed sparsification preconditioner in process_configuration()
      assert(!pipsipmpp_options::get_bool_parameter("PRECONDITION_SPARSIFY"));

      if (leaf_solver == SolverType::SOLVER_MUMPS) {
#ifdef WITH_MUMPS
         return std::make_unique<sLinsysLeafMumps>(*this, problem, primal_diagonal, dq, nomegaInv, primal_regularization, dual_equality_regularization,
               dual_inequality_regularization, rhs);
#endif
      }
      else
         return std::make_unique<DistributedLeafLinearSystem>(*this, problem, std::move(primal_diagonal), std::move(dq), std::move(nomegaInv),
               std::move(primal_regularization), std::move(dual_equality_regularization), std::move(dual_inequality_regularization), std::move(rhs));
   }
   return nullptr;
}

std::unique_ptr<Problem> DistributedFactory::make_problem() const {
#ifdef TIMING
   double t2 = MPI_Wtime();
#endif

   std::shared_ptr<GeneralMatrix> A(tree->createA());
   std::shared_ptr<DistributedVector<double>> b(tree->createb());

   std::shared_ptr<GeneralMatrix> C(tree->createC());
   std::shared_ptr<DistributedVector<double>> clow(tree->createclow());
   std::shared_ptr<DistributedVector<double>> iclow(tree->createiclow());
   std::shared_ptr<DistributedVector<double>> cupp(tree->createcupp());
   std::shared_ptr<DistributedVector<double>> icupp(tree->createicupp());

   std::shared_ptr<SymmetricMatrix> Q(tree->createQ());
   std::shared_ptr<DistributedVector<double>> c(tree->createc());
   double objconst = tree->createobjconst();

   std::shared_ptr<DistributedVector<double>> xlow(tree->createxlow());
   std::shared_ptr<DistributedVector<double>> ixlow(tree->createixlow());
   std::shared_ptr<DistributedVector<double>> xupp(tree->createxupp());
   std::shared_ptr<DistributedVector<double>> ixupp(tree->createixupp());

#ifdef TIMING
   MPI_Barrier( tree->getCommWorkers() );
   t2 = MPI_Wtime() - t2;
   if ( PIPS_MPIgetRank(tree->getCommWorkers()) == 0 )
         std::cout << "IO second part took " << t2 << " sec\n";
#endif

   return std::make_unique<DistributedProblem>(tree.get(), std::move(c), std::move(Q), objconst, std::move(xlow), std::move(ixlow), std::move(xupp),
      std::move(ixupp), std::move(A), std::move(b), std::move(C), std::move(clow), std::move(iclow), std::move(cupp),
      std::move(icupp));
}

std::unique_ptr<Variables> DistributedFactory::make_variables(const Problem& problem) const {

   std::unique_ptr<Vector<double>> x(make_primal_vector());
   std::unique_ptr<Vector<double>> s(make_inequalities_dual_vector());
   std::unique_ptr<Vector<double>> y(make_equalities_dual_vector());
   std::unique_ptr<Vector<double>> z(make_inequalities_dual_vector());
   std::unique_ptr<Vector<double>> v(make_primal_vector());
   std::unique_ptr<Vector<double>> gamma(make_primal_vector());
   std::unique_ptr<Vector<double>> w(make_primal_vector());
   std::unique_ptr<Vector<double>> phi(make_primal_vector());
   std::unique_ptr<Vector<double>> t(make_inequalities_dual_vector());
   std::unique_ptr<Vector<double>> lambda(make_inequalities_dual_vector());
   std::unique_ptr<Vector<double>> u(make_inequalities_dual_vector());
   std::unique_ptr<Vector<double>> pi(make_inequalities_dual_vector());

   assert(problem.primal_lower_bound_indicators && problem.primal_upper_bound_indicators && problem.inequality_lower_bound_indicators && problem.inequality_upper_bound_indicators);
   return std::make_unique<DistributedVariables>(tree.get(), std::move(x), std::move(s), std::move(y), std::move(z),
      std::move(v), std::move(gamma), std::move(w), std::move(phi), std::move(t), std::move(lambda), std::move(u),
      std::move(pi), problem.primal_lower_bound_indicators, problem.primal_lower_bound_indicators->number_nonzeros(), problem.primal_upper_bound_indicators, problem.primal_upper_bound_indicators->number_nonzeros(),
      problem.inequality_lower_bound_indicators, problem.inequality_lower_bound_indicators->number_nonzeros(), problem.inequality_upper_bound_indicators, problem.inequality_upper_bound_indicators->number_nonzeros());
}

std::unique_ptr<Residuals> DistributedFactory::make_residuals(const Problem& problem) const {

   std::unique_ptr<Vector<double>> lagrangian_gradient{make_primal_vector()};

   std::unique_ptr<Vector<double>> rA{make_equalities_dual_vector()};
   std::unique_ptr<Vector<double>> rC{make_inequalities_dual_vector()};

   std::unique_ptr<Vector<double>> rz{make_inequalities_dual_vector()};

   const bool mclow_empty = problem.number_inequality_lower_bounds <= 0;
   std::unique_ptr<Vector<double>> rt{tree->new_inequalities_dual_vector<double>(mclow_empty)};
   std::unique_ptr<Vector<double>> rlambda{tree->new_inequalities_dual_vector<double>(mclow_empty)};

   const bool mcupp_empty = problem.number_inequality_upper_bounds <= 0;
   std::unique_ptr<Vector<double>> ru{tree->new_inequalities_dual_vector<double>(mcupp_empty)};
   std::unique_ptr<Vector<double>> rpi{tree->new_inequalities_dual_vector<double>(mcupp_empty)};

   const bool nxlow_empty = problem.number_primal_lower_bounds <= 0;
   std::unique_ptr<Vector<double>> rv{tree->new_primal_vector<double>(nxlow_empty)};
   std::unique_ptr<Vector<double>> rgamma{tree->new_primal_vector<double>(nxlow_empty)};

   const bool nxupp_empty = problem.number_primal_upper_bounds <= 0;
   std::unique_ptr<Vector<double>> rw{tree->new_primal_vector<double>(nxupp_empty)};
   std::unique_ptr<Vector<double>> rphi{tree->new_primal_vector<double>(nxupp_empty)};

   assert(problem.primal_lower_bound_indicators && problem.primal_upper_bound_indicators && problem.inequality_lower_bound_indicators && problem.inequality_upper_bound_indicators);
   return std::make_unique<DistributedResiduals>(std::move(lagrangian_gradient), std::move(rA), std::move(rC), std::move(rz),
      std::move(rt), std::move(rlambda), std::move(ru), std::move(rpi), std::move(rv), std::move(rgamma), std::move(rw),
      std::move(rphi), problem.primal_lower_bound_indicators, problem.primal_upper_bound_indicators, problem.inequality_lower_bound_indicators, problem.inequality_upper_bound_indicators);
}

std::unique_ptr<Scaler> DistributedFactory::make_scaler(const Problem& problem) const {
   const std::string scaler_type = pipsipmpp_options::get_string_parameter("SCALER");
   if (scaler_type == "none")
      return nullptr;
   if (scaler_type == "equilibrium")
      return std::make_unique<EquilibriumScaler>(*this, problem, false);
   if (scaler_type == "geometricmean")
      return std::make_unique<GeometricMeanScaler>(*this, problem, false, false);
   if (scaler_type == "geometricequ")
      return std::make_unique<GeometricMeanScaler>(*this, problem, true, false);
   if (scaler_type == "curtisreid")
      return std::make_unique<CurtisReidScaler>(*this, problem, false);
   throw std::runtime_error("Unknown scaler type " + scaler_type);
};

std::unique_ptr<Presolver> DistributedFactory::make_prepostsolver(const Problem& original_problem, std::unique_ptr<Postsolver>& postsolver) const {
   postsolver = nullptr;

   if (!pipsipmpp_options::get_bool_parameter("PRESOLVE"))
      return nullptr;

   if (pipsipmpp_options::get_bool_parameter("POSTSOLVE"))
      postsolver = std::make_unique<StochPostsolver>(dynamic_cast<const DistributedProblem&>(original_problem));

   return std::make_unique<StochPresolver>(*tree, original_problem, postsolver.get());
};

std::unique_ptr<AbstractLinearSystem> DistributedFactory::make_linear_system(Problem& problem_in) const {
   auto* problem = dynamic_cast<DistributedProblem*>(&problem_in);
   if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL"))
      return make_root_hierarchical_linear_system(problem);
   else
      return make_linear_system_root(problem);
}

std::unique_ptr<Vector<int>> DistributedFactory::make_primal_integral_vector() const {
   return tree->new_primal_vector<int>();
}

std::unique_ptr<Vector<int>> DistributedFactory::make_equalities_dual_integral_vector() const {
   return tree->new_equalities_dual_vector<int>();
}

std::unique_ptr<Vector<int>> DistributedFactory::make_inequalities_dual_integral_vector() const {
   return tree->new_inequalities_dual_vector<int>();
}

std::unique_ptr<RegularizationStrategy> DistributedFactory::make_regularization_strategy(unsigned int positive_eigenvalues, unsigned int negative_eigenvalues) const {
   const std::string strategy = pipsipmpp_options::get_string_parameter("REGULARIZATION_STRATEGY");
   if (strategy == "ipopt")
      return std::make_unique<IpoptRegularization>(positive_eigenvalues, negative_eigenvalues);

   assert(strategy == "friedlander");
   return std::make_unique<FriedlanderOrbanRegularization>(positive_eigenvalues, negative_eigenvalues);
}

std::unique_ptr<Vector<double>> DistributedFactory::make_primal_vector() const {
   return tree->new_primal_vector<double>();
}

std::unique_ptr<Vector<double>> DistributedFactory::make_equalities_dual_vector() const {
   return tree->new_equalities_dual_vector<double>();
}

std::unique_ptr<Vector<double>> DistributedFactory::make_inequalities_dual_vector() const {
   return tree->new_inequalities_dual_vector<double>();
}

std::unique_ptr<Vector<double>> DistributedFactory::make_right_hand_side() const {
   return tree->new_right_hand_side();
}

void DistributedFactory::iterate_started() {
   timer.start();
   tree->startMonitors();
}

void DistributedFactory::iterate_ended() {
   tree->stopMonitors();

   if (tree->balanceLoad()) {
      printf("Should not get here! OMG OMG OMG\n");
   }
   //logging and monitoring
   timer.stop();
   total_time += timer.end_time;

   if (PIPS_MPIgetRank() == 0) {
#ifdef TIMING
      extern double g_iterNumber;
      printf("TIME %g SOFAR %g ITER %d\n", timer.end_time, total_time, (int)g_iterNumber);
      //#elseif STOCH_TESTING
      //printf("ITERATION WALLTIME: iter=%g  Total=%g\n", total_time, m_tmTotal);
#endif
   }
}

std::unique_ptr<DistributedRootLinearSystem> DistributedFactory::make_linear_system_root(DistributedProblem* problem) const {
   assert(problem);
   return std::make_unique<sLinsysRootAug>(*this, problem);
}

std::unique_ptr<DistributedRootLinearSystem>
DistributedFactory::make_linear_system_root(DistributedProblem* prob, std::shared_ptr<Vector<double>> primal_diagonal,
   std::shared_ptr<Vector<double>> dq,
   std::shared_ptr<Vector<double>> nomegaInv,
   std::shared_ptr<Vector<double>> primal_regularization, std::shared_ptr<Vector<double>> dual_equality_regularization,
   std::shared_ptr<Vector<double>> dual_inequality_regularization,
   std::shared_ptr<Vector<double>> rhs) const {
   if (prob->isHierarchyInnerLeaf())
      return std::make_unique<sLinsysRootAugHierInner>(*this, prob, std::move(primal_diagonal), std::move(dq), std::move(nomegaInv),
         std::move(primal_regularization),
         std::move(dual_equality_regularization),
         std::move(dual_inequality_regularization), std::move(rhs));
   else
      return std::make_unique<sLinsysRootAug>(*this, prob, std::move(primal_diagonal), std::move(dq), std::move(nomegaInv),
         std::move(primal_regularization),
         std::move(dual_equality_regularization),
         std::move(dual_inequality_regularization), rhs, false);
}

std::unique_ptr<DistributedRootLinearSystem>
DistributedFactory::make_root_hierarchical_linear_system(DistributedProblem* problem) const {
   return std::make_unique<sLinsysRootBordered>(*this, problem);
}

DistributedProblem* DistributedFactory::switchToHierarchicalData(DistributedProblem* problem) {
   hier_tree_swap = tree->clone();

   tree = tree->switchToHierarchicalTree(problem, std::move(tree));

   assert(tree->getChildren().size() == 1);
   assert(tree->isHierarchicalRoot());

   assert(problem->isHierarchyRoot());
   return problem;
}

void DistributedFactory::switchToOriginalTree() {
   assert(hier_tree_swap);

   std::unique_ptr<DistributedTree> tmp = std::move(tree);
   tree = std::move(hier_tree_swap);
   hier_tree_swap = std::move(tmp);
}
