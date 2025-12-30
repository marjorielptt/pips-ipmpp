/*
 * StochOptions.C
 *
 *  Created on: 03.04.2020
 *      Author: bzfkempk
 */

#include "PIPSIPMppOptions.h"

#include <limits>
#include <vector>
#include <algorithm>
#include <fstream>
#include <map>

#include "pipsdef.h"

std::ostream& operator<<(std::ostream& os, const SolverType solver) {
   switch (solver) {
      case SolverType::SOLVER_NONE:
         os << "SOLVER_NONE";
         break;
      case SolverType::SOLVER_MA27:
         os << "SOLVER_MA27";
         break;
      case SolverType::SOLVER_MA57:
         os << "SOLVER_MA57";
         break;
      case SolverType::SOLVER_PARDISO:
         os << "SOLVER_PARDISO";
         break;
      case SolverType::SOLVER_MKL_PARDISO:
         os << "SOLVER_MKL_PARDISO";
         break;
      case SolverType::SOLVER_MUMPS:
         os << "SOLVER_MUMPS";
         break;
   }
   return os;
}

std::ostream& operator<<(std::ostream& os, const SolverTypeDense solver) {
   switch (solver) {
      case SolverTypeDense::SOLVER_DENSE_SYM_INDEF:
         os << "SOLVER_DENSE_SYM_INDEF";
         break;
      case SolverTypeDense::SOLVER_DENSE_SYM_INDEF_SADDLE_POINT:
         os << "SOLVER_DENSE_SYM_INDEF_SADDLE_POINT";
         break;
      case SolverTypeDense::SOLVER_DENSE_SYM_PSD:
         os << "SOLVER_DENSE_SYM_PSD";
         break;
   }
   return os;
}

namespace pipsipmpp_options {
  std::unordered_map<std::string, Option<double>> PIPSIPMppOptions::double_options;
  std::unordered_map<std::string, Option<int>> PIPSIPMppOptions::int_options;
  std::unordered_map<std::string, Option<bool>> PIPSIPMppOptions::bool_options;
  std::unordered_map<std::string, Option<std::string>> PIPSIPMppOptions::string_options;

  // MA27 and MA57 are always available as solver option, because their interfaces are always included
   // but if MA27/MA57 are not available at build-time, we do not want them to be the default choice
   // (unless also Pardiso and Mumps are not available), so they are moved to the end in this case
   const std::vector<SolverType> solvers_available{
#ifdef WITH_MA57
         SolverType::SOLVER_MA57,
#endif
#ifdef WITH_PARDISO
         SolverType::SOLVER_PARDISO,
#endif
#ifdef WITH_MKL_PARDISO
         SolverType::SOLVER_MKL_PARDISO,
#endif
#ifdef WITH_MA27
         SolverType::SOLVER_MA27,
#endif
#ifdef WITH_MUMPS
         SolverType::SOLVER_MUMPS,
#endif
#ifndef WITH_MA57
         SolverType::SOLVER_MA57,
#endif
#ifndef WITH_MA27
         SolverType::SOLVER_MA27,
#endif
         SolverType::SOLVER_NONE};

   bool is_solver_available(SolverType solver) {
      return std::find(solvers_available.begin(), solvers_available.end(), solver) != solvers_available.end();
   }

   void printAvailableSolvers() {
      std::cout << "Available solvers are ";
      for (SolverType s : solvers_available) {
         if (s != SolverType::SOLVER_NONE)
            std::cout << s << " = " << static_cast<int>(s) << "\t";
      }
      std::cout << "\n";
   }

   std::vector<std::pair<int, std::string>> get_available_solvers() {
      std::vector<std::pair<int, std::string>> solvers;
      for (const SolverType& s : solvers_available) {
         std::stringstream ss;
         ss << s;
         solvers.push_back({(int)s, ss.str()});
      }
      return solvers;
   }

   SolverType get_solver_root() {
      const int solver_int = get_int_parameter("LINEAR_ROOT_SOLVER");
      if (solver_int < 1 || solver_int > 5) {
         if (PIPS_MPIgetRank() == 0)
            std::cout << "Error: unknown solver type LINEAR_ROOT_SOLVER: " << solver_int << "\n";
         printAvailableSolvers();
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      SolverType solver_root = static_cast<SolverType>(solver_int);
      if (!is_solver_available(solver_root)) {
         if (PIPS_MPIgetRank() == 0) {
            std::cout << "Error: specified root solver \"" << solver_root << "\" is not available\n";
            printAvailableSolvers();
         }
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      return solver_root;
   }

   SolverType get_solver_sub_root() {
      const int solver_int = get_int_parameter("LINEAR_SUB_ROOT_SOLVER");
      if (solver_int < 1 || solver_int > 5) {
         if (PIPS_MPIgetRank() == 0)
            std::cout << "Error: unknown solver type LINEAR_SUB_ROOT_SOLVER: " << solver_int << "\n";
         printAvailableSolvers();
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      SolverType solver_sub_root = static_cast<SolverType>(solver_int);
      if (!is_solver_available(solver_sub_root)) {
         if (PIPS_MPIgetRank() == 0) {
            std::cout << "Error: specified sub-root solver \"" << solver_sub_root << "\" is not available\n";
            printAvailableSolvers();
         }
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      return solver_sub_root;
   }

   SolverTypeDense get_solver_dense() {
      const int solver_int = get_int_parameter("LINEAR_DENSE_SOLVER");
      if (solver_int < 0 || solver_int > 2) {
         if (PIPS_MPIgetRank() == 0)
            std::cout << "Error: unknown solver type LINEAR_DENSE_SOLVER: " << solver_int << "\n";
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      SolverTypeDense solver_dense = static_cast<SolverTypeDense>(solver_int);
      return solver_dense;
   }

   SolverType get_solver_leaf() {
      const int solver_int = get_int_parameter("LINEAR_LEAF_SOLVER");
      if (solver_int < 1 || solver_int > 5) {
         if (PIPS_MPIgetRank() == 0)
            std::cout << "Error: unknown solver type LINEAR_LEAF_SOLVER: " << solver_int << "\n";
         printAvailableSolvers();
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      SolverType solver_leaf = static_cast<SolverType>(solver_int);
      if (!is_solver_available(solver_leaf)) {
         if (PIPS_MPIgetRank() == 0) {
            std::cout << "Error: specified leaf solver \"" << solver_leaf << "\" is not available\n";
            printAvailableSolvers();
         }
         MPI_Barrier(MPI_COMM_WORLD);
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      return solver_leaf;
   }

   template <>
   void PIPSIPMppOptions::add_parameter(const std::string& identifier, const std::string& description, const int& defaultval,
         const std::vector<std::pair<int, std::string>>& possiblevals) {
      int_options.try_emplace(identifier, identifier, description, defaultval, possiblevals);
   }

   template <>
   void PIPSIPMppOptions::add_parameter(
         const std::string& identifier, const std::string& description, const int& defaultval, const int& minval, const int& maxval) {
      int_options.try_emplace(identifier, identifier, description, defaultval, minval, maxval);
   }

   template <>
   void PIPSIPMppOptions::add_parameter(const std::string& identifier, const std::string& description, const double& defaultval,
         const std::vector<std::pair<double, std::string>>& possiblevals) {
      double_options.try_emplace(identifier, identifier, description, defaultval, possiblevals);
   }

   template <>
   void PIPSIPMppOptions::add_parameter(
         const std::string& identifier, const std::string& description, const double& defaultval, const double& minval, const double& maxval) {
      double_options.try_emplace(identifier, identifier, description, defaultval, minval, maxval);
   }

   template <>
   void PIPSIPMppOptions::add_parameter(const std::string& identifier, const std::string& description, const bool& defaultval,
         const std::vector<std::pair<bool, std::string>>& possiblevals) {
      bool_options.try_emplace(identifier, identifier, description, defaultval, possiblevals);
   }

   template <>
   void PIPSIPMppOptions::add_parameter(const std::string& identifier, const std::string& description, const std::string& defaultval,
         const std::vector<std::pair<std::string, std::string>>& possiblevals) {
      string_options.try_emplace(identifier, identifier, description, defaultval);
   }

   template <>
   void PIPSIPMppOptions::set_parameter_default(const std::string& identifier, const int& newdefaultval) {
      const auto it = int_options.find(identifier);
      if (it != int_options.end())
         it->second.set_default(newdefaultval);
      else
         throw std::runtime_error("Option does not exist.");
   }

   template <>
   void PIPSIPMppOptions::set_parameter_default(const std::string& identifier, const double& newdefaultval) {
      const auto it = double_options.find(identifier);
      if (it != double_options.end())
         it->second.set_default(newdefaultval);
      else
         throw std::runtime_error("Option does not exist.");
   }

   template <>
   void PIPSIPMppOptions::set_parameter_default(const std::string& identifier, const bool& newdefaultval) {
      const auto it = bool_options.find(identifier);
      if (it != bool_options.end())
         it->second.set_default(newdefaultval);
      else
         throw std::runtime_error("Option does not exist.");
   }

   template <>
   void PIPSIPMppOptions::set_parameter_default(const std::string& identifier, const std::string& newdefaultval) {
      const auto it = string_options.find(identifier);
      if (it != string_options.end())
         it->second.set_default(newdefaultval);
      else
         throw std::runtime_error("Option does not exist.");
   }

   int PIPSIPMppOptions::get_int_param(const std::string& identifier) {
      const auto it = int_options.find(identifier);

      if (it != int_options.end())
         return it->second.get_value();
      else {
         // TODO throw exception ?
         std::cout << "No element \"" << identifier << "\" of type int in options - using 0 instead\n";
         return 0;
      }
   }

   double PIPSIPMppOptions::get_double_param(const std::string& identifier) {
      const auto it = double_options.find(identifier);

      if (it != double_options.end())
         return it->second.get_value();
      else {
         // TODO throw exception ?
         std::cout << "No element \"" << identifier << "\" of type double in options - using 0 instead\n";
         return 0.0;
      }
   }

   bool PIPSIPMppOptions::get_bool_param(const std::string& identifier) {
      const auto it = bool_options.find(identifier);

      if (it != bool_options.end())
         return it->second.get_value();
      else {
         // TODO throw exception ?
         std::cout << "No element \"" << identifier << "\" of type bool in options - using false instead\n";
         return false;
      }
   }

   const std::string& PIPSIPMppOptions::get_string_param(const std::string& identifier) {
      const auto it = string_options.find(identifier);

      if (it != string_options.end())
         return it->second.get_value();
      else {
         std::ostringstream oss;
         oss << "No element \"" << identifier << "\" of type string in options.";
         throw std::runtime_error(oss.str());
      }
   }

   void PIPSIPMppOptions::set_int_param(const std::string& param, int value) {
      const auto it = int_options.find(param);
      if (it != int_options.end())
         it->second.set_value(value);
      else
         throw std::runtime_error("set_int_param called with unknown parameter name"); // TODO improve
   }

   void PIPSIPMppOptions::set_bool_param(const std::string& param, bool value) {
      const auto it = bool_options.find(param);
      if (it != bool_options.end())
         it->second.set_value(value);
      else
         throw std::runtime_error("set_bool_param called with unknown parameter name"); // TODO improve
   }

   void PIPSIPMppOptions::set_double_param(const std::string& param, double value) {
      const auto it = double_options.find(param);
      if (it != double_options.end())
         it->second.set_value(value);
      else
         throw std::runtime_error("set_double_param called with unknown parameter name"); // TODO improve
   }

   void PIPSIPMppOptions::set_string_param(const std::string& param, const std::string& value) {
      const auto it = string_options.find(param);
      if (it != string_options.end())
         it->second.set_value(value);
      else
         throw std::runtime_error("set_string_param called with unknown parameter name"); // TODO improve
   }

   void PIPSIPMppOptions::setHierarchical() {
      set_bool_param("HIERARCHICAL", true);

      set_bool_param("SC_COMPUTE_BLOCKWISE", true);
      set_bool_param("ALLREDUCE_SCHUR_COMPLEMENT", true);
      set_bool_param("PRECONDITION_DISTRIBUTED", false);

      set_int_param("GONDZIO_MAX_CORRECTORS", 5);
      set_int_param("GONDZIO_STOCH_ADDITIONAL_CORRECTORS_MAX", 3);

      if (is_solver_available(SolverType::SOLVER_MA57)) {
         set_int_param("LINEAR_LEAF_SOLVER", (int)SolverType::SOLVER_MA57);
         set_int_param("LINEAR_ROOT_SOLVER", (int)SolverType::SOLVER_MA57);
         set_int_param("LINEAR_SUB_ROOT_SOLVER", (int)SolverType::SOLVER_MA57);
      }
   }

   PIPSIPMppOptions::PIPSIPMppOptions() {
      /* add options */
      setDefaults();
   }

   void PIPSIPMppOptions::setDefaults() {
      // GENERAL
      add_parameter("PRINT_TREESIZES_ON_READ", "whether to print matrix sizes when initializing problem", false);
      add_parameter("SILENT", "whether to suppress some output in DistributedTreeCallbacks", false);

      // SCALER
      add_parameter("SCALER_OUTPUT", "whether scaler should print ratios after scaling", true);

      // INTERIOR-POINT ALGORITHM
      add_parameter("IP_ACCURACY_REDUCED", "whether to use reduced termination tolerance (mu and residual) for interior point method", false);
      add_parameter("IP_PRINT_TIMESTAMP", "whether to print timestamp when reporting interior point status", true);
      add_parameter(
            "IP_STEPLENGTH_CONSERVATIVE", "whether to use a more conservative steplength heuristic (smaller steplength_factor and gamma_f)", false);
      add_parameter("IPM_PRINT_LINEAR_SYSTEM_DIAGONAL_STATISTICS", "whether to print statistics on diagonal of linear system", false);
      add_parameter("IPM_MAX_ITER", "iteration limit for interior point method", 300, 0);
      add_parameter("IPM_TIMELIMIT", "time limit in seconds for interior point method, or -1 for no limit", -1.0, -1.0);

      // ERROR ABSORBTION / ITERATIVE REFINEMENT
      add_parameter("OUTER_SOLVE", "controls the type of error absorption at the outer level of the linear system", 2,
            {{0, "no error absorption (OOQP works just fine)"},
                  {1, "iterative refinement (used when error absorption is also done at a lower level, for example in the solve with the dense Schur "
                      "complement)"},
                  {2, "BiCGStab with the factorization as preconditioner"}});
      add_parameter("OUTER_SOLVE_REFINE_ORIGINAL_SYSTEM",
            "whether to compute residuals for the original instead of the regularized system for refinement at the outer level", false);

      add_parameter("INNER_SC_SOLVE",
            "controls the type of error absorption/correction at the inner level when solving with the dense Schur complement", 0,
            {{0, "no error correction"}, {1, "iterative refinement"}, {2, "BiCGStab"}});

      /// OUTER BIGCSTAB
      add_parameter("OUTER_BICG_TOL", "BiCGStab tolerance if OUTER_BICG_DYNAMIC_TOL is disabled", 1e-10, 0.0);
      add_parameter("OUTER_BICG_EPSILON", "minimal convergence tolerance for BiCGStab", 1e-15, 0.0);

      add_parameter("OUTER_BICG_DYNAMIC_TOL", "whether to choose BiCGStab tolerance dynamically (according to iteration number)", true);
      add_parameter("OUTER_BICG_PRINT_STATISTICS", "whether to print BiCGStab statistics (system and residual norms)", false);

      add_parameter("OUTER_BICG_MAX_ITER", "limit on BiCGStab iterations", 75, 0);
      add_parameter("OUTER_BICG_MAX_NORMR_DIVERGENCES",
            "number of consecutive BiCGStab iterations without improvement in residual norm; BiCGStab stops with DIVERGED status if this is reached",
            4, 0);
      add_parameter("OUTER_BICG_MAX_STAGNATIONS",
            "number of consecutive BiCGStab iterations with tiny step length (determined by OUTER_BICG_EPSILON); BiCGStab stops with STAGNATION "
            "status if this is reached",
            4, 0);

      add_parameter("XYZS_SOLVE_PRINT_RESISDUAL", "whether to print residuals in XYZS solve", false);

      // LINEAR SOLVERS
      assert(solvers_available.size() > 1);

      const SolverType default_solver = solvers_available[0];

      add_parameter("LINEAR_LEAF_SOLVER", "solver for linear systems in leafs", (int)default_solver, get_available_solvers());
      add_parameter("LINEAR_ROOT_SOLVER", "solver for linear system in root", (int)default_solver, get_available_solvers());
      add_parameter("LINEAR_SUB_ROOT_SOLVER", "solver for linear system in sub-root", (int)default_solver, get_available_solvers());

      add_parameter("LINEAR_DENSE_SOLVER", "solver for dense linear systems", (int)SolverTypeDense::SOLVER_DENSE_SYM_INDEF,
            {{(int)SolverTypeDense::SOLVER_DENSE_SYM_INDEF, "SOLVER_DENSE_SYM_INDEF"},
                  {(int)SolverTypeDense::SOLVER_DENSE_SYM_INDEF_SADDLE_POINT, "SOLVER_DENSE_SYM_INDEF_SADDLE_POINT"},
                  {(int)SolverTypeDense::SOLVER_DENSE_SYM_PSD, "SOLVER_DENSE_SYM_PSD"}});

      add_parameter("PARDISO_FOR_GLOBAL_SC", "whether to use PARDISO to exploit the linking structure of the global Schur-Complement", true);
      add_parameter("PARDISO_SPARSE_RHS_LEAF", "whether to pass RHS in sparse form to PARDISO for leaf solves", false);
      add_parameter(
            "PARDISO_SYMB_INTERVAL", "trigger PARDISO symbolic analysis any so many iterations; -1 for automatic choice (currently 8)", -1, -1);
      add_parameter("PARDISO_PIVOT_PERTURBATION",
            "exponent x for pivot perturbation 10^{-x} * |A|_inf (PARDISO iparm[9]); -1 for automatic choice (currently 8)", -1, -1);
      add_parameter("PARDISO_PIVOT_PERTURBATION_ROOT",
            "exponent x for pivot perturbation 10^{-x} * |A|_inf for root system (PARDISO iparm[9]); -1 for automatic choice (currently 8)", -1, -1);
      add_parameter("PARDISO_NITERATIVE_REFINS", "number of iterative refinements (PARDISO iparm[7]); -1 for automatic choice (currently 8)", -1, -1);
      add_parameter("PARDISO_NITERATIVE_REFINS_ROOT",
            "number of iterative refinements for root system (PARDISO iparm[7]); -1 for automatic choice (currently 8)", -1, -1);

      add_parameter("LINEARSOLVER_ROOT_VERBOSE", "log verbosity level for linear solver for root system", 0, 0);
      add_parameter("LINEARSOLVER_LEAF_VERBOSE", "log verbosity level for linear solver for leaf system", 0, 0);

      // Schur Complement Computation
      // PRECONDITIONERS
      add_parameter("SC_COMPUTE_BLOCKWISE", "whether to use block-wise Schur-Complement computation", false);
      add_parameter("SC_BLOCKWISE_BLOCKSIZE_MAX", "maximal blocksize in blockwise Schur-Complement", 20, 0);
      add_parameter("PRECONDITION_DISTRIBUTED", "whether to use distributed Preconditioner", false);
      add_parameter("PRECONDITION_SPARSE", "whether to use sparse Preconditioner", false);

      // HIERARCHICAL APPROACH
      add_parameter("HIERARCHICAL", "whether to use the hierarchical approach", false);
      add_parameter("HIERARCHICAL_APPLY_SPLIT", "whether to apply splits in the hierarchical approach", true);
      add_parameter("HIERARCHICAL_TESTING", "whether to activate some debugging of the hierarchical approach", false);
      add_parameter("HIERARCHICAL_PRINT_HIER_DATA", "whether to print hierarchical approach problem data", false);
      add_parameter("HIERARCHICAL_MOVE_A0_TO_DENSE_LAYER", "whether to move matrix A0 to the dense layer in the hierarchical approach", false);
      add_parameter("HIERARCHICAL_FORCE_N_SUBROOTS",
            "force a number of subroots for the hierarchical approach instead of the automatic detection; do not use", -1, -1);

      // this will render SC_BLOCKSIZE_HIERARCHICAL obsolete but might consume big amounts of memory and
      // might fail if columns * length columns is too big (storage allocation might fail)
      add_parameter("SC_HIERARCHICAL_COMPUTE_BLOCKWISE",
            "whether all columns should be computed at once when computing the hierarchical Schur-Complements", true);

      add_parameter("SC_BLOCKSIZE_HIERARCHICAL", "columns to solve for at once when computing the hierarchical Schur-Complements", 20, 0);

      add_parameter("HIERARCHICAL_APPROACH_N_LAYERS",
            "number of layers in hierarchical approach; 1: only dense border, 2: dense border + 1 additional layer, ...", 2, 1);

      // SCHUR COMPLEMENT
      add_parameter(
            "ALLREDUCE_SCHUR_COMPLEMENT", "whether the Schur-Complement should be allreduced to all processes instead of only a single one", false);

      // GONDZIO SOLVERS
      add_parameter("GONDZIO_MAX_CORRECTORS", "limit on number of computed Gondzio correctors", 3, 0);
      add_parameter("GONDZIO_STOCH_ADAPTIVE_LINESEARCH", "whether adaptive linesearch should be applied in the GondzioStoch solvers", false);
      add_parameter("GONDZIO_STOCH_N_LINESEARCH", "number of linesearch points if GONDZIO adaptive linesearch is enabled", 10, 0);
      add_parameter(
            "GONDZIO_STOCH_ADDITIONAL_CORRECTORS_SMALL_VARS", "whether to apply additional corrector steps for small complementarity pairs", true);
      add_parameter("GONDZIO_STOCH_ADDITIONAL_CORRECTORS_MAX",
            "maximal number of additional corrector steps to apply (in addition to the still existing gondzio corrector limit)", 1, 0);
      add_parameter("GONDZIO_STOCH_FIRST_ITER_SMALL_CORRECTORS", "first iteration at which to look for small corrector steps", 10, 0);
      add_parameter("GONDZIO_STOCH_MAX_ALPHA_SMALL_CORRECTORS", "maximal alpha for the IPM to try and apply small corrector steps", 0.95, 0.0);
      add_parameter("GONDZIO_STOCH_USE_DYNAMIC_CORRECTOR_SCHEDULE",
            "whether to schedule the amount of Gondzio correctors dynamically; invalidates the max correctors setting", false);

      add_parameter("GONDZIO_STOCH_PUSH_CONVERGED_VARS_FROM_BOUND",
            "whether to push relatively early converged variables away from their bounds artificially", false);
      add_parameter(
            "GONDZIO_STOCH_FREQUENCY_PUSH_CONVERGED_VARS", "frequency by which converged variables should be pushed away from their bounds", 4, 0);
      add_parameter("GONDZIO_STOCH_MU_LIMIT_PUSH_CONVERGED_VARS",
            "from which value of mu on should converged variables be pushed away from their bounds", 1e-3, 0.0);

      // REGULARIZATION FOR LINEAR SYSTEM
      add_parameter("REGULARIZATION", "whether to apply regularization to the linear system", false);
      add_parameter("REGULARIZATION_VERBOSE", "whether to enable verbose output of regularization", false);
      add_parameter("REGULARIZATION_STRATEGY", "regularization strategy", 1, {{0, "Ipopt"}, {1, "FriedlanderOrban"}});

      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_PRIMAL", "initial FriedlanderOrban regularization for primal part", 1.0, 0.0);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Y", "initial FriedlanderOrban regularization for dual equalities part", 1.0, 0.0);
      add_parameter(
            "FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Z", "initial FriedlanderOrban regularization for dual inequalities part", 1.0, 0.0);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_PRIMAL_MIN", "minimal FriedlanderOrban regularization for primal part", 1e-10, 0.0);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_DUAL_MIN", "minimal FriedlanderOrban regularization for dual part", 1e-10, 0.0);

      add_parameter("IPOPT_REGULARIZATION_MIN_PRIMAL", "minimal Ipopt regularization", 1e-20, 0.0);
      add_parameter("IPOPT_REGULARIZATION_MAX_PRIMAL", "maximal Ipopt regularization", 1e40, 1.0);

      add_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", "whether to force sparse computations for Schur-Complement", false);

      /// FILTER
      add_parameter("FILTER_VERBOSE", "whether to be verbose in Filter strategy", false);

      // MISC
      add_parameter("WRITE_ORIGINAL_PROBLEM_TO_LP", "should the original problem be written out in LP format? (requires one MPI process)", false);
      add_parameter("WRITE_PRESOLVED_PROBLEM_TO_LP",
            "should the presolved problem be written out in LP format? (requires one MPI process and presolve enabled)", false);

      setPresolveDefaults();
   }

   void PIPSIPMppOptions::setPresolveDefaults() {
      /* all presolve/postsolve constants and settings */
      // TODO : many of these need adjustments/ have to be thought about

      add_parameter("PRESOLVE_INFINITY", "value for infinity in presolvers", std::numeric_limits<double>::infinity());

      // STOCH PRESOLVER
      add_parameter("PRESOLVE_MAX_ROUNDS", "maximal number of rounds to apply all presolvers", 50, 0);
      add_parameter(
            "PRESOLVE_ABORTFRAC", "required row/column reductions as a fraction of rows/columns to start another presolving round", 0.0005, 0.0, 1.0);
      add_parameter("STOP_AFTER_PRESOLVE", "whether to abort PIPS after presolve", false);
      add_parameter("PRESOLVE_PRINT_PROBLEM", "whether to write the problem to stdout before and after presolve", false);
      add_parameter("PRESOLVE_RESET_FREE_VARIABLES",
            "whether to reset free variables' bounds after presolve (given the row implying these bounds was not removed)", false);
      add_parameter(
            "PRESOLVE_TRANSFROM_INEQUALITIES_INTO_EQUALITIES", "whether to transform inequalities into equalities at the end of presolve", false);

      add_parameter("PRESOLVE_VERBOSITY", "verbosity of log output of presolve", 1, 0);

      /* turn respective presolvers on/off */
      add_parameter("PRESOLVE_BOUND_STRENGTHENING", "whether to enable the bound strengthening presolver", true);
      add_parameter("PRESOLVE_PARALLEL_ROWS", "whether to enable the parallel rows presolver", true);
      add_parameter("PRESOLVE_PARALLEL_COLUMNS", "whether to enable the parallel columns presolver", true);
      add_parameter("PRESOLVE_COLUMN_FIXATION", "whether to enable the column fixation presolver", true);
      add_parameter("PRESOLVE_SINGLETON_ROWS", "whether to enable the singleton rows presolver", true);
      add_parameter("PRESOLVE_SINGLETON_COLUMNS", "whether to enable the singleton columns presolver", true);
      add_parameter("PRESOLVE_PERMUTATION", "whether to enable the permutation presolver", true);
      add_parameter("PRESOLVE_DUAL_TIGHTENING", "whether to enable the dual bound tightening presolver", true);
      add_parameter("PRESOLVE_LINEAR_DEPENDENCIES", "whether to enable the linear dependencies presolver", true);
      add_parameter("PRESOLVE_AGGREGATION", "whether to enable the aggregation presolver", true);

      // BOUND STRENGTHENING
      add_parameter("PRESOLVE_BOUND_STR_MAX_ITER", "maximal number of bound strengthening rounds per presolve round", 2, 0);
      add_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_ENTRY", "minimal entry to divide by in order to derive a bound", 1e-7, 0.0);
      add_parameter("PRESOLVE_BOUND_STR_MAX_PARTIAL_ACTIVITY", "maximal partial activity to be divided to derive a bound",
            std::numeric_limits<double>::max(), 0.0);
      add_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_BOUNDS",
            "maximum absolute value of newly found bound in block matrix to be accepted by bounds strengthening presolver", 1e12, 1.0);
      add_parameter("PRESOLVE_MAX_BOUND_ACCEPTED",
            "maximal absolute value of newly found bound to be propagated on the row by bounds strengthening presolver", 1e10, 1.0);

      // COLUMN FIXATION
      add_parameter(
            "PRESOLVE_COLUMN_FIXATION_MAX_FIXING_IMPACT", "maximal impact column fixing can have on the problem (currently ub-lb)", 1e-12, 0.0);

      // MODEL CLEANUP
      add_parameter(
            "PRESOLVE_MODEL_CLEANUP_MIN_MATRIX_ENTRY", "maximal absolute value of a matrix entry that is removed from the problem", 1e-10, 0.0);
      add_parameter("PRESOLVE_MODEL_CLEANUP_MAX_MATRIX_ENTRY_IMPACT",
            "maximal absolute value of a matrix entry that is removed from the problem due to having low impact", 1e-3, 0.0);
      add_parameter("PRESOLVE_MODEL_CLEANUP_MATRIX_ENTRY_IMPACT_FEASDIST",
            "maximal fraction between absolute value of matrix entry, multiplied by corresponding variables domain width and number of nonzeros in "
            "row, and feastol to remove the matrix entry due to having a low impact",
            1e-2, 0.0);

      // PARALLEL COLUMNS
      add_parameter(
            "PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES", "tolerance for considering entries in two different columns to be equal", 1e-8, 0.0);

      // PARALLEL ROWS
      add_parameter("PRESOLVE_PARALLEL_ROWS_TOL_COMPARE_ENTRIES", "tolerance for considering entries in two different rows to be equal", 1e-8, 0.0);

      // track row/col through presolve
      add_parameter("PRESOLVE_TRACK_ROW", "whether to track a row through presolve", false);
      add_parameter("PRESOLVE_TRACK_COL", "whether to track a column through presolve", false);
      /* the row */
      add_parameter("PRESOLVE_TRACK_ROW_INDEX", "the index of the row to track", -1);
      add_parameter("PRESOLVE_TRACK_ROW_NODE", "the node of the row to track", -1);
      add_parameter("PRESOLVE_TRACK_ROW_SYSTEM", "the system of the row", 0, {{0, "equalities"}, {1, "inequalities"}});
      add_parameter("PRESOLVE_TRACK_ROW_LINKING", "whether the row to track is in the linking part", false);
      /* the column */
      add_parameter("PRESOLVE_TRACK_COL_INDEX", "the index of the column to track", -1);
      add_parameter("PRESOLVE_TRACK_COL_NODE", "the node of the column to track", -1);

      add_parameter("PRESOLVE_SINGLETON_COLUMNS_MAX_ROUNDS", "maximum removal rounds in the singleton column presolver", 2, 0);
      add_parameter("PRESOLVE_SINGLETON_ROWS_MAX_ROUNDS", "maximum removal rounds in the singleton row presolver", 2, 0);

      // POSTSOLVE
      add_parameter("POSTSOLVE", "whether to apply postsolve", true);
      add_parameter("POSTSOLVE_TOLERANCE", "tolerance used for checking residuals after postsolve", feastol * 1e2, 0.0);
      add_parameter("POSTSOLVE_PRINT_RESIDS", "whether to print the residuals before and after unscaling and before and after postsolve", true);
   }

   bool PIPSIPMppOptions::identifier_exists(const std::string& identifier, Type& type) {
      if( int_options.find(identifier) != int_options.end() ) {
         type = integer;
         return true;
      }
      if( bool_options.find(identifier) != bool_options.end() ) {
         type = boolean;
         return true;
      }
      if( double_options.find(identifier) != double_options.end() ) {
         type = real;
         return true;
      }
      if( string_options.find(identifier) != string_options.end() ) {
         type = string;
	 return true;
      }
      return false;
   }

   bool PIPSIPMppOptions::is_identifier_unique(const std::string& identifier) {
      int n_found = 0;

      if (int_options.find(identifier) != int_options.end())
         n_found++;
      if (bool_options.find(identifier) != bool_options.end())
         n_found++;
      if (double_options.find(identifier) != double_options.end())
         n_found++;
      if (string_options.find(identifier) != string_options.end())
         n_found++;

      return n_found <= 1;
   }

   void PIPSIPMppOptions::load_options_from_file(const std::string& filename) {
      std::ifstream params;
      params.open(filename.c_str(), std::ios::in);
      const int my_rank = PIPS_MPIgetRank(MPI_COMM_WORLD);

      if (!params.good()) {
         if (my_rank == 0) {
            std::cout << "Failed to open provided options file \"" << filename << "\"\n";
            std::cout << "Using default configuration\n";
         }
         return;
      }

      std::string line;
      while (std::getline(params, line)) {
         if (line.empty())
            continue;

         // skip comment lines
         if (line.size() > 1 && line[0] == '#')
            continue;
         if (line.size() > 2 && line[0] == '/' && line[1] == '/')
            continue;

         std::istringstream iss(line);

         std::string identifier;
         std::string value;
         if (!(iss >> identifier >> value)) {
            /* some error while reading that line occurred */
            if (my_rank == 0)
               std::cout << "Error while reading line \"" << line << "\" from options file - skipping that line\n";
            continue;
         }

         if (identifier.length() == 0 || identifier[0] == '#')
            continue;

         try {
            Type type;
            if (!identifier_exists(identifier, type)) {
               if (my_rank == 0)
                  std::cout << "Warning - unknown identifier - skipping it: " << identifier << "\n";
            }
            else
            {
               // if (my_rank == 0)
               //    std::cout << "Setting " << identifier << " = " << value << "\n";
               switch (type) {
                  case integer:
                     set_int_param(identifier, std::stoi(value));
                     break;
                  case real:
                     set_double_param(identifier, std::stod(value));
                     break;
                  case boolean:
                     if (value == "true" || value == "TRUE" || value == "True")
                        set_bool_param(identifier, true);
                     else if (value == "false" || value == "FALSE" || value == "False")
                        set_bool_param(identifier, false);
                     else if (my_rank == 0)
                        std::cout << "Unknown value \"" << value << "\" for bool parameter \"" << identifier << "\" in options file - skipping that line\n";
                     break;
                  case string:
                     set_string_param(identifier, value);
                     break;
                  default:
                     if (my_rank == 0)
                        std::cout << "Unexpected option type\n";
               }
            }
         }
         catch (std::exception& e) {
            if (my_rank == 0)
               std::cout << "Error while reading line \"" << line << "\" from options file - could not parse value of " << identifier << " " << value
                         << " (" << e.what() << ")"
                         << " - skipping that line\n";
         }
      }
   }

   void PIPSIPMppOptions::print_modified_options(std::ostream& out) {
      bool have_modified_param = false;
      auto print_optval_ifmod = [&](const auto& opt) {
         if (!opt.has_been_set())
            return;
         if (!have_modified_param) {
            out << "Parameters set: " << std::endl;
            have_modified_param = true;
         }
         out << "  " << opt.get_name() << " = " << opt.get_value();
         if (opt.get_value() == opt.get_default())
            out << " [set to default]";
         out << std::endl;
      };
      for (auto opt : int_options) {
         print_optval_ifmod(opt.second);
      }
      for (auto opt : bool_options) {
         print_optval_ifmod(opt.second);
      }
      for (auto opt : double_options) {
         print_optval_ifmod(opt.second);
      }
      for (auto opt : string_options) {
         print_optval_ifmod(opt.second);
      }
      if (!have_modified_param)
         out << "No parameters set." << std::endl;
   }

#define HTML_INFINITY "&#8734;"
   void PIPSIPMppOptions::print_options_docu(std::ostream& out) {
      // sort options by name, remember type
      std::map<std::string, Type> optnames;
      for (const auto& o : bool_options) {
         assert(!optnames.count(o.first));
         optnames[o.first] = boolean;
      }
      for (const auto& o : int_options) {
         assert(!optnames.count(o.first));
         optnames[o.first] = integer;
      }
      for (const auto& o : double_options) {
         assert(!optnames.count(o.first));
         optnames[o.first] = real;
      }
      for (const auto& o : string_options) {
         assert(!optnames.count(o.first));
         optnames[o.first] = string;
      }

      out << "| Name | Default | Range | Type | Description |" << std::endl;
      out << "| :--- | ------: | ----: | ---- | :---------- |" << std::endl;

      for (const auto& on : optnames) {
         out << "| " << on.first << " | ";
         std::stringstream descr;
         switch (on.second) {
         case boolean: {
            auto oit = bool_options.find(on.first);
            assert(oit != bool_options.end());
            const Option<bool>& o(oit->second);
            out << (o.get_default() ? "true" : "false");
            out << " | | boolean | ";
            descr << o.get_description();
            break;
         }

         case integer: {
            auto oit = int_options.find(on.first);
            assert(oit != int_options.end());
            const Option<int>& o(oit->second);
            std::vector<std::pair<int, std::string>> possible(o.get_possible_values());
            std::pair<int, int> range(o.get_allowed_range());

            // print default
            int def = o.get_default();
            if (def == std::numeric_limits<int>::max())
               out << HTML_INFINITY;
            else if (def == std::numeric_limits<int>::min())
               out << "-" HTML_INFINITY;
            else
               out << def;
            out << " | ";

            // print allowed values or range
            if (!possible.empty()) {
               bool first = true;
               for (const auto& p : possible) {
                  out << (first ? "" : ", ") << p.first;
                  first = false;
               }
            }
            else if (range.first > std::numeric_limits<int>::min() && range.second == std::numeric_limits<int>::max()) {
               out << "&ge; " << range.first;
            }
            else if (range.first == std::numeric_limits<int>::min() && range.second < std::numeric_limits<int>::max()) {
               out << "&le; " << range.second;
            }
            else if (range.first > std::numeric_limits<int>::min() || range.second < std::numeric_limits<int>::max()) {
               out << '[' << range.first << ", " << range.second << ']';
            }

            // print type
            out << " | int | ";

            // create description
            descr << o.get_description();
            for (const auto& p : possible)
               descr << "; " << p.first << ": " << p.second;

            break;
         }

         case real: {
            auto oit = double_options.find(on.first);
            assert(oit != double_options.end());
            const Option<double>& o(oit->second);
            std::vector<std::pair<double, std::string>> possible(o.get_possible_values());
            std::pair<double, double> range(o.get_allowed_range());

            // print default
            double def = o.get_default();
            if (def == std::numeric_limits<double>::infinity())
               out << HTML_INFINITY;
            else if (def == -std::numeric_limits<double>::infinity())
               out << "-" HTML_INFINITY;
            else
               out << def;
            out << " | ";

            // print allowed values or range
            if (!possible.empty()) {
               bool first = true;
               for (const auto& p : possible) {
                  out << (first ? "" : ", ") << p.first;
                  first = false;
               }
            }
            else if (range.first > -std::numeric_limits<double>::infinity() && range.second == std::numeric_limits<double>::infinity()) {
               out << "&ge; " << range.first;
            }
            else if (range.first == -std::numeric_limits<double>::infinity() && range.second < std::numeric_limits<double>::infinity()) {
               out << "&le; " << range.second;
            }
            else if (range.first > -std::numeric_limits<double>::infinity() || range.second < std::numeric_limits<double>::infinity()) {
               out << '[' << range.first << ", " << range.second << ']';
            }

            // print type
            out << " | real | ";

            // create description
            descr << o.get_description();
            for (const auto& p : possible)
               descr << "; " << p.first << ": " << p.second;

            break;
         }

         case string: {
            auto oit = string_options.find(on.first);
            assert(oit != string_options.end());
            const Option<std::string>& o(oit->second);
            std::vector<std::pair<std::string, std::string>> possible(o.get_possible_values());

            // print default
            std::string def = o.get_default();
            if (def.empty())
               out << "\"\"";
            else
               out << def;
            out << ' ';

            // print allowed values or range
            if (!possible.empty()) {
               bool first = true;
               for (const auto& p : possible) {
                  out << (first ? "| " : ", ") << p.first;
                  first = false;
               }
            }

            // print type
            out << " | string | ";

            // create description
            descr << o.get_description();
            for (const auto& p : possible)
               descr << "; " << p.first << ": " << p.second;

            break;
         }
         }
         // print description, but replace | by &#124;
         for (auto c : descr.str())
            if (c == '|')
               out << "&#124;";
            else
               out << c;

         out << " |" << std::endl;
      }
   }

   void activate_hierarchial_approach() {
      PIPSIPMppOptions::getInstance().setHierarchical();
   }

   void set_options(const std::string& opt_file) {
      return PIPSIPMppOptions::getInstance().load_options_from_file(opt_file);
   }

   void set_int_parameter(const std::string& identifier, int value) {
      PIPSIPMppOptions::getInstance().set_int_param(identifier, value);
   }

   void set_double_parameter(const std::string& identifier, double value) {
      PIPSIPMppOptions::getInstance().set_double_param(identifier, value);
   }

   void set_bool_parameter(const std::string& identifier, bool value) {
      PIPSIPMppOptions::getInstance().set_bool_param(identifier, value);
   }

   void set_string_parameter(const std::string& identifier, const std::string& value) {
      PIPSIPMppOptions::getInstance().set_string_param(identifier, value);
   }

   int get_int_parameter(const std::string& identifier) {
      return PIPSIPMppOptions::getInstance().get_int_param(identifier);
   }

   bool get_bool_parameter(const std::string& identifier) {
      return PIPSIPMppOptions::getInstance().get_bool_param(identifier);
   }

   double get_double_parameter(const std::string& identifier) {
      return PIPSIPMppOptions::getInstance().get_double_param(identifier);
   }

   const std::string& get_string_parameter(const std::string& identifier) {
      return PIPSIPMppOptions::getInstance().get_string_param(identifier);
   }

   void print_modified_options(std::ostream& out) {
      PIPSIPMppOptions::getInstance().print_modified_options(out);
   }

   void print_options_docu(std::ostream& out) {
      PIPSIPMppOptions::getInstance().print_options_docu(out);
   }

   template <typename T>
   void Option<T>::init_minmax() {
      if (std::numeric_limits<T>::has_infinity) {
         minval = -std::numeric_limits<T>::infinity();
         maxval = std::numeric_limits<T>::infinity();
      }
      else {
         minval = std::numeric_limits<T>::min();
         maxval = std::numeric_limits<T>::max();
      }
   }

   template <>
   void Option<std::string>::init_minmax() {
   }

   template <typename T>
   void Option<T>::check_value_valid(const T& val) const {
      if (val < minval)
         throw std::runtime_error("Value " + std::to_string(val) + " below minimal value " + std::to_string(minval) + " for option " + name);
      if (val > maxval)
         throw std::runtime_error("Value " + std::to_string(val) + " above maximal value " + std::to_string(maxval) + " for option " + name);

      if (possiblevals.empty())
         return;
      for (const std::pair<T, std::string>& pval : possiblevals)
         if (pval.first == val)
            return;
      throw std::runtime_error("Value " + std::to_string(val) + " not valid for option " + name);
   }

   template <>
   void Option<std::string>::check_value_valid(const std::string& val) const {
      if (possiblevals.empty())
         return;
      for (const std::pair<std::string, std::string>& pval : possiblevals)
         if (pval.first == val)
            return;
      throw std::runtime_error("Value " + val + " not valid for option " + name);
   }
}
