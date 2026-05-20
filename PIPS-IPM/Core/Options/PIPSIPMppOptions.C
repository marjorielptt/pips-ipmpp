/*
 * StochOptions.C
 *
 *  Created on: 03.04.2020
 *      Author: bzfkempk
 */

#include "PIPSIPMppOptions.h"

#include <limits>
#include <vector>
#include <array>
#include <algorithm>
#include <fstream>
#include <map>

#include "pipsdef.h"

#ifdef _WIN32
# define PIPS_SHAREDLIBPRE ""
# define PIPS_SHAREDLIBEXT ".dll"
#elif defined(__APPLE__)
# define PIPS_SHAREDLIBPRE "lib"
# define PIPS_SHAREDLIBEXT ".dylib"
#else
# define PIPS_SHAREDLIBPRE "lib"
# define PIPS_SHAREDLIBEXT ".so"
#endif

static const std::vector<std::string> solver_option_name{"none", "ma27", "ma57", "panua", "pardiso", "mumps"};
static const std::vector<std::string> solver_option_desc{"none", "HSL MA27", "HSL MA57", "Panua-Pardiso", "Intel MKL Pardiso", "MUMPS"};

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

namespace pipsipmpp_options {
std::unordered_map<std::string, Option<double>> PIPSIPMppOptions::double_options;
std::unordered_map<std::string, Option<int>> PIPSIPMppOptions::int_options;
std::unordered_map<std::string, Option<bool>> PIPSIPMppOptions::bool_options;
std::unordered_map<std::string, Option<std::string>> PIPSIPMppOptions::string_options;

static const std::array<std::string, misc + 1> category_name{"Output", "Presolve", "Postsolve", "Scaling", "Interior-Point Method", "Regularization",
      "Schur Complement", "Outer Solve", "Inner Solve", "Linear Solver", "Line Search", "Hierarchical Approach", "Miscellaneous"};

// MA27 and MA57 are always available as solver option, because their interfaces are always included
// but if MA27/MA57 are not available at build-time, we do not want them to be the default choice
// (unless also Pardiso and Mumps are not available), so they are moved to the end in this case
static const std::vector<SolverType> solvers_available{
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

/// give the possible values (and description) for solver options
static std::vector<std::pair<std::string, std::string>> get_solver_possibles() {
   std::vector<std::pair<std::string, std::string>> solvers;
   solvers.reserve(2 * (solvers_available.size() - 1));
   for (const SolverType& s : solvers_available) {
      if (s == SolverType::SOLVER_NONE)
         continue;
      size_t si = (size_t)s;
      assert(si < solver_option_name.size());
      solvers.push_back({solver_option_name[si], solver_option_desc[si]});
      solvers.push_back({std::to_string(si), "deprecated synonym for " + solver_option_name[si]});
   }
   return solvers;
}

template <>
void PIPSIPMppOptions::add_parameter(Category category, const std::string& identifier, const std::string& description, const int& defaultval,
      const std::vector<std::pair<int, std::string>>& possiblevals) {
   int_options.try_emplace(identifier, identifier, description, category, defaultval, possiblevals);
}

template <>
void PIPSIPMppOptions::add_parameter(
      Category category, const std::string& identifier, const std::string& description, const int& defaultval, const int& minval, const int& maxval) {
   int_options.try_emplace(identifier, identifier, description, category, defaultval, minval, maxval);
}

template <>
void PIPSIPMppOptions::add_parameter(Category category, const std::string& identifier, const std::string& description, const double& defaultval,
      const std::vector<std::pair<double, std::string>>& possiblevals) {
   double_options.try_emplace(identifier, identifier, description, category, defaultval, possiblevals);
}

template <>
void PIPSIPMppOptions::add_parameter(Category category, const std::string& identifier, const std::string& description, const double& defaultval,
      const double& minval, const double& maxval) {
   double_options.try_emplace(identifier, identifier, description, category, defaultval, minval, maxval);
}

template <>
void PIPSIPMppOptions::add_parameter(Category category, const std::string& identifier, const std::string& description, const bool& defaultval,
      const std::vector<std::pair<bool, std::string>>& possiblevals) {
   bool_options.try_emplace(identifier, identifier, description, category, defaultval, possiblevals);
}

template <>
void PIPSIPMppOptions::add_parameter(Category category, const std::string& identifier, const std::string& description, const std::string& defaultval,
      const std::vector<std::pair<std::string, std::string>>& possiblevals) {
   string_options.try_emplace(identifier, identifier, description, category, defaultval, possiblevals);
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

template <>
Option<int>& PIPSIPMppOptions::get_param(const std::string& identifier) {
   auto it = int_options.find(identifier);

   if (it != int_options.end())
      return it->second;

   throw std::runtime_error("Option " + identifier + " of type int does not exist.");
}

template <>
Option<double>& PIPSIPMppOptions::get_param(const std::string& identifier) {
   auto it = double_options.find(identifier);

   if (it != double_options.end())
      return it->second;

   throw std::runtime_error("Option " + identifier + " of type double does not exist.");
}

template <>
Option<bool>& PIPSIPMppOptions::get_param(const std::string& identifier) {
   auto it = bool_options.find(identifier);

   if (it != bool_options.end())
      return it->second;

   throw std::runtime_error("Option " + identifier + " of type bool does not exist.");
}

template <>
Option<std::string>& PIPSIPMppOptions::get_param(const std::string& identifier) {
   auto it = string_options.find(identifier);

   if (it != string_options.end())
      return it->second;

   throw std::runtime_error("Option " + identifier + " of type string does not exist.");
}

template <>
void PIPSIPMppOptions::set_param(const std::string& param, const int& value) {
   const auto it = int_options.find(param);
   if (it != int_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_int_param called with unknown parameter name " + param);
}

template <>
void PIPSIPMppOptions::set_param(const std::string& param, const bool& value) {
   const auto it = bool_options.find(param);
   if (it != bool_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_bool_param called with unknown parameter name " + param);
}

template <>
void PIPSIPMppOptions::set_param(const std::string& param, const double& value) {
   const auto it = double_options.find(param);
   if (it != double_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_double_param called with unknown parameter name " + param);
}

template <>
void PIPSIPMppOptions::set_param(const std::string& param, const std::string& value) {
   const auto it = string_options.find(param);
   if (it != string_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_string_param called with unknown parameter name " + param);
}

PIPSIPMppOptions::PIPSIPMppOptions() {
   /* add options */
   add_parameters();
}

void PIPSIPMppOptions::add_parameters() {
   // GENERAL
   add_parameter(output, "PRINT_TREESIZES_ON_READ", "whether to print matrix sizes when initializing problem", false);
   add_parameter(output, "SILENT", "whether to suppress some output in DistributedTreeCallbacks", false);

   // SCALER
   add_parameter(scaling, "SCALER", "type of scaler to use", std::string("none"),
         {{"none", "No scaling"}, {"equilibrium", "Equilibrium scaling"}, {"geometricmean", "Geometric Mean scaling"},
               {"geometricequ", "Geometric Mean and Equlibrium scaling"}, {"curtisreid", "Curtis Reid scaling"}});
   add_parameter(output, "SCALER_OUTPUT", "whether scaler should print ratios after scaling", true);

   // INTERIOR-POINT ALGORITHM
   add_parameter(interior_point, "IP_METHOD", "interior point method to use", std::string("primal"),
         {{"primal", "primal method"}, {"primal-dual", "primal-dual method"}});
   add_parameter(
         interior_point, "IP_ACCURACY_REDUCED", "whether to use reduced termination tolerance (mu and residual) for interior point method", false);
   add_parameter(interior_point, "IP_PRINT_TIMESTAMP", "whether to print timestamp when reporting interior point status", true);
   add_parameter(interior_point, "IP_STEPLENGTH_CONSERVATIVE",
         "whether to use a more conservative steplength heuristic (smaller steplength_factor and gamma_f)", false);
   add_parameter(interior_point, "IPM_PRINT_LINEAR_SYSTEM_DIAGONAL_STATISTICS", "whether to print statistics on diagonal of linear system", false);
   add_parameter(interior_point, "IPM_MAX_ITER", "iteration limit for interior point method", 300, 0);
   add_parameter(interior_point, "IPM_TIMELIMIT", "time limit in seconds for interior point method, or -1 for no limit", -1.0, -1.0);

   // ERROR ABSORBTION / ITERATIVE REFINEMENT
   add_parameter(outer_solve, "OUTER_SOLVE", "controls the type of error absorption at the outer level of the linear system", std::string("bicgstab"),
         {{"none", "no error absorption (OOQP works just fine)"}, {"0", "deprecated synonym for none"},
               {"iterref", "iterative refinement (used when error absorption is also done at a lower level, for example in the solve with the "
                           "dense Schur complement)"},
               {"1", "deprecated synonym for iterref"}, {"bicgstab", "BiCGStab with the factorization as preconditioner"},
               {"2", "deprecated synonym for bicgstab"}});
   add_parameter(outer_solve, "OUTER_SOLVE_REFINE_ORIGINAL_SYSTEM",
         "whether to compute residuals for the original instead of the regularized system for refinement at the outer level", false);

   add_parameter(inner_solve, "INNER_SC_SOLVE",
         "controls the type of error absorption/correction at the inner level when solving with the dense Schur complement; currently must be "
         "left at none (#51)",
         std::string("none"), {{"none", "no error correction"}, {"iterref", "iterative refinement"}, {"bicgstab", "BiCGStab"}});

   /// OUTER BIGCSTAB
   add_parameter(outer_solve, "OUTER_BICG_TOL", "BiCGStab tolerance if OUTER_BICG_DYNAMIC_TOL is disabled", 1e-10, 0.0);
   add_parameter(outer_solve, "OUTER_BICG_EPSILON", "minimal convergence tolerance for BiCGStab", 1e-15, 0.0);

   add_parameter(outer_solve, "OUTER_BICG_DYNAMIC_TOL", "whether to choose BiCGStab tolerance dynamically (according to iteration number)", true);
   add_parameter(output, "OUTER_BICG_PRINT_STATISTICS", "whether to print BiCGStab statistics (system and residual norms)", false);

   add_parameter(outer_solve, "OUTER_BICG_MAX_ITER", "limit on BiCGStab iterations", 75, 0);
   add_parameter(outer_solve, "OUTER_BICG_MAX_NORMR_DIVERGENCES",
         "number of consecutive BiCGStab iterations without improvement in residual norm; BiCGStab stops with DIVERGED status if this is reached", 4,
         0);
   add_parameter(outer_solve, "OUTER_BICG_MAX_STAGNATIONS",
         "number of consecutive BiCGStab iterations with tiny step length (determined by OUTER_BICG_EPSILON); BiCGStab stops with STAGNATION "
         "status if this is reached",
         4, 0);

   add_parameter(output, "XYZS_SOLVE_PRINT_RESISDUAL", "whether to print residuals in XYZS solve", false);

   // LINEAR SOLVERS
   assert(solvers_available.size() > 1);
   const std::string default_solver = solver_option_name[solvers_available[0]];
   auto possible_solvers = get_solver_possibles();

   add_parameter(linear_solver, "LINEAR_LEAF_SOLVER", "solver for linear systems in leafs", default_solver, possible_solvers);
   add_parameter(linear_solver, "LINEAR_ROOT_SOLVER", "solver for linear system in root", default_solver, possible_solvers);
   add_parameter(linear_solver, "LINEAR_SUB_ROOT_SOLVER", "solver for linear system in sub-root", default_solver, possible_solvers);

   add_parameter(linear_solver, "LINEAR_DENSE_SOLVER", "solver for dense linear systems", std::string("indefinite"),
         {{"indefinite", "solver for symmetric indefinite systems"}, {"0", "deprecated synonym for indefinite"},
               {"saddle", "specialized LDL^T solver for saddle point systems"}, {"1", "deprecated synonym for saddle"},
               {"psd", "solver for symmetric positive-definite systems"}, {"2", "deprecated synonym for psd"}});

   add_parameter(
         linear_solver, "PARDISO_FOR_GLOBAL_SC", "whether to use PARDISO to exploit the linking structure of the global Schur-Complement", true);
   add_parameter(linear_solver, "PARDISO_SPARSE_RHS_LEAF", "whether to pass RHS in sparse form to PARDISO for leaf solves", false);
   add_parameter(linear_solver, "PARDISO_SYMB_INTERVAL",
         "trigger PARDISO symbolic analysis any so many iterations; -1 for automatic choice (currently 8)", -1, -1);
   add_parameter(linear_solver, "PARDISO_PIVOT_PERTURBATION",
         "exponent x for pivot perturbation 10^{-x} * |A|_inf (PARDISO iparm[9]); -1 for automatic choice (currently 8)", -1, -1);
   add_parameter(linear_solver, "PARDISO_PIVOT_PERTURBATION_ROOT",
         "exponent x for pivot perturbation 10^{-x} * |A|_inf for root system (PARDISO iparm[9]); -1 for automatic choice (currently 8)", -1, -1);
   add_parameter(linear_solver, "PARDISO_NITERATIVE_REFINS",
         "number of iterative refinements (PARDISO iparm[7]); -1 for automatic choice (currently 8)", -1, -1);
   add_parameter(linear_solver, "PARDISO_NITERATIVE_REFINS_ROOT",
         "number of iterative refinements for root system (PARDISO iparm[7]); -1 for automatic choice (currently 8)", -1, -1);

   add_parameter(
         linear_solver, "HSLLIB", "path to MA27/MA57 solver library for dynamic loading", std::string(PIPS_SHAREDLIBPRE "coinhsl" PIPS_SHAREDLIBEXT));

   add_parameter(output, "LINEARSOLVER_ROOT_VERBOSE", "log verbosity level for linear solver for root system", 0, 0);
   add_parameter(output, "LINEARSOLVER_LEAF_VERBOSE", "log verbosity level for linear solver for leaf system", 0, 0);

   // Schur Complement Computation
   // PRECONDITIONERS
   add_parameter(schur_complement, "SC_COMPUTE_BLOCKWISE", "whether to use block-wise Schur-Complement computation", false);
   add_parameter(schur_complement, "SC_ELIMINATE_C0", "whether to eliminate C from the Schur complement", true);

   add_parameter(schur_complement, "SC_BLOCKWISE_BLOCKSIZE_MAX", "maximal blocksize in blockwise Schur-Complement", 20, 0);
   add_parameter(schur_complement, "PRECONDITION_SPARSIFY", "whether to use distributed sparsification Preconditioner", false);
   add_parameter(schur_complement, "PRECONDITION_SPARSIFY_FAKE",
         "whether to run distributed Schur complement computation but also deactivate the distributed preconditioner (for debugging only)", false);
   add_parameter(schur_complement, "PARDISO_PRECONDITION_SPARSE", "whether to use sparse Preconditioner in Pardiso indefinite solver", false);

   // HIERARCHICAL APPROACH
   add_parameter(hierarchical, "HIERARCHICAL", "whether to use the hierarchical approach", false);
   add_parameter(hierarchical, "HIERARCHICAL_APPLY_SPLIT", "whether to apply splits in the hierarchical approach", true);
   add_parameter(hierarchical, "HIERARCHICAL_TESTING", "whether to activate some debugging of the hierarchical approach", false);
   add_parameter(hierarchical, "HIERARCHICAL_PRINT_HIER_DATA", "whether to print hierarchical approach problem data", false);
   add_parameter(
         hierarchical, "HIERARCHICAL_MOVE_A0_TO_DENSE_LAYER", "whether to move matrix A0 to the dense layer in the hierarchical approach", false);
   add_parameter(hierarchical, "HIERARCHICAL_FORCE_N_SUBROOTS",
         "force a number of subroots for the hierarchical approach instead of the automatic detection; do not use", -1, -1);

   // this will render SC_BLOCKSIZE_HIERARCHICAL obsolete but might consume big amounts of memory and
   // might fail if columns * length columns is too big (storage allocation might fail)
   add_parameter(hierarchical, "SC_HIERARCHICAL_COMPUTE_BLOCKWISE",
         "whether all columns should be computed at once when computing the hierarchical Schur-Complements", true);

   add_parameter(hierarchical, "SC_BLOCKSIZE_HIERARCHICAL", "columns to solve for at once when computing the hierarchical Schur-Complements", 20, 0);

   add_parameter(hierarchical, "HIERARCHICAL_APPROACH_N_LAYERS",
         "number of layers in hierarchical approach; 1: only dense border, 2: dense border + 1 additional layer, ...", 2, 1);

   // SCHUR COMPLEMENT
   add_parameter(schur_complement, "ALLREDUCE_SCHUR_COMPLEMENT",
         "whether the Schur-Complement should be allreduced to all processes instead of only a single one", false);

   // GONDZIO SOLVERS
   add_parameter(linesearch, "GONDZIO_MAX_CORRECTORS", "limit on number of computed Gondzio correctors", 3, 0);
   add_parameter(linesearch, "GONDZIO_STOCH_ADAPTIVE_LINESEARCH", "whether adaptive linesearch should be applied in the GondzioStoch solvers", true);
   add_parameter(linesearch, "GONDZIO_STOCH_N_LINESEARCH", "number of linesearch points if GONDZIO adaptive linesearch is enabled", 10, 0);
   add_parameter(linesearch, "GONDZIO_STOCH_ADDITIONAL_CORRECTORS_SMALL_VARS",
         "whether to apply additional corrector steps for small complementarity pairs", true);
   add_parameter(linesearch, "GONDZIO_STOCH_ADDITIONAL_CORRECTORS_MAX",
         "maximal number of additional corrector steps to apply (in addition to the still existing gondzio corrector limit)", 1, 0);
   add_parameter(linesearch, "GONDZIO_STOCH_FIRST_ITER_SMALL_CORRECTORS", "first iteration at which to look for small corrector steps", 10, 0);
   add_parameter(
         linesearch, "GONDZIO_STOCH_MAX_ALPHA_SMALL_CORRECTORS", "maximal alpha for the IPM to try and apply small corrector steps", 0.95, 0.0);
   add_parameter(linesearch, "GONDZIO_STOCH_USE_DYNAMIC_CORRECTOR_SCHEDULE",
         "whether to schedule the amount of Gondzio correctors dynamically; invalidates the max correctors setting", false);

   add_parameter(linesearch, "GONDZIO_STOCH_PUSH_CONVERGED_VARS_FROM_BOUND",
         "whether to push relatively early converged variables away from their bounds artificially", false);
   add_parameter(linesearch, "GONDZIO_STOCH_FREQUENCY_PUSH_CONVERGED_VARS",
         "frequency by which converged variables should be pushed away from their bounds", 4, 0);
   add_parameter(linesearch, "GONDZIO_STOCH_MU_LIMIT_PUSH_CONVERGED_VARS",
         "from which value of mu on should converged variables be pushed away from their bounds", 1e-3, 0.0);

   // REGULARIZATION FOR LINEAR SYSTEM
   add_parameter(regularization, "REGULARIZATION", "whether to apply regularization to the linear system", false);
   add_parameter(output, "REGULARIZATION_VERBOSE", "whether to enable verbose output of regularization", false);
   add_parameter(regularization, "REGULARIZATION_STRATEGY", "regularization strategy", std::string("friedlander"),
         {{"ipopt", "Ipopt's strategy"}, {"0", "deprecated synonym for ipopt"}, {"friedlander", "strategy of Friedlander and Orban"},
               {"1", "deprecated synonym for friedlander"}});

   add_parameter(
         regularization, "FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_PRIMAL", "initial FriedlanderOrban regularization for primal part", 1.0, 0.0);
   add_parameter(regularization, "FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Y",
         "initial FriedlanderOrban regularization for dual equalities part", 1.0, 0.0);
   add_parameter(regularization, "FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Z",
         "initial FriedlanderOrban regularization for dual inequalities part", 1.0, 0.0);
   add_parameter(
         regularization, "FRIEDLANDER_ORBAN_REGULARIZATION_PRIMAL_MIN", "minimal FriedlanderOrban regularization for primal part", 1e-10, 0.0);
   add_parameter(regularization, "FRIEDLANDER_ORBAN_REGULARIZATION_DUAL_MIN", "minimal FriedlanderOrban regularization for dual part", 1e-10, 0.0);

   add_parameter(regularization, "IPOPT_REGULARIZATION_MIN_PRIMAL", "minimal Ipopt regularization", 1e-20, 0.0);
   add_parameter(regularization, "IPOPT_REGULARIZATION_MAX_PRIMAL", "maximal Ipopt regularization", 1e40, 1.0);

   add_parameter(schur_complement, "SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", "whether to force sparse computations for Schur-Complement", false);

   /// FILTER
   add_parameter(output, "FILTER_VERBOSE", "whether to be verbose in Filter strategy", false);

   // MISC
   add_parameter(misc, "WRITE_ORIGINAL_PROBLEM_TO_LP", "name of file to which to write original problem in LP format (requires one MPI process)",
         std::string());
   add_parameter(misc, "WRITE_PRESOLVED_PROBLEM_TO_LP",
         "name of file to which to write presolved problem in LP format (requires one MPI process and presolve enabled)", std::string());

   //
   // all presolve/postsolve constants and settings
   //
   // TODO : many of these need adjustments/ have to be thought about

   add_parameter(presolve, "PRESOLVE", "whether to apply presolve", true);
   add_parameter(
         presolve, "PRESOLVE_ABORTFRAC", "required row/column reductions as a fraction of rows/columns to start another presolving round", 0.0005);

   add_parameter(presolve, "PRESOLVE_INFINITY", "value for infinity in presolvers", std::numeric_limits<double>::infinity());

   // STOCH PRESOLVER
   add_parameter(presolve, "PRESOLVE_MAX_ROUNDS", "maximal number of rounds to apply all presolvers", 50, 0);
   add_parameter(output, "PRESOLVE_PRINT_PROBLEM", "whether to write the problem to stdout before and after presolve", false);
   add_parameter(presolve, "STOP_AFTER_PRESOLVE", "whether to abort PIPS after presolve", false);
   add_parameter(presolve, "PRESOLVE_RESET_FREE_VARIABLES",
         "whether to reset free variables' bounds after presolve (given the row implying these bounds was not removed)", false);
   add_parameter(presolve, "PRESOLVE_TRANSFROM_INEQUALITIES_INTO_EQUALITIES",
         "whether to transform inequalities into equalities at the end of presolve", false);

   add_parameter(output, "PRESOLVE_VERBOSITY", "verbosity of log output of presolve", 1, 0);

   /* turn respective presolvers on/off */
   add_parameter(presolve, "PRESOLVE_BOUND_STRENGTHENING", "whether to enable the bound strengthening presolver", true);
   add_parameter(presolve, "PRESOLVE_PARALLEL_ROWS", "whether to enable the parallel rows presolver", true);
   add_parameter(presolve, "PRESOLVE_PARALLEL_COLUMNS", "whether to enable the parallel columns presolver", true);
   add_parameter(presolve, "PRESOLVE_COLUMN_FIXATION", "whether to enable the column fixation presolver", true);
   add_parameter(presolve, "PRESOLVE_SINGLETON_ROWS", "whether to enable the singleton rows presolver", true);
   add_parameter(presolve, "PRESOLVE_SINGLETON_COLUMNS", "whether to enable the singleton columns presolver", true);
   add_parameter(presolve, "PRESOLVE_PERMUTATION", "whether to enable the permutation presolver", true);
   add_parameter(presolve, "PRESOLVE_DUAL_TIGHTENING", "whether to enable the dual bound tightening presolver", true);
   add_parameter(presolve, "PRESOLVE_LINEAR_DEPENDENCIES", "whether to enable the linear dependencies presolver", true);
   add_parameter(presolve, "PRESOLVE_AGGREGATION", "whether to enable the aggregation presolver", true);

   // BOUND STRENGTHENING
   add_parameter(presolve, "PRESOLVE_BOUND_STR_MAX_ITER", "maximal number of bound strengthening rounds per presolve round", 2, 0);
   add_parameter(presolve, "PRESOLVE_BOUND_STR_NUMERIC_LIMIT_ENTRY", "minimal entry to divide by in order to derive a bound", 1e-7, 0.0);
   add_parameter(presolve, "PRESOLVE_BOUND_STR_MAX_PARTIAL_ACTIVITY", "maximal partial activity to be divided to derive a bound",
         std::numeric_limits<double>::max(), 0.0);
   add_parameter(presolve, "PRESOLVE_BOUND_STR_NUMERIC_LIMIT_BOUNDS",
         "maximum absolute value of newly found bound in block matrix to be accepted by bounds strengthening presolver", 1e12, 1.0);
   add_parameter(presolve, "PRESOLVE_MAX_BOUND_ACCEPTED",
         "maximal absolute value of newly found bound to be propagated on the row by bounds strengthening presolver", 1e10, 1.0);

   // COLUMN FIXATION
   add_parameter(presolve, "PRESOLVE_COLUMN_FIXATION_MAX_FIXING_IMPACT", "maximal impact column fixing can have on the problem (currently ub-lb)",
         1e-12, 0.0);

   // MODEL CLEANUP
   add_parameter(presolve, "PRESOLVE_MODEL_CLEANUP_MIN_MATRIX_ENTRY", "maximal absolute value of a matrix entry that is removed from the problem",
         1e-10, 0.0);
   add_parameter(presolve, "PRESOLVE_MODEL_CLEANUP_MAX_MATRIX_ENTRY_IMPACT",
         "maximal absolute value of a matrix entry that is removed from the problem due to having low impact", 1e-3, 0.0);
   add_parameter(presolve, "PRESOLVE_MODEL_CLEANUP_MATRIX_ENTRY_IMPACT_FEASDIST",
         "maximal fraction between absolute value of matrix entry, multiplied by corresponding variables domain width and number of nonzeros in "
         "row, and feastol to remove the matrix entry due to having a low impact",
         1e-2, 0.0);

   // PARALLEL COLUMNS
   add_parameter(presolve, "PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES", "tolerance for considering entries in two different columns to be equal",
         1e-8, 0.0);

   // PARALLEL ROWS
   add_parameter(
         presolve, "PRESOLVE_PARALLEL_ROWS_TOL_COMPARE_ENTRIES", "tolerance for considering entries in two different rows to be equal", 1e-8, 0.0);

   // track row/col through presolve
   add_parameter(presolve, "PRESOLVE_TRACK_ROW", "whether to track a row through presolve", false);
   add_parameter(presolve, "PRESOLVE_TRACK_COL", "whether to track a column through presolve", false);
   /* the row */
   add_parameter(presolve, "PRESOLVE_TRACK_ROW_INDEX", "the index of the row to track", -1);
   add_parameter(presolve, "PRESOLVE_TRACK_ROW_NODE", "the node of the row to track", -1);
   add_parameter(presolve, "PRESOLVE_TRACK_ROW_SYSTEM", "the system of the row", std::string("equalities"),
         {{"equalities", "equality system"}, {"inequalities", "inequality system"}});
   add_parameter(presolve, "PRESOLVE_TRACK_ROW_LINKING", "whether the row to track is in the linking part", false);
   /* the column */
   add_parameter(presolve, "PRESOLVE_TRACK_COL_INDEX", "the index of the column to track", -1);
   add_parameter(presolve, "PRESOLVE_TRACK_COL_NODE", "the node of the column to track", -1);

   add_parameter(presolve, "PRESOLVE_SINGLETON_COLUMNS_MAX_ROUNDS", "maximum removal rounds in the singleton column presolver", 2, 0);
   add_parameter(presolve, "PRESOLVE_SINGLETON_ROWS_MAX_ROUNDS", "maximum removal rounds in the singleton row presolver", 2, 0);

   // POSTSOLVE
   add_parameter(postsolve, "POSTSOLVE", "whether to apply postsolve", true);
   add_parameter(postsolve, "POSTSOLVE_TOLERANCE", "tolerance used for checking residuals after postsolve", feastol * 1e2, 0.0);
   add_parameter(
         postsolve, "POSTSOLVE_PRINT_RESIDS", "whether to print the residuals before and after unscaling and before and after postsolve", true);
}

void PIPSIPMppOptions::adjust_options() {
   if (get_param<bool>("HIERARCHICAL").get_value()) {
      set_param_if_unset("SC_COMPUTE_BLOCKWISE", true);
      set_param_if_unset("ALLREDUCE_SCHUR_COMPLEMENT", true);
      set_param_if_unset("PRECONDITION_SPARSIFY", false);

      set_param_if_unset("GONDZIO_MAX_CORRECTORS", 5);
      set_param_if_unset("GONDZIO_STOCH_ADDITIONAL_CORRECTORS_MAX", 3);

      if (is_solver_available(SolverType::SOLVER_MA57)) {
         set_param_if_unset("LINEAR_LEAF_SOLVER", solver_option_name[SolverType::SOLVER_MA57]);
         set_param_if_unset("LINEAR_ROOT_SOLVER", solver_option_name[SolverType::SOLVER_MA57]);
         set_param_if_unset("LINEAR_SUB_ROOT_SOLVER", solver_option_name[SolverType::SOLVER_MA57]);
      }
   }

   // GONDZIO_STOCH_ADAPTIVE_LINESEARCH should be disabled if primal-dual interior point method is used
   if (pipsipmpp_options::get_string_parameter("IP_METHOD") == "primal-dual")
      set_param_if_unset("GONDZIO_STOCH_ADAPTIVE_LINESEARCH", false);

   // convert deprecated option values
   Option<std::string>& outer_solve = get_param<std::string>("OUTER_SOLVE");
   if (outer_solve.get_value().length() == 1) {
      if (outer_solve.get_value() == "0")
         outer_solve.set_value("none");
      else if (outer_solve.get_value() == "1")
         outer_solve.set_value("iterref");
      else if (outer_solve.get_value() == "2")
         outer_solve.set_value("bicgstab");
   }

   auto convert_solver_value = [](Option<std::string>& solveropt) {
      if (solveropt.get_value().length() == 1) {
         int si = std::stoi(solveropt.get_value());
         if (si >= 0 && si < (int)solver_option_name.size())
            solveropt.set_value(solver_option_name[si]);
         else
            throw std::runtime_error("Solver index " + std::to_string(si) + " out of range");
      }
   };
   convert_solver_value(get_param<std::string>("LINEAR_LEAF_SOLVER"));
   convert_solver_value(get_param<std::string>("LINEAR_ROOT_SOLVER"));
   convert_solver_value(get_param<std::string>("LINEAR_SUB_ROOT_SOLVER"));

   Option<std::string>& densesolver = get_param<std::string>("LINEAR_DENSE_SOLVER");
   if (densesolver.get_value().length() == 1) {
      if (densesolver.get_value() == "0")
         densesolver.set_value("indefinite");
      else if (densesolver.get_value() == "1")
         densesolver.set_value("saddle");
      else if (densesolver.get_value() == "2")
         densesolver.set_value("psd");
   }

   Option<std::string>& regstrategy = get_param<std::string>("REGULARIZATION_STRATEGY");
   if (regstrategy.get_value().length() == 1) {
      if (regstrategy.get_value() == "0")
         regstrategy.set_value("ipopt");
      else if (regstrategy.get_value() == "1")
         regstrategy.set_value("friedlander");
   }
}

void PIPSIPMppOptions::reset() {
   for (auto& opt : int_options)
      opt.second.reset();
   for (auto& opt : bool_options)
      opt.second.reset();
   for (auto& opt : double_options)
      opt.second.reset();
   for (auto& opt : string_options)
      opt.second.reset();
}

bool PIPSIPMppOptions::identifier_exists(const std::string& identifier, Type& type) {
   if (int_options.find(identifier) != int_options.end()) {
      type = integer;
      return true;
   }
   if (bool_options.find(identifier) != bool_options.end()) {
      type = boolean;
      return true;
   }
   if (double_options.find(identifier) != double_options.end()) {
      type = real;
      return true;
   }
   if (string_options.find(identifier) != string_options.end()) {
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
         std::cout << "Failed to open options file \"" << filename << "\"\n";
         std::cout << "Using default configuration\n";
      }
      return;
   }

   std::string line;
   while (std::getline(params, line)) {
      // remove whitespace at begin of line
      line.erase(line.begin(), std::find_if(line.begin(), line.end(), [](unsigned char ch) { return !std::isspace(ch); }));

      if (line.empty())
         continue;

      // skip comment lines
      if (line.size() > 1 && line[0] == '#')
         continue;
      if (line.size() > 2 && line[0] == '/' && line[1] == '/')
         continue;

      load_option_from_line(line);
   }
}

void PIPSIPMppOptions::load_option_from_line(const std::string& line) {
   std::string identifier;
   std::string value;
   Type type;

   std::istringstream iss(line);
   if (!(iss >> identifier >> value)) {
      /* some error while reading that line occurred */
      throw std::runtime_error("Could not read identifier and value from line \"" + line + "\"");
   }

   for (auto& c : identifier)
      c = toupper(c);

   if (!identifier_exists(identifier, type))
      throw std::runtime_error("Unknown identifier " + identifier);

   switch (type) {
   case integer:
      set_param(identifier, std::stoi(value));
      break;
   case real:
      set_param(identifier, std::stod(value));
      break;
   case boolean:
      for (auto& c : value)
         c = tolower(c);
      if (value == "true" || value == "t" || value == "yes" || value == "y" || value == "1")
         set_param(identifier, true);
      else if (value == "false" || value == "f" || value == "no" || value == "n" || value == "0")
         set_param(identifier, false);
      else
         throw std::runtime_error("Cannot interpret value " + value + " for parameter " + identifier + " as boolean");
      break;
   case string:
      for (auto& c : value)
         c = tolower(c);
      set_param(identifier, value);
      break;
   default:
      throw std::runtime_error("Unexpected option type");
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
   // for each category, sort options by name and remember type
   std::array<std::map<std::string, Type>, misc + 1> optnames;
   for (const auto& o : bool_options) {
      int categ = (int)o.second.get_category();
      assert(categ >= 0 && categ < (int)optnames.size());
      assert(!optnames[categ].count(o.first));
      optnames[categ][o.first] = boolean;
   }
   for (const auto& o : int_options) {
      int categ = (int)o.second.get_category();
      assert(categ >= 0 && categ < (int)optnames.size());
      assert(!optnames[categ].count(o.first));
      optnames[categ][o.first] = integer;
   }
   for (const auto& o : double_options) {
      int categ = (int)o.second.get_category();
      assert(categ >= 0 && categ < (int)optnames.size());
      assert(!optnames[categ].count(o.first));
      optnames[categ][o.first] = real;
   }
   for (const auto& o : string_options) {
      int categ = (int)o.second.get_category();
      assert(categ >= 0 && categ < (int)optnames.size());
      assert(!optnames[categ].count(o.first));
      optnames[categ][o.first] = string;
   }

   for (int categ = output; categ <= misc; ++categ) {
      if (categ != output)
         out << std::endl;

      assert(!category_name[categ].empty()); // every category name should have been initialized
      out << "### " << category_name[categ] << std::endl << std::endl;

      out << "| Name | Default | Range | Type | Description |" << std::endl;
      out << "| :--- | ------: | ----: | ---- | :---------- |" << std::endl;

      for (const auto& on : optnames[categ]) {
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
                  if (p.second.rfind("deprecated", 0) == 0)
                     continue;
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
            out << " | integer | ";

            // create description
            descr << o.get_description();
            for (const auto& p : possible) {
               if (p.second.rfind("deprecated", 0) == 0)
                  continue;
               descr << "; " << p.first << ": " << p.second;
            }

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
                  if (p.second.rfind("deprecated", 0) == 0)
                     continue;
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
            for (const auto& p : possible) {
               if (p.second.rfind("deprecated", 0) == 0)
                  continue;
               descr << "; " << p.first << ": " << p.second;
            }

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
            out << '|';
            if (!possible.empty()) {
               bool first = true;
               for (const auto& p : possible) {
                  if (p.second.rfind("deprecated", 0) == 0)
                     continue;
                  out << (first ? " " : ", ") << p.first;
                  first = false;
               }
            }

            // print type
            out << " | string | ";

            // create description
            descr << o.get_description();
            for (const auto& p : possible) {
               if (p.second.rfind("deprecated", 0) == 0)
                  continue;
               descr << "; " << p.first << ": " << p.second;
            }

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
}

void adjust_options() {
   PIPSIPMppOptions::getInstance().adjust_options();
}

void reset() {
   PIPSIPMppOptions::getInstance().reset();
}

void set_options(const std::string& opt_file) {
   return PIPSIPMppOptions::getInstance().load_options_from_file(opt_file);
}

void set_option(const std::string& opt_setting) {
   return PIPSIPMppOptions::getInstance().load_option_from_line(opt_setting);
}

void print_modified_options(std::ostream& out) {
   PIPSIPMppOptions::getInstance().print_modified_options(out);
}

void print_options_docu(std::ostream& out) {
   PIPSIPMppOptions::getInstance().print_options_docu(out);
}

const std::string& get_string_parameter_value_description(const std::string& identifier) {
   const Option<std::string>& opt = get_option<std::string>(identifier);
   assert(!opt.get_possible_values().empty());
   for (const auto& p : opt.get_possible_values())
      if (p.first == opt.get_value())
         return p.second;
   throw std::runtime_error("ERROR in get_string_parameter_value_description() for " + identifier);
}

SolverType get_solvertype_parameter(const std::string& identifier) {
   const std::string name = get_string_parameter(identifier);
   for (size_t idx = 0; idx < solver_option_name.size(); ++idx)
      if (solver_option_name[idx] == name)
         return (SolverType)idx;
   throw std::runtime_error("Unknown solver name " + name);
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

   std::stringstream ss;
   ss << "Value " << val << " not valid for option " << name << "; possible values are";
   for (const std::pair<T, std::string>& pval : possiblevals)
      ss << ' ' << pval.first;
   throw std::runtime_error(ss.str());
}

template <>
void Option<std::string>::check_value_valid(const std::string& val) const {
   if (possiblevals.empty())
      return;
   for (const std::pair<std::string, std::string>& pval : possiblevals)
      if (pval.first == val)
         return;

   std::stringstream ss;
   ss << "Value " << val << " not valid for option " << name << "; possible values are";
   for (const std::pair<std::string, std::string>& pval : possiblevals)
      ss << ' ' << pval.first;
   throw std::runtime_error(ss.str());
}
} // namespace pipsipmpp_options
