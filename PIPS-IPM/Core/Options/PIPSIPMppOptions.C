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
      /* initialize base class options first (QpGenOptions) */
      Options::getInstance();

      /* now override with own set of options */
      setDefaults();
   }

   void PIPSIPMppOptions::setDefaults() {
      // GENERAL
      add_parameter("PRINT_TREESIZES_ON_READ", "", false);
      add_parameter("SILENT", "suppress some of the output", false);

      // SCALER
      add_parameter("SCALER_OUTPUT", "", true);

      // LINEAR SOLVERS
      assert(solvers_available.size() > 1);

      const SolverType default_solver = solvers_available[0];

      add_parameter("LINEAR_LEAF_SOLVER", "", (int)default_solver);
      add_parameter("LINEAR_ROOT_SOLVER", "", (int)default_solver);
      add_parameter("LINEAR_SUB_ROOT_SOLVER", "", (int)default_solver);

      add_parameter("LINEAR_DENSE_SOLVER", "", (int)SolverTypeDense::SOLVER_DENSE_SYM_INDEF);

      add_parameter("PARDISO_FOR_GLOBAL_SC", "", true);
      add_parameter("PARDISO_SPARSE_RHS_LEAF", "", false);
      /* -1 is choose default */
      add_parameter("PARDISO_SYMB_INTERVAL", "", -1);
      add_parameter("PARDISO_PIVOT_PERTURBATION", "", -1);
      add_parameter("PARDISO_NITERATIVE_REFINS", "", -1);
      add_parameter("PARDISO_PIVOT_PERTURBATION_ROOT", "", -1);
      add_parameter("PARDISO_NITERATIVE_REFINS_ROOT", "", -1);

      add_parameter("LINEARSOLVER_ROOT_VERBOSE", "", 0);
      add_parameter("LINEARSOLVER_LEAF_VERBOSE", "", 0);

      // Schur Complement Computation
      // PRECONDITIONERS
      add_parameter("SC_COMPUTE_BLOCKWISE", "", false);
      add_parameter("PRECONDITION_DISTRIBUTED", "", false);
      add_parameter("PRECONDITION_SPARSE", "", false);

      add_parameter("SC_BLOCKWISE_BLOCKSIZE_MAX", "", 20);

      // HIERARCHICAL APPROACH
      add_parameter("HIERARCHICAL", "", false);
      add_parameter("HIERARCHICAL_APPLY_SPLIT", "", true);
      add_parameter("HIERARCHICAL_TESTING", "", false);
      add_parameter("HIERARCHICAL_PRINT_HIER_DATA", "", false);
      add_parameter("HIERARCHICAL_MOVE_A0_TO_DENSE_LAYER", "", false);
      add_parameter("HIERARCHICAL_FORCE_N_SUBROOTS", "", -1);

      /* this will render SC_BLOCKSIZE_HIERARCHICAL obsolete but might consume big amounts of memory and
       * might fail if columns * length columns is too big (stroage allocation might fail)
       */
      add_parameter(
            "SC_HIERARCHICAL_COMPUTE_BLOCKWISE", "should all columns be computed at once when computing the hierarchical schur complements?", true);

      add_parameter("SC_BLOCKSIZE_HIERARCHICAL", "columns to solve for at once when computing the hierarchical schur complements", 20);

      add_parameter("HIERARCHICAL_APPROACH_N_LAYERS", "1: only dense border, 2: dense border + 1 additional layer, ...", 2);

      // SCHUR COMPLEMENT
      add_parameter("ALLREDUCE_SCHUR_COMPLEMENT", "should the Schur complement be allreduced to all processes or to a single one?", false);
      // GONDZIO SOLVERS
      add_parameter("GONDZIO_STOCH_ADAPTIVE_LINESEARCH", "should adaptive linesearch be applied in the GondzioStoch solvers?", false);
      add_parameter("GONDZIO_STOCH_N_LINESEARCH", "number of linesearch points if GONDZIO adaptive linesearch enabled", 10);
      add_parameter(
            "GONDZIO_STOCH_ADDITIONAL_CORRECTORS_SMALL_VARS", "should additional corrector steps for small complementarity pairs be applied", true);
      add_parameter("GONDZIO_STOCH_ADDITIONAL_CORRECTORS_MAX",
            "how many additional steps should be applied at most (in addition to the still existing gondzio corrector limit)", 1);
      add_parameter("GONDZIO_STOCH_FIRST_ITER_SMALL_CORRECTORS", "first iteration at which to look for small corrector steps", 10);
      add_parameter("GONDZIO_STOCH_MAX_ALPHA_SMALL_CORRECTORS",
            "alpha must be lower equal to this value for the IPM to try and apply small corrector steps", 0.95);
      add_parameter("GONDZIO_STOCH_USE_DYNAMIC_CORRECTOR_SCHEDULE",
            "should the amount of Gondzio correctors be scheduled dynamically? - invalidates the max correctors setting", false);

      add_parameter("GONDZIO_STOCH_PUSH_CONVERGED_VARS_FROM_BOUND",
            "should relatively early converged variables be pushed away artificially from their bounds?", false);
      add_parameter(
            "GONDZIO_STOCH_FREQUENCY_PUSH_CONVERGED_VARS", "frequency by which converged variables should be pushed away from their bounds", 4);
      add_parameter("GONDZIO_STOCH_MU_LIMIT_PUSH_CONVERGED_VARS",
            "from which value of mu on should converged variables be pushed away from their bounds", 1e-3);

      // SOLVER CONTROLS

      // ERROR ABSORBTION / ITERATIVE REFINEMENT
      set_parameter_default("OUTER_SOLVE", 2);
      set_parameter_default("OUTER_SOLVE_REFINE_ORIGINAL_SYSTEM", false);

      set_parameter_default("INNER_SC_SOLVE", 0);

      // OUTER BIGCSTAB
      set_parameter_default("OUTER_BICG_TOL", 1e-10);
      set_parameter_default("OUTER_BICG_EPSILON", 1e-15);

      set_parameter_default("OUTER_BICG_PRINT_STATISTICS", false);

      set_parameter_default("OUTER_BICG_MAX_ITER", 75);
      set_parameter_default("OUTER_BICG_MAX_NORMR_DIVERGENCES", 4);
      set_parameter_default("OUTER_BICG_MAX_STAGNATIONS", 4);

      set_parameter_default("XYZS_SOLVE_PRINT_RESISDUAL", false);

      // REGULARIZATION FOR LINEAR SYSTEM
      set_parameter_default("REGULARIZATION", false);
      add_parameter("REGULARIZATION_VERBOSE", "", false);
      add_parameter("REGULARIZATION_STRATEGY", "0: Ipopt, 1: FriedlanderOrban", 1);

      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_PRIMAL", "", 1.0);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Y", "", 1.0);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Z", "", 1.0);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_PRIMAL_MIN", "", 1e-10);
      add_parameter("FRIEDLANDER_ORBAN_REGULARIZATION_DUAL_MIN", "", 1e-10);

      add_parameter("IPOPT_REGULARIZATION_MIN_PRIMAL", "", 1e-20);
      add_parameter("IPOPT_REGULARIZATION_MAX_PRIMAL", "", 1e40);

      add_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", "", false);

      /// MISC
      add_parameter("WRITE_ORIGINAL_PROBLEM_TO_LP", "should the original problem be written out in LP format? (requires one MPI process)", false);
      add_parameter("WRITE_PRESOLVED_PROBLEM_TO_LP",
            "should the presolved problem be written out in LP format? (requires one MPI process and presolve enabled)", false);

      setPresolveDefaults();
   }

   void PIPSIPMppOptions::setPresolveDefaults() {
      /* all presolve/postsolve constants and settings */
      // TODO : many of these need adjustments/ have to be thought about

      add_parameter("PRESOLVE_INFINITY", "", std::numeric_limits<double>::infinity());

      // STOCH PRESOLVER
      add_parameter("PRESOLVE_MAX_ROUNDS", "limit for max rounds to apply all presolvers", 2);
      add_parameter("PRESOLVE_PRINT_PROBLEM", "should the problem be written to stdout before and after presolve", false);
      add_parameter("PRESOLVE_RESET_FREE_VARIABLES",
            "should free variables' bounds be reset after presolve (given the row implying these bounds was not removed", false);
      add_parameter(
            "PRESOLVE_TRANSFROM_INEQUALITIES_INTO_EQUALITIES", "should inequalities be transformed into euqalities at the end of presolve", false);

      add_parameter("PRESOLVE_VERBOSITY", "", 1);

      /* turn respective presolvers on/off */
      add_parameter("PRESOLVE_BOUND_STRENGTHENING", "", true);
      add_parameter("PRESOLVE_PARALLEL_ROWS", "", true);
      add_parameter("PRESOLVE_PARALLEL_COLUMNS", "", true);
      add_parameter("PRESOLVE_COLUMN_FIXATION", "", true);
      add_parameter("PRESOLVE_SINGLETON_ROWS", "", true);
      add_parameter("PRESOLVE_SINGLETON_COLUMNS", "", true);
      add_parameter("PRESOLVE_PERMUTATION", "", true);
      add_parameter("PRESOLVE_DUAL_TIGHTENING", "", true);
      add_parameter("PRESOLVE_LINEAR_DEPENDENCIES", "", true);
      add_parameter("PRESOLVE_AGGREGATION", "", true);

      // BOUND STRENGTHENING
      add_parameter("PRESOLVE_BOUND_STR_MAX_ITER", "limit for rounds of bound strengthening per call of presolver", 2);
      add_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_ENTRY", "min entry to devide by in order to derive a bound", 1e-7);
      add_parameter("PRESOLVE_BOUND_STR_MAX_PARTIAL_ACTIVITY", "max activity to be divided", std::numeric_limits<double>::max());
      add_parameter("PRESOLVE_BOUND_STR_NUMERIC_LIMIT_BOUNDS", "max bounds proposed from bounds strengthening presolver", 1e12);

      // COLUMN FIXATION
      add_parameter("PRESOLVE_COLUMN_FIXATION_MAX_FIXING_IMPACT", "limit on the possible impact a column can have on the problem", 1e-12);

      // MODEL CLEANUP
      add_parameter(
            "PRESOLVE_MODEL_CLEANUP_MIN_MATRIX_ENTRY", "limit for the size of a matrix entry below which it will be removed from the problem", 1e-10);
      add_parameter("PRESOLVE_MODEL_CLEANUP_MAX_MATRIX_ENTRY_IMPACT",
            "max for the matrix entry when the impact of entry times (bux-blx) is considered", 1e-3);
      add_parameter("PRESOLVE_MODEL_CLEANUP_MATRIX_ENTRY_IMPACT_FEASDIST",
            "difference in orders between feastol and the impact of entry times (bux-blx) for an entry to get removed", 1e-2);

      // PARALLEL COLUMNS
      add_parameter("PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES", "", 1e-8);

      // PARALLEL ROWS
      add_parameter("PRESOLVE_PARALLEL_ROWS_TOL_COMPARE_ENTRIES",
            "tolerance for comparing two double values in two different rows and for them being considered equal", 1e-8);

      // PRESOLVE DATA
      add_parameter("PRESOLVE_MAX_BOUND_ACCEPTED", "absolute maximum for newly found bounds accepted by presolve", 1e10);

      // track row/col through presolve
      add_parameter("PRESOLVE_TRACK_ROW", "track a row through presolve", false);
      add_parameter("PRESOLVE_TRACK_COL", "track a column through presolve", false);
      /* the row */
      add_parameter("PRESOLVE_TRACK_ROW_INDEX", "the index of the row to track", -1);
      add_parameter("PRESOLVE_TRACK_ROW_NODE", "the node of the row to track", -1);
      add_parameter("PRESOLVE_TRACK_ROW_SYSTEM", "the system of the row: 0 for equalities, 1 for inequalities", 0);
      add_parameter("PRESOLVE_TRACK_ROW_LINKING", "row to track in linking", false);
      /* the column */
      add_parameter("PRESOLVE_TRACK_COL_INDEX", "the index of the column to track", -1);
      add_parameter("PRESOLVE_TRACK_COL_NODE", "the node of the column to track", -1);

      add_parameter("PRESOLVE_SINGLETON_COLUMNS_MAX_ROUNDS", "maximum removal rounds in the singleton column presolver", 2);
      add_parameter("PRESOLVE_SINGLETON_ROWS_MAX_ROUNDS", "maximum removal rounds in the singleton row presolver", 2);

      // POSTSOLVE
      add_parameter("POSTSOLVE", "should postsolve be applied?", true);
      add_parameter("POSTSOLVE_TOLERANCE", "tolerance used for checking residuals after postsolve", feastol * 1e2);
      add_parameter("POSTSOLVE_PRINT_RESIDS", "should the residuals before and after unscaling and before and after postsolve be printed?", true);

      /// FILTER
      add_parameter("FILTER_VERBOSE", "", false);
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
}
