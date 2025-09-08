/*
 * QpGenOptions.h
 *
 *  Created on: 01.07.2020
 *      Author: bzfkempk
 */

#include "Options.h"

namespace options {
Options::Options() {
   /* initializes base class options first ny calling base class default constructor */
   AbstractOptions::get_instance();
   /* override with own set of options */
   setDefaults();
}

void Options::setDefaults() {
   /// SCALER
   add_parameter("SCALER_OUTPUT", "whether scaler should print ratios after scaling", true);

   /// INTERIOR-POINT ALGORITHM
   add_parameter("IP_ACCURACY_REDUCED", "whether to use reduced termination tolerance (mu and residual) for interior point method", false);
   add_parameter("IP_PRINT_TIMESTAMP", "whether to print timestamp when reporting interior point status", true);
   add_parameter(
         "IP_STEPLENGTH_CONSERVATIVE", "whether to use a more conservative steplength heuristic (smaller steplength_factor and gamma_f)", false);
   add_parameter("IPM_PRINT_LINEAR_SYSTEM_DIAGONAL_STATISTICS", "whether to print statistics on diagonal of linear system", false);
   add_parameter("IPM_MAX_ITER", "iteration limit for interior point method", 300);
   add_parameter("IPM_TIMELIMIT", "time limit in seconds for interior point method, or -1 for no limit", -1.0);

   /// GONDZIO SOLVER
   add_parameter("GONDZIO_MAX_CORRECTORS", "limit on number of computed Gondzio correctors", 3);

   /// SOLVER CONTROLS

   /// ERROR ABSORBTION / ITERATIVE REFINEMENT
   // - 0:no error absorption (OOQP works just fine)
   // - 1:iterative refinement (used when error absorption is
   //     also done at a lower level, for example in the solve with
   //     the dense Schur complement)
   // - 2:BiCGStab with the factorization as preconditioner
   add_parameter("OUTER_SOLVE", "controls the type of error absorption at the outer level of the linear system", 0);
   add_parameter("OUTER_SOLVE_REFINE_ORIGINAL_SYSTEM",
         "whether to compute residuals for the original instead of the regularized system for refinement at the outer level", true);

   // - 0: no error correction
   // - 1: iter. refin.
   // - 2: BiCGStab
   add_parameter(
         "INNER_SC_SOLVE", "controls the type of error absorption/correction at the inner level when solving with the dense Schur complement", 0);

   /// OUTER BIGCSTAB
   add_parameter("OUTER_BICG_TOL", "BiCGStab tolerance if OUTER_BICG_DYNAMIC_TOL is disabled", 1e-10);
   add_parameter("OUTER_BICG_EPSILON", "minimal convergence tolerance for BiCGStab", 1e-15);

   add_parameter("OUTER_BICG_DYNAMIC_TOL", "whether to choose BiCGStab tolerance dynamically (according to iteration number)", true);
   add_parameter("OUTER_BICG_PRINT_STATISTICS", "whether to print BiCGStab statistics (system and residual norms)", false);

   add_parameter("OUTER_BICG_MAX_ITER", "limit on BiCGStab iterations", 75);
   add_parameter("OUTER_BICG_MAX_NORMR_DIVERGENCES",
         "number of consecutive BiCGStab iterations without improvement in residual norm; BiCGStab stops with DIVERGED status if this is reached", 4);
   add_parameter("OUTER_BICG_MAX_STAGNATIONS",
         "number of consecutive BiCGStab iterations with tiny step length (determined by OUTER_BICG_EPSILON); BiCGStab stops with STAGNATION "
         "status if this is reached",
         4);

   add_parameter("XYZS_SOLVE_PRINT_RESISDUAL", "whether to print residuals in XYZS solve", false);

   add_parameter("REGULARIZATION", "whether to apply regularization to the linear system", false);

   add_parameter("REGULARIZATION_INITIAL_PRIMAL", "", 1e-10);
   add_parameter("REGULARIZATION_INITIAL_DUAL_Y", "", -1e-10);
   add_parameter("REGULARIZATION_INITIAL_DUAL_Z", "", -1e-10);

   add_parameter("REGULARIZATION_MIN_PRIMAL", "", 1e-20);
   add_parameter("REGULARIZATION_MIN_DUAL", "", -1e-20);
}
} // namespace options
