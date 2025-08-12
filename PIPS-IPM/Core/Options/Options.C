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
   add_parameter("SCALER_OUTPUT", "", true);

   /// INTERIOR-POINT ALGORITHM
   add_parameter("IP_ACCURACY_REDUCED", "", false);
   add_parameter("IP_PRINT_TIMESTAMP", "", true);
   add_parameter("IP_STEPLENGTH_CONSERVATIVE", "", false);
   add_parameter("IPM_PRINT_LINEAR_SYSTEM_DIAGONAL_STATISTICS", "", false);
   add_parameter("IPM_MAX_ITER", "", 300);
   add_parameter("IPM_TIMELIMIT", "", -1.0);

   /// GONDZIO SOLVER
   add_parameter("GONDZIO_MAX_CORRECTORS", "maximum of Gondzio correctors computed", 3);

   /// SOLVER CONTROLS

   /// ERROR ABSORBTION / ITERATIVE REFINEMENT
   // - 0:no error absorption (OOQP works just fine)
   // - 1:iterative refinement (used when error absorption is
   //     also done at a lower level, for example in the solve with
   //     the dense Schur complement)
   // - 2:BiCGStab with the factorization as preconditioner
   add_parameter("OUTER_SOLVE", "controls the type of error absorption at the outer level of the linear system", 0);
   add_parameter("OUTER_SOLVE_REFINE_ORIGINAL_SYSTEM", "", true);

   // - 0: no error correction
   // - 1: iter. refin.
   // - 2: BiCGStab
   add_parameter(
         "INNER_SC_SOLVE", "controls the type of error absorption/correction at the inner level when solving with the dense Schur complement", 0);

   /// OUTER BIGCSTAB
   add_parameter("OUTER_BICG_TOL", "", 1e-10);
   add_parameter("OUTER_BICG_EPSILON", "", 1e-15);

   add_parameter("OUTER_BICG_DYNAMIC_TOL", "", true);
   add_parameter("OUTER_BICG_PRINT_STATISTICS", "", false);

   add_parameter("OUTER_BICG_MAX_ITER", "", 75);
   add_parameter("OUTER_BICG_MAX_NORMR_DIVERGENCES", "", 4);
   add_parameter("OUTER_BICG_MAX_STAGNATIONS", "", 4);

   add_parameter("XYZS_SOLVE_PRINT_RESISDUAL", "", false);

   /// REGULARIZATION FOR LINEAR SYSTEM
   add_parameter("REGULARIZATION", "", false);

   add_parameter("REGULARIZATION_INITIAL_PRIMAL", "", 1e-10);
   add_parameter("REGULARIZATION_INITIAL_DUAL_Y", "", -1e-10);
   add_parameter("REGULARIZATION_INITIAL_DUAL_Z", "", -1e-10);

   add_parameter("REGULARIZATION_MIN_PRIMAL", "", 1e-20);
   add_parameter("REGULARIZATION_MIN_DUAL", "", -1e-20);
}
} // namespace options
