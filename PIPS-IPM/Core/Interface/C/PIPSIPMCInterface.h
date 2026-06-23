#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Callback types
typedef int (*PipsFNNZ)  (void* user_data, int id, int* val);
typedef int (*PipsFMAT)  (void* user_data, int id, int* krow, int* jcol, double* M);
typedef int (*PipsFVEC)  (void* user_data, int id, double* vec, int len);
typedef int (*PipsFSCALAR)(void* user_data, int id, double* scalar);

// Status
// Based on TerminationStatus.cpp
typedef enum {
    PIPS_DID_NOT_RUN     = 0,
    PIPS_OPTIMAL         = 1,
    PIPS_INFEASIBLE      = 2,
    PIPS_UNBOUNDED       = 3,
    PIPS_ERROR           = 4,
    PIPS_SOLVED_PRESOLVE = 5,
} PipsStatus;

// Node
typedef struct {
    // Sizes
    PipsFNNZ n;       // The number of primal variables (x) for this node.
    PipsFNNZ my;      // The number of equality constraints (Ax=b) for this node.
    PipsFNNZ myl;     // The number of linking equality constraints (Bl*x_parent + Dl*x_this = bl) between this node and its parent.
    PipsFNNZ mz;      // The number of inequality constraints (Cl*x <= cupp) for this node.
    PipsFNNZ mzl;     // The number of linking inequality constraints (Dl*x_parent + El*x_this <= dl) between this node and its parent.

    // Non-zero matrices
    PipsFNNZ nnzQ;
    PipsFNNZ nnzA;
    PipsFNNZ nnzB;
    PipsFNNZ nnzBl;
    PipsFNNZ nnzC;
    PipsFNNZ nnzD;
    PipsFNNZ nnzDl;

    // Matrices
    PipsFMAT Q;
    PipsFMAT A;   // equality constraints
    PipsFMAT B;   // parent-child bonding
    PipsFMAT Bl;  // equality linking
    PipsFMAT C;   // Inequality linkings
    PipsFMAT D;   // Inequality bonding
    PipsFMAT Dl;  // Inequality linking

    // Vectors
    PipsFVEC c;       // objective
    PipsFVEC b;       // rhs equality
    PipsFVEC bl;      // rhs linking equality
    PipsFVEC clow;    // lower terminal inequality
    PipsFVEC cupp;    // upper terminal inequality
    PipsFVEC iclow;   // lower terminal inequality indicator
    PipsFVEC icupp;   // upper terminal inequality indicato
    PipsFVEC dllow;   // lower terminal linking inequality
    PipsFVEC dlupp;   // upper terminal linking inequality
    PipsFVEC idllow;
    PipsFVEC idlupp;
    PipsFVEC xlow;    // lower terminal variables
    PipsFVEC xupp;    // upper terminal variables
    PipsFVEC ixlow;   // lower terminal variables indicator
    PipsFVEC ixupp;   // upper terminal variables indicator
    PipsFVEC ixtyp;   // variable type (continuous, integer)

    PipsFSCALAR objconst; // objective constant

    void* user_data;  // user data given for each callback
} PipsNodeCallbacks;

// Tree
void* pips_tree_create  (int num_blocks,
                          const PipsNodeCallbacks* root_cb,
                          const PipsNodeCallbacks* block_cb);
void  pips_tree_destroy (void* tree);

// Solver
void*      pips_solver_create  (void* tree, const char* options_file);
void       pips_solver_destroy (void* solver);
PipsStatus pips_solve          (void* solver);

// ------------------ Results -------------------------------------------

// MVP
double pips_get_objective   (void* solver);
int    pips_get_primal      (void* solver, double** out, int* size);
int    pips_get_dual_eq     (void* solver, double** out, int* size);
int    pips_get_dual_ineq   (void* solver, double** out, int* size);

// Additional
int pips_get_dual_var_bounds    (void* solver, double** out, int* size);
int pips_get_equality_values    (void* solver, double** out, int* size);
int pips_get_inequality_values  (void* solver, double** out, int* size);
// ----------------------------------------------------------------------

// Solver option setters. Each forwards to the typed C++ options API; use the
// setter matching how the option was registered (bool / int / double / string).
//   bool   e.g. PRESOLVE, POSTSOLVE
//   int    e.g. OUTER_SOLVE, MAX_ITER (see PIPSIPMppOptions)
//   double e.g. OUTER_BICG_EPSILON and other tolerances
//   string e.g. SCALER
// Return 0 on success.
int pips_set_bool_option  (const char* name, int value);
int pips_set_int_option   (const char* name, int value);
int pips_set_double_option(const char* name, double value);
int pips_set_string_option(const char* name, const char* value);

#ifdef __cplusplus
}
#endif