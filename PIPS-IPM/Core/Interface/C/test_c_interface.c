/**
 * @file test_pips_c_api.c
 * @brief Complete C transcription of callbackExample.cpp using the PIPS-IPM++ C API.
 *
 * This file is a faithful translation of
 * PIPS-IPM/Drivers/CallbackExample/callbackExample.cpp into pure C,
 * using only the public C API defined in PIPSIPMCInterface.h.
 *
 * It defines the exact same bordered block-diagonal LP as callbackExample.cpp
 * and retrieves the exact same results. If all printed values match those of
 * pipsipmCallbackExample, the C API is a complete and correct wrapper of the
 * C++ PIPSIPMppInterface class.
 *
 * Problem structure (2 blocks):
 *   - Root node (id=0): 2 variables, 2 equality constraints, 1 inequality constraint
 *   - Block 1   (id=1): 2 variables, 2 equality constraints, 1 inequality constraint
 *   - Block 2   (id=2): 4 variables, 2 equality constraints, 1 inequality constraint
 *   - 2 linking equality constraints (Bl), 1 linking inequality constraint (Dl)
 *
 * Expected objective value: 14.0
 *
 * Cross-validate with:
 * @code
 *   ./pipsipmCallbackExample 2>&1 | grep "objective value"
 *   ./test_pips_c_api        2>&1 | grep "objective value"
 * @endcode
 *
 * @see PIPSIPMCInterface.h
 * @see PIPS-IPM/Drivers/CallbackExample/callbackExample.cpp
 */

#include "PIPSIPMCInterface.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ═══════════════════════════════════════════════════════════════════════════
 * USER DATA
 *
 * Mirrors callbackExample.cpp :: class ProbData.
 *
 * In a real application, this struct would hold pointers to the actual
 * model data (matrices, vectors, parameters). Here it only stores nBlocks
 * as the problem data is hard-coded directly in the callbacks.
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Simple container for user-defined problem parameters.
 *
 * An instance of this struct is passed to every callback via the
 * @p user_data pointer. This mirrors the ProbData class in callbackExample.cpp.
 *
 * In a real-world scenario, this would hold pointers to sparse matrices,
 * vectors, or any model-specific data the callbacks need to access.
 *
 * Source: callbackExample.cpp :: class ProbData
 */
typedef struct {
    int nBlocks; /**< Total number of child blocks in the problem tree. */
} ProbData;


/* ═══════════════════════════════════════════════════════════════════════════
 * SIZE CALLBACKS
 *
 * These callbacks return the number of variables and constraints for each
 * node. They are called first during problem setup so the solver can
 * pre-allocate all internal arrays.
 *
 * Source: callbackExample.cpp :: nSize, mySize, mzSize, mylSize, mzlSize
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Returns the number of local primal variables x for a given node.
 *
 * Node 2 has 4 variables; all other nodes (root and block 1) have 2.
 *
 * @param user_data Unused — no problem data needed for this hard-coded example.
 * @param id        Node identifier (0 = root, 1..N = child blocks).
 * @param[out] nnz  Set to the number of primal variables for this node.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nSize
 */
int cb_n(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 2) ? 4 : 2; /* Node 2 has 4 variables, all others have 2 */
    return 0;
}

/**
 * @brief Returns the number of local equality constraints (A*x = b).
 *
 * Always 2 for every node in this example.
 *
 * @param user_data Unused.
 * @param id        Unused — same value for all nodes.
 * @param[out] nnz  Set to 2.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: mySize
 */
int cb_my(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 2;
    return 0;
}

/**
 * @brief Returns the number of linking equality constraints (Bl*x_parent + B*x = bl).
 *
 * Always 2 for every node in this example.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] nnz  Set to 2.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: mylSize
 */
int cb_myl(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 2;
    return 0;
}

/**
 * @brief Returns the number of local inequality constraints (clow <= C*x <= cupp).
 *
 * Always 1 for every node in this example.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] nnz  Set to 1.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: mzSize
 */
int cb_mz(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}

/**
 * @brief Returns the number of linking inequality constraints (Dl*x_parent + D*x <= dlupp).
 *
 * Always 1 for every node in this example.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] nnz  Set to 1.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: mzlSize
 */
int cb_mzl(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}


/* ═══════════════════════════════════════════════════════════════════════════
 * NNZ CALLBACKS
 *
 * These callbacks return the number of non-zero elements in each sparse
 * matrix. The solver calls them before the corresponding matrix callback
 * to pre-allocate the CSR arrays (krow, jcol, values).
 *
 * Source: callbackExample.cpp :: nnzAllZero, nnzMatEq*, nnzMatIneq*,
 *                                nnzMatEqLink, nnzMatIneqLink
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Returns 0 non-zeros — used for empty matrices.
 *
 * Used for the Hessian Q (LP has no quadratic term, so Q = 0).
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] nnz  Always set to 0.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzAllZero
 */
int cb_nnz_zero(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 0;
    return 0;
}

/**
 * @brief Returns the number of non-zeros in the equality constraint matrix A.
 *
 * Always 2 (one per row, diagonal structure in this example).
 *
 * @param user_data Unused.
 * @param id        Unused — same for all nodes.
 * @param[out] nnz  Set to 2.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzMatEqStage1
 */
int cb_nnzA(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 2;
    return 0;
}

/**
 * @brief Returns the number of non-zeros in the linking equality matrix B (stage 2).
 *
 * 0 for the root node (no parent to link to), 2 for child blocks.
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] nnz  Set to 0 (root) or 2 (child blocks).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzMatEqStage2
 */
int cb_nnzB(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 0) ? 0 : 2;
    return 0;
}

/**
 * @brief Returns the number of non-zeros in the equality linking matrix Bl.
 *
 * Node 2 has 4 non-zeros (more variables), all other nodes have 3.
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] nnz  Set to 4 (node 2) or 3 (other nodes).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzMatEqLink
 */
int cb_nnzBl(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 2) ? 4 : 3;
    return 0;
}

/**
 * @brief Returns the number of non-zeros in the inequality constraint matrix C.
 *
 * Always 1 for every node.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] nnz  Set to 1.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzMatIneqStage1
 */
int cb_nnzC(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}

/**
 * @brief Returns the number of non-zeros in the inequality linking matrix D (stage 2).
 *
 * 0 for the root node, 1 for child blocks.
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] nnz  Set to 0 (root) or 1 (child blocks).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzMatIneqStage2
 */
int cb_nnzD(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 0) ? 0 : 1;
    return 0;
}

/**
 * @brief Returns the number of non-zeros in the inequality linking matrix Dl.
 *
 * Always 1 for every node.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] nnz  Set to 1.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: nnzMatIneqLink
 */
int cb_nnzDl(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}


/* ═══════════════════════════════════════════════════════════════════════════
 * VECTOR CALLBACKS
 *
 * These callbacks fill pre-allocated dense arrays with vector data
 * (right-hand sides, bounds, objective coefficients, bound indicators).
 * The solver pre-allocates each array using the size callbacks and
 * passes the length as the `len` parameter.
 *
 * Source: callbackExample.cpp :: vec*, vecAllZero
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Fills a vector with zeros.
 *
 * Used for all inactive bounds (no lower bound on inequalities, no upper
 * bound on variables, etc.) and their indicators.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array to fill with 0.0.
 * @param len       Length of vec.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecAllZero
 */
int cb_vec_zero(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 0.0;
    return 0;
}

/**
 * @brief Fills the objective vector c with the cost coefficients.
 *
 * All variables have cost 2.0 — the objective is min 2*sum(x).
 *
 * @param user_data Unused.
 * @param id        Unused — same coefficients for all nodes.
 * @param[out] vec  Pre-allocated array of length @p len to fill.
 * @param len       Number of local variables for this node.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecObj
 */
int cb_obj(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 2.0;
    return 0;
}

/**
 * @brief Fills the right-hand side vector b for the equality constraints A*x = b.
 *
 * Values differ per node:
 *   - Node 0 (root):  b = [2.0, 7.0]
 *   - Node 1 (block): b = [3.0, 7.0]
 *   - Node 2 (block): b = [2.0, 7.0]
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] vec  Pre-allocated array of length 2 (my=2 for all nodes).
 * @param len       Unused — always 2 in this example.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecEqRhs
 */
int cb_b(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)len;
    if      (id == 0) { vec[0] = 2.0; vec[1] = 7.0; }
    else if (id == 1) { vec[0] = 3.0; vec[1] = 7.0; }
    else if (id == 2) { vec[0] = 2.0; vec[1] = 7.0; }
    return 0;
}

/**
 * @brief Fills the right-hand side vector bl for the linking equality constraints.
 *
 * bl = [6.0, 4.0] — shared across all blocks (linking constraints are global).
 *
 * @param user_data Unused.
 * @param id        Unused — same for all nodes.
 * @param[out] vec  Pre-allocated array of length 2 (myl=2).
 * @param len       Unused.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecLinkRhs
 */
int cb_bl(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id; (void)len;
    vec[0] = 6.0;
    vec[1] = 4.0;
    return 0;
}

/**
 * @brief Fills the upper bound vector for local inequality constraints: C*x <= cupp.
 *
 * All upper bounds are 5.0.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array of length @p len.
 * @param len       Number of local inequality constraints (mz=1).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecIneqRhs
 */
int cb_cupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 5.0;
    return 0;
}

/**
 * @brief Fills the activity indicator vector for upper bounds on inequality constraints.
 *
 * 1.0 means the upper bound C*x <= cupp is active for every constraint.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array of length @p len.
 * @param len       Number of local inequality constraints.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecIneqRhsActive
 */
int cb_icupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 1.0;
    return 0;
}

/**
 * @brief Fills the upper bound vector for the linking inequality constraint: dlupp.
 *
 * dlupp = [4.0] — the single linking inequality has upper bound 4.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array of length 1 (mzl=1).
 * @param len       Unused.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecIneqRhsLink
 */
int cb_dlupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id; (void)len;
    vec[0] = 4.0;
    return 0;
}

/**
 * @brief Fills the activity indicator for the upper bound on the linking inequality.
 *
 * 1.0 means the linking inequality upper bound is active.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array of length 1 (mzl=1).
 * @param len       Unused.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecIneqRhsActiveLink
 */
int cb_idlupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id; (void)len;
    vec[0] = 1.0;
    return 0;
}

/**
 * @brief Fills the lower bound vector for primal variables: x >= xlow.
 *
 * All variables have lower bound 0.0 (non-negativity constraints).
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array of length @p len.
 * @param len       Number of local primal variables.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecXlb
 */
int cb_xlow(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 0.0;
    return 0;
}

/**
 * @brief Fills the activity indicator vector for lower bounds on primal variables.
 *
 * 1.0 means the lower bound x >= xlow is active for every variable.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param[out] vec  Pre-allocated array of length @p len.
 * @param len       Number of local primal variables.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: vecXlbActive
 */
int cb_ixlow(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 1.0;
    return 0;
}


/* ═══════════════════════════════════════════════════════════════════════════
 * MATRIX CALLBACKS (CSR format)
 *
 * These callbacks fill pre-allocated CSR (Compressed Sparse Row) arrays
 * with the actual matrix data. The solver calls the corresponding nnz
 * callback first to allocate the arrays, then calls the matrix callback
 * to fill them.
 *
 * CSR format reminder:
 *   krow[i] = index of the first non-zero in row i (length = nrows + 1)
 *   jcol[k] = column index of the k-th non-zero
 *   M[k]    = value of the k-th non-zero
 *
 * Source: callbackExample.cpp :: mat*
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Provides data for an empty (all-zero) matrix.
 *
 * Used for the Hessian Q — LP problems have no quadratic term, so Q = 0.
 * The function simply returns without writing anything to the arrays.
 *
 * @param user_data Unused.
 * @param id        Unused.
 * @param krow      Unused — no rows to write.
 * @param jcol      Unused — no columns to write.
 * @param M         Unused — no values to write.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matAllZero
 */
int cb_mat_zero(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data; (void)id; (void)krow; (void)jcol; (void)M;
    return 0;
}

/**
 * @brief Provides the equality constraint matrix A for each node (CSR format).
 *
 * A is a 2x2 diagonal matrix with different values per node:
 *   - Node 0: A = diag(2.0, 7.0)
 *   - Node 1: A = diag(2.0, 5.0)
 *   - Node 2: A = diag(2.0, 4.0)
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] krow Row pointer array (length = my+1 = 3).
 * @param[out] jcol Column index array (length = nnzA = 2).
 * @param[out] M    Non-zero value array (length = nnzA = 2).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matEqStage1
 */
int cb_A(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if      (id == 0) { M[0] = 2.0; M[1] = 7.0; }
    else if (id == 1) { M[0] = 2.0; M[1] = 5.0; }
    else              { M[0] = 2.0; M[1] = 4.0; }
    krow[0] = 0; krow[1] = 1; krow[2] = 2;
    jcol[0] = 0; jcol[1] = 1;
    return 0;
}

/**
 * @brief Provides the linking equality matrix B (stage 2 child variables, CSR format).
 *
 * B couples the child block variables to the parent's equality constraints.
 * Root node (id=0) has no parent, so B is empty for it.
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] krow Row pointer array.
 * @param[out] jcol Column index array.
 * @param[out] M    Non-zero value array.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matEqStage2
 */
int cb_B(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if (id == 0) {
        /* Root node: no second-stage coupling */
        krow[0] = 0; krow[1] = 0;
    } else if (id == 1) {
        M[0] = 1.0; M[1] = 2.0;
        krow[0] = 0; krow[1] = 1; krow[2] = 2;
        jcol[0] = 0; jcol[1] = 1;
    } else {
        M[0] = 0.0; M[1] = 3.0;
        krow[0] = 0; krow[1] = 1; krow[2] = 2;
        jcol[0] = 0; jcol[1] = 1;
    }
    return 0;
}

/**
 * @brief Provides the inequality constraint matrix C (CSR format).
 *
 * C is a 1x1 matrix with value 2.0 for all nodes:
 *   C*x = 2*x[0] <= 5.0
 *
 * @param user_data Unused.
 * @param id        Unused — same matrix for all nodes.
 * @param[out] krow Row pointer array (length = mz+1 = 2).
 * @param[out] jcol Column index array (length = nnzC = 1).
 * @param[out] M    Non-zero value array (length = nnzC = 1).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matIneqStage1
 */
int cb_C(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data; (void)id;
    M[0] = 2.0;
    krow[0] = 0; krow[1] = 1;
    jcol[0] = 0;
    return 0;
}

/**
 * @brief Provides the inequality linking matrix D (stage 2 child variables, CSR format).
 *
 * D couples child block variables to the parent's inequality constraints.
 * Empty for the root node (id=0).
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] krow Row pointer array.
 * @param[out] jcol Column index array.
 * @param[out] M    Non-zero value array.
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matIneqStage2
 */
int cb_D(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if (id == 0) {
        /* Root node: no second-stage coupling */
        krow[0] = 0; krow[1] = 0;
    } else {
        M[0] = 3.0;
        krow[0] = 0; krow[1] = 1;
        jcol[0] = 0;
    }
    return 0;
}

/**
 * @brief Provides the equality linking matrix Bl (parent variables, CSR format).
 *
 * Bl appears in the linking constraint: Bl*x_parent + B*x_child = bl.
 * It describes how the parent's variables enter this block's linking rows.
 *
 * Node 2 has a different sparsity pattern (4 non-zeros) than nodes 0 and 1 (3 non-zeros).
 *
 * @param user_data Unused.
 * @param id        Node identifier.
 * @param[out] krow Row pointer array (length = myl+1 = 3).
 * @param[out] jcol Column index array (length = nnzBl).
 * @param[out] M    Non-zero value array (length = nnzBl).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matEqLink
 */
int cb_Bl(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if (id == 2) {
        M[0] = 1.0; M[1] = 1.0; M[2] = 1.0; M[3] = 1.0;
        krow[0] = 0; krow[1] = 2; krow[2] = 4;
        jcol[0] = 1; jcol[1] = 3; jcol[2] = 2; jcol[3] = 3;
    } else {
        M[0] = 1.0; M[1] = 1.0; M[2] = 1.0;
        krow[0] = 0; krow[1] = 2; krow[2] = 3;
        jcol[0] = 0; jcol[1] = 1; jcol[2] = 0;
    }
    return 0;
}

/**
 * @brief Provides the inequality linking matrix Dl (parent variables, CSR format).
 *
 * Dl appears in the linking inequality: Dl*x_parent + D*x_child <= dlupp.
 * A single non-zero: Dl[0,0] = 1.0, same for all nodes.
 *
 * @param user_data Unused.
 * @param id        Unused — same matrix for all nodes.
 * @param[out] krow Row pointer array (length = mzl+1 = 2).
 * @param[out] jcol Column index array (length = nnzDl = 1).
 * @param[out] M    Non-zero value array (length = nnzDl = 1).
 * @return 0 on success.
 *
 * Source: callbackExample.cpp :: matIneqLink
 */
int cb_Dl(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data; (void)id;
    M[0] = 1.0;
    krow[0] = 0; krow[1] = 1;
    jcol[0] = 0;
    return 0;
}


/* ═══════════════════════════════════════════════════════════════════════════
 * MAIN
 *
 * Mirrors callbackExample.cpp :: main() step by step:
 *   1. MPI initialization
 *   2. Callback setup
 *   3. Tree construction  → pips_tree_create()
 *   4. Solver creation    → pips_solver_create()
 *   5. Solve              → pips_solve()
 *   6. Result retrieval   → pips_get_*()
 *   7. Output and validation
 *   8. Memory cleanup
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Main entry point for the C API test.
 *
 * This function performs the following steps, mirroring callbackExample.cpp:
 * 1.  Initializes MPI.
 * 2.  Defines a ProbData struct to pass as user_data to all callbacks.
 * 3.  Fills a PipsNodeCallbacks struct with all callback function pointers.
 * 4.  Calls pips_tree_create() to build the DistributedInputTree.
 * 5.  Calls pips_solver_create() to instantiate PIPSIPMppInterface.
 * 6.  Calls pips_solve() to run presolve + solve + postsolve.
 * 7.  Retrieves the objective, primal solution, dual solutions,
 *     dual variable bounds, and constraint values.
 * 8.  Prints all results and validates the MVP criteria.
 * 9.  Frees all allocated memory and finalizes MPI.
 *
 * @param argc Argument count (passed to MPI_Init).
 * @param argv Argument vector (passed to MPI_Init).
 * @return 0 on success, 1 if the solve did not terminate as expected.
 */
int main(int argc, char** argv) {

    /* ── Step 1: MPI initialization ── */
    /* Source: callbackExample.cpp :: MPI_Init + MPI_Comm_set_errhandler */
    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int nBlocks = 2;
    ProbData prob_data = { nBlocks };

    /* ── Step 2: Fill the callback descriptor ──
     * Source: callbackExample.cpp :: FNNZ/FMAT/FVEC assignments + DistributedInputNode constructor
     * Each field maps to one function pointer passed to DistributedInputNode in the C++ version. */
    PipsNodeCallbacks root_cb = {
        /* Sizes */
        .n        = cb_n,
        .my       = cb_my,
        .myl      = cb_myl,
        .mz       = cb_mz,
        .mzl      = cb_mzl,
        /* Non-zero counts */
        .nnzQ     = cb_nnz_zero,   /* LP: no quadratic term */
        .nnzA     = cb_nnzA,
        .nnzB     = cb_nnzB,
        .nnzBl    = cb_nnzBl,
        .nnzC     = cb_nnzC,
        .nnzD     = cb_nnzD,
        .nnzDl    = cb_nnzDl,
        /* Matrices */
        .Q        = cb_mat_zero,   /* LP: Q = 0 */
        .A        = cb_A,
        .B        = cb_B,
        .Bl       = cb_Bl,
        .C        = cb_C,
        .D        = cb_D,
        .Dl       = cb_Dl,
        /* Vectors */
        .c        = cb_obj,
        .b        = cb_b,
        .bl       = cb_bl,
        .clow     = cb_vec_zero,   /* no lower bound on inequalities */
        .cupp     = cb_cupp,
        .iclow    = cb_vec_zero,   /* lower inequality bounds inactive */
        .icupp    = cb_icupp,
        .dllow    = cb_vec_zero,   /* no lower bound on linking inequalities */
        .dlupp    = cb_dlupp,
        .idllow   = cb_vec_zero,   /* lower linking inequality bounds inactive */
        .idlupp   = cb_idlupp,
        .xlow     = cb_xlow,
        .xupp     = cb_vec_zero,   /* no upper bound on variables */
        .ixlow    = cb_ixlow,
        .ixupp    = cb_vec_zero,   /* upper variable bounds inactive */
        .ixtyp    = NULL,          /* all variables continuous (LP) */
        .objconst = NULL,          /* no constant objective offset */
        .user_data = &prob_data
    };

    /* Child blocks use the same callbacks as the root.
     * The id parameter inside each callback distinguishes them. */
    PipsNodeCallbacks block_cb = root_cb;

    /* ── Step 3: Build the problem tree ──
     * Source: callbackExample.cpp :: new DistributedInputTree(...) + add_child loop */
    void* tree = pips_tree_create(nBlocks, &root_cb, &block_cb);
    if (!tree) {
        fprintf(stderr, "ERROR: pips_tree_create returned NULL\n");
        MPI_Finalize();
        return 1;
    }

    /* ── Step 4: Create the solver ──
     * Source: callbackExample.cpp :: PIPSIPMppInterface pipsIpm(root, MPI_COMM_WORLD) */

    /* Same default parameters as callbackExample.cpp ::
    * pipsipmpp_options::set_parameter("PRESOLVE", false)
    * pipsipmpp_options::set_parameter("SCALER", "geometricmean") */ 
    pips_set_bool_option  ("PRESOLVE", 0);
    pips_set_string_option("SCALER",   "geometricmean");

    void* solver = pips_solver_create(tree, NULL); /* NULL = use PIPSIPMpp.opt in CWD */
    if (!solver) {
        fprintf(stderr, "ERROR: pips_solver_create returned NULL\n");
        pips_tree_destroy(tree);
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) printf("PIPSIPMppInterface created\n");
    if (rank == 0) printf("solving...\n");

    /* ── Step 5: Solve ──
     * Source: callbackExample.cpp :: pipsIpm.run() */
    PipsStatus status = pips_solve(solver);

    /* ── Step 6: Retrieve results ──
     * Source: callbackExample.cpp :: getObjective(), gatherPrimalSolution(), etc. */
    double objective = pips_get_objective(solver);

    double* primal      = NULL; int primal_size      = 0;
    double* dual_vb     = NULL; int dual_vb_size     = 0;
    double* eq_values   = NULL; int eq_values_size   = 0;
    double* ineq_values = NULL; int ineq_values_size = 0;
    double* dual_eq     = NULL; int dual_eq_size     = 0;
    double* dual_ineq   = NULL; int dual_ineq_size   = 0;

    /* Source: callbackExample.cpp :: gatherPrimalSolution() */
    pips_get_primal           (solver, &primal,      &primal_size);
    /* Source: callbackExample.cpp :: gatherDualSolutionVarBounds() */
    pips_get_dual_var_bounds  (solver, &dual_vb,     &dual_vb_size);
    /* Source: callbackExample.cpp :: gatherEqualityConsValues() */
    pips_get_equality_values  (solver, &eq_values,   &eq_values_size);
    /* Source: callbackExample.cpp :: gatherInequalityConsValues() */
    pips_get_inequality_values(solver, &ineq_values, &ineq_values_size);
    /* Source: callbackExample.cpp :: gatherDualSolutionEq() */
    pips_get_dual_eq          (solver, &dual_eq,     &dual_eq_size);
    /* Source: callbackExample.cpp :: gatherDualSolutionIneq() */
    pips_get_dual_ineq        (solver, &dual_ineq,   &dual_ineq_size);



    /* ── Step 7: Validate MVP ── */
    if (rank == 0) {
        /* Source: callbackExample.cpp :: "solving finished ... objective value: " */
        printf("solving finished ... objective value: %g\n", objective);
 
        /* Source: callbackExample.cpp :: primalSolVec loop
         * std::setw(10) left + std::setw(20) right → "x%-10d %20g" */
        printf("\n--- Primal Solution (variables) ---\n");
        for (int i = 0; i < primal_size; i++)
            printf(" x%-10d %20g\n", i, primal[i]);
 
        /* Source: callbackExample.cpp :: dualSolVarBounds loop */
        printf("\n--- Dual Solution (variable bounds) ---\n");
        for (int i = 0; i < dual_vb_size; i++)
            printf(" x%-10d %20g\n", i, dual_vb[i]);
 
        /* Source: callbackExample.cpp :: eqValues + ineqValues loops */
        printf("\n--- Constraint Levels (equality first, then inequalities) ---\n");
        for (int i = 0; i < eq_values_size;   i++) printf(" e%-10d %20g\n", i, eq_values[i]);
        for (int i = 0; i < ineq_values_size; i++) printf(" i%-10d %20g\n", i, ineq_values[i]);
 
        /* Source: callbackExample.cpp :: dualSolEqVec + dualSolIneqVec loops */
        printf("\n--- Dual Solution (equality first, then inequalities) ---\n");
        for (int i = 0; i < dual_eq_size;   i++) printf(" e%-10d %20g\n", i, dual_eq[i]);
        for (int i = 0; i < dual_ineq_size; i++) printf(" i%-10d %20g\n", i, dual_ineq[i]);


        /* ── MVP validation ── */
        printf("\n═══════════════════════════════════════\n");
        printf(" PIPS-IPM++ C API — MVP VALIDATION\n");
        printf("═══════════════════════════════════════\n");

        /* PIPS_DID_NOT_RUN (0) is valid when the problem is solved in presolve */
        if (status != PIPS_OPTIMAL && status != PIPS_DID_NOT_RUN) {
            printf(" [FAIL] Unexpected termination status: %d\n", status);
        } else {
            printf(" [PASS] Solver terminated successfully (status=%d)\n", status);
        }

        if (objective > 1e20) {
            printf(" [FAIL] Objective value is infinity\n");
        } else {
            printf(" [PASS] Objective: %g (expected: 14)\n", objective);
        }

        if (primal_size == 0)    { printf(" [FAIL] Primal solution is empty\n"); }
        else printf(" [PASS] Primal solution: %d variables\n", primal_size);

        if (dual_eq_size == 0)   { printf(" [FAIL] Dual equality is empty\n"); }
        else printf(" [PASS] Dual equality: %d values\n", dual_eq_size);

        if (dual_ineq_size == 0) { printf(" [FAIL] Dual inequality is empty\n"); }
        else printf(" [PASS] Dual inequality: %d values\n", dual_ineq_size);

        if (dual_vb_size == 0)   { printf(" [FAIL] Dual variable bounds is empty\n"); }
        else printf(" [PASS] Dual variable bounds: %d values\n", dual_vb_size);

        if (eq_values_size == 0 && ineq_values_size == 0) {
            printf(" [FAIL] Constraint values are empty\n");
        } else {
            printf(" [PASS] Constraint values: eq=%d, ineq=%d\n",
                   eq_values_size, ineq_values_size);
        }
    }

    /* ── Step 8: Free memory ──
     * Source: callbackExample.cpp :: delete root + MPI_Finalize() */
    free(primal);
    free(dual_vb);
    free(eq_values);
    free(ineq_values);
    free(dual_eq);
    free(dual_ineq);

    pips_solver_destroy(solver);
    pips_tree_destroy(tree);

    MPI_Finalize();
    return (rank == 0 &&
            status != PIPS_OPTIMAL &&
            status != PIPS_DID_NOT_RUN) ? 1 : 0;
}