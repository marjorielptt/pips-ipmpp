/**
 * @file test_pips_c_api.c
 * @brief MVP test for the PIPS-IPM++ C API.
 *
 * This test reproduces the exact same problem as callbackExample.cpp,
 * but using only the C API defined in PIPSIPMCInterface.h.
 *
 * The problem is a small bordered block-diagonal LP with:
 *   - 1 root node (id=0) with 2 variables
 *   - 2 child blocks (id=1, id=2) with 2 and 4 variables respectively
 *   - equality and inequality constraints, plus linking constraints
 *
 * If this test produces the same objective value as callbackExample.cpp,
 * the MVP is validated.
 *
 * Expected objective value: same as callbackExample output.
 *
 * SOURCE: problem structure and callback data are copied directly from
 * PIPS-IPM/Drivers/callbackExample.cpp
 */

#include "PIPSIPMCInterface.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

/* ═══════════════════════════════════════════════════════════
 * USER DATA
 * Passed as void* to every callback — mirrors ProbData in callbackExample.cpp
 * ═══════════════════════════════════════════════════════════ */
typedef struct {
    int nBlocks; /**< Total number of blocks in the problem */
} ProbData;

/* ═══════════════════════════════════════════════════════════
 * CALLBACKS — SIZE
 * Source: callbackExample.cpp :: nSize, mySize, mzSize, mylSize, mzlSize
 * ═══════════════════════════════════════════════════════════ */

/** Number of primal variables per node.
 *  Node 2 has 4 variables, all others have 2. */
int cb_n(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 2) ? 4 : 2;
    return 0;
}

/** Number of local equality constraints: always 2. */
int cb_my(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 2;
    return 0;
}

/** Number of linking equality constraints: always 2. */
int cb_myl(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 2;
    return 0;
}

/** Number of local inequality constraints: always 1. */
int cb_mz(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}

/** Number of linking inequality constraints: always 1. */
int cb_mzl(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}

/* ═══════════════════════════════════════════════════════════
 * CALLBACKS — NNZ (non-zeros count)
 * Source: callbackExample.cpp :: nnzMat*, nnzAllZero
 * ═══════════════════════════════════════════════════════════ */

/** Always returns 0 non-zeros (empty matrix). Used for Q (Hessian = 0 for LP). */
int cb_nnz_zero(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 0;
    return 0;
}

/** Non-zeros in equality matrix A (stage 1): always 2. */
int cb_nnzA(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 2;
    return 0;
}

/** Non-zeros in linking equality matrix B (stage 2):
 *  0 for root node (no stage-2 variables), 2 for blocks. */
int cb_nnzB(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 0) ? 0 : 2;
    return 0;
}

/** Non-zeros in inequality matrix C (stage 1): always 1. */
int cb_nnzC(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}

/** Non-zeros in linking inequality matrix D (stage 2):
 *  0 for root node, 1 for blocks. */
int cb_nnzD(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 0) ? 0 : 1;
    return 0;
}

/** Non-zeros in equality linking matrix Bl:
 *  4 for node 2, 3 for others. */
int cb_nnzBl(void* user_data, int id, int* nnz) {
    (void)user_data;
    *nnz = (id == 2) ? 4 : 3;
    return 0;
}

/** Non-zeros in inequality linking matrix Dl: always 1. */
int cb_nnzDl(void* user_data, int id, int* nnz) {
    (void)user_data; (void)id;
    *nnz = 1;
    return 0;
}

/* ═══════════════════════════════════════════════════════════
 * CALLBACKS — VECTORS
 * Source: callbackExample.cpp :: vec*, vecAllZero
 * ═══════════════════════════════════════════════════════════ */

/** Zero vector — used for inactive bounds and empty RHS. */
int cb_vec_zero(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 0.0;
    return 0;
}

/** Objective vector c: all coefficients = 2.0 (minimize 2*sum(x)). */
int cb_obj(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 2.0;
    return 0;
}

/** RHS of equality constraints b: depends on node id.
 *  Source: callbackExample.cpp :: vecEqRhs */
int cb_b(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)len;
    if (id == 0)      { vec[0] = 2.0; vec[1] = 7.0; }
    else if (id == 1) { vec[0] = 3.0; vec[1] = 7.0; }
    else if (id == 2) { vec[0] = 2.0; vec[1] = 7.0; }
    return 0;
}

/** RHS of linking equality constraints bl. */
int cb_bl(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id; (void)len;
    vec[0] = 6.0;
    vec[1] = 4.0;
    return 0;
}

/** Upper bound for inequality constraints: all 5.0. */
int cb_cupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 5.0;
    return 0;
}

/** Indicator for active upper bounds on inequalities: all 1.0. */
int cb_icupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 1.0;
    return 0;
}

/** Upper bound for linking inequality: 4.0. */
int cb_dlupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id; (void)len;
    vec[0] = 4.0;
    return 0;
}

/** Indicator for active upper bound on linking inequality: 1.0. */
int cb_idlupp(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id; (void)len;
    vec[0] = 1.0;
    return 0;
}

/** Lower bound for primal variables x: all 0.0. */
int cb_xlow(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 0.0;
    return 0;
}

/** Indicator for active lower bounds on x: all 1.0 (all bounds active). */
int cb_ixlow(void* user_data, int id, double* vec, int len) {
    (void)user_data; (void)id;
    for (int i = 0; i < len; i++) vec[i] = 1.0;
    return 0;
}

/* ═══════════════════════════════════════════════════════════
 * CALLBACKS — MATRICES (CSR format)
 * Source: callbackExample.cpp :: mat*
 * ═══════════════════════════════════════════════════════════ */

/** Empty matrix — used for Q (LP has no quadratic term). */
int cb_mat_zero(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data; (void)id; (void)krow; (void)jcol; (void)M;
    return 0;
}

/** Equality constraint matrix A (stage 1).
 *  CSR format: one non-zero per row.
 *  Source: callbackExample.cpp :: matEqStage1 */
int cb_A(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if (id == 0)      { M[0] = 2.0; M[1] = 7.0; }
    else if (id == 1) { M[0] = 2.0; M[1] = 5.0; }
    else              { M[0] = 2.0; M[1] = 4.0; }
    krow[0] = 0; krow[1] = 1; krow[2] = 2;
    jcol[0] = 0; jcol[1] = 1;
    return 0;
}

/** Linking equality matrix B (stage 2).
 *  Source: callbackExample.cpp :: matEqStage2 */
int cb_B(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if (id == 0) {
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

/** Inequality constraint matrix C (stage 1).
 *  Source: callbackExample.cpp :: matIneqStage1 */
int cb_C(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data; (void)id;
    M[0] = 2.0;
    krow[0] = 0; krow[1] = 1;
    jcol[0] = 0;
    return 0;
}

/** Linking inequality matrix D (stage 2).
 *  Source: callbackExample.cpp :: matIneqStage2 */
int cb_D(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data;
    if (id == 0) {
        krow[0] = 0; krow[1] = 0;
    } else {
        M[0] = 3.0;
        krow[0] = 0; krow[1] = 1;
        jcol[0] = 0;
    }
    return 0;
}

/** Equality linking matrix Bl (from parent to this node).
 *  Source: callbackExample.cpp :: matEqLink */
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

/** Inequality linking matrix Dl.
 *  Source: callbackExample.cpp :: matIneqLink */
int cb_Dl(void* user_data, int id, int* krow, int* jcol, double* M) {
    (void)user_data; (void)id;
    M[0] = 1.0;
    krow[0] = 0; krow[1] = 1;
    jcol[0] = 0;
    return 0;
}

/* ═══════════════════════════════════════════════════════════
 * MAIN — MVP TEST
 * ═══════════════════════════════════════════════════════════ */
int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int nBlocks = 2;
    ProbData prob_data = { nBlocks };

    /* ── 1. Remplir le descripteur du nœud racine ── */
    PipsNodeCallbacks root_cb = {
        .n      = cb_n,
        .my     = cb_my,
        .myl    = cb_myl,
        .mz     = cb_mz,
        .mzl    = cb_mzl,
        .nnzQ   = cb_nnz_zero,
        .nnzA   = cb_nnzA,
        .nnzB   = cb_nnzB,
        .nnzBl  = cb_nnzBl,
        .nnzC   = cb_nnzC,
        .nnzD   = cb_nnzD,
        .nnzDl  = cb_nnzDl,
        .Q      = cb_mat_zero,
        .A      = cb_A,
        .B      = cb_B,
        .Bl     = cb_Bl,
        .C      = cb_C,
        .D      = cb_D,
        .Dl     = cb_Dl,
        .c      = cb_obj,
        .b      = cb_b,
        .bl     = cb_bl,
        .clow   = cb_vec_zero,
        .cupp   = cb_cupp,
        .iclow  = cb_vec_zero,
        .icupp  = cb_icupp,
        .dllow  = cb_vec_zero,
        .dlupp  = cb_dlupp,
        .idllow = cb_vec_zero,
        .idlupp = cb_idlupp,
        .xlow   = cb_xlow,
        .xupp   = cb_vec_zero,
        .ixlow  = cb_ixlow,
        .ixupp  = cb_vec_zero,
        .ixtyp  = NULL,
        .objconst = NULL,
        .user_data = &prob_data
    };

    /* ── Nœuds enfants : mêmes callbacks, même user_data ── */
    PipsNodeCallbacks block_cb = root_cb; /* copie — les callbacks sont identiques */

    /* ── 2. Construire l'arbre ── */
    void* tree = pips_tree_create(nBlocks, &root_cb, &block_cb);
    assert(tree != NULL && "pips_tree_create returned NULL");

    /* ── 3. Créer le solver ── */
    void* solver = pips_solver_create(tree, NULL); /* NULL = fichier par défaut PIPSIPMpp.opt */
    assert(solver != NULL && "pips_solver_create returned NULL");

    /* ── 4. Résoudre ── */
    PipsStatus status = pips_solve(solver);

    /* ── 5. Récupérer les résultats ── */
    double objective = pips_get_objective(solver);

    double* primal = NULL;
    int primal_size = 0;
    pips_get_primal(solver, &primal, &primal_size);

    double* dual_eq = NULL;
    int dual_eq_size = 0;
    pips_get_dual_eq(solver, &dual_eq, &dual_eq_size);

    double* dual_ineq = NULL;
    int dual_ineq_size = 0;
    pips_get_dual_ineq(solver, &dual_ineq, &dual_ineq_size);

    /* ── 6. Afficher et valider ── */
    if (rank == 0) {
        printf("\n═══════════════════════════════════════\n");
        printf(" PIPS-IPM++ C API — MVP TEST RESULTS\n");
        printf("═══════════════════════════════════════\n");
        printf(" Status    : %d (expected: %d = PIPS_OPTIMAL)\n", status, PIPS_OPTIMAL);
        printf(" Objective : %.10f\n", objective);

        printf("\n Primal solution (%d variables):\n", primal_size);
        for (int i = 0; i < primal_size; i++)
            printf("   x[%d] = %.6f\n", i, primal[i]);

        printf("\n Dual solution — equality (%d values):\n", dual_eq_size);
        for (int i = 0; i < dual_eq_size; i++)
            printf("   eq[%d] = %.6f\n", i, dual_eq[i]);

        printf("\n Dual solution — inequality (%d values):\n", dual_ineq_size);
        for (int i = 0; i < dual_ineq_size; i++)
            printf("   ineq[%d] = %.6f\n", i, dual_ineq[i]);

        printf("\n═══════════════════════════════════════\n");

        /* ── Critères de validation MVP ── */
        int mvp_ok = 1;

        if (status != PIPS_OPTIMAL) {
            printf(" [FAIL] Status is not OPTIMAL (got %d)\n", status);
            mvp_ok = 0;
        } else {
            printf(" [PASS] Solver terminated optimally\n");
        }

        if (primal_size == 0) {
            printf(" [FAIL] Primal solution is empty\n");
            mvp_ok = 0;
        } else {
            printf(" [PASS] Primal solution retrieved (%d values)\n", primal_size);
        }

        if (dual_eq_size == 0 && dual_ineq_size == 0) {
            printf(" [FAIL] Both dual solutions are empty\n");
            mvp_ok = 0;
        } else {
            printf(" [PASS] Dual solution retrieved (eq=%d, ineq=%d values)\n",
                   dual_eq_size, dual_ineq_size);
        }

        printf("\n MVP status: %s\n", mvp_ok ? "✓ VALIDATED" : "✗ FAILED");
        printf("═══════════════════════════════════════\n\n");

        /* Comparer avec callbackExample si vous avez sa sortie */
        printf(" To cross-validate: run callbackExample and compare the\n");
        printf(" objective value above with its output.\n\n");
    }

    /* ── 7. Libérer la mémoire ── */
    free(primal);
    free(dual_eq);
    free(dual_ineq);
    pips_solver_destroy(solver);
    pips_tree_destroy(tree);

    MPI_Finalize();
    return (rank == 0 && status != PIPS_OPTIMAL) ? 1 : 0;
}