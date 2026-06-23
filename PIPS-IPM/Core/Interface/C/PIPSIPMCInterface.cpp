#include "PIPSIPMCInterface.h"
#include "PIPSIPMppInterface.hpp"
#include "DistributedInputTree.h"
#include "PIPSIPMppOptions.h"
#include <mpi.h>
#include <cstring>
#include <vector>

// ---------------------------------------- MVP ----------------------------------------

extern "C" {

// Instanciation
void* pips_tree_create(int num_blocks,
                        const PipsNodeCallbacks* root_cb,
                        const PipsNodeCallbacks* block_cb) {

    // Root node (id=0)
    auto data_root = std::make_unique<DistributedInputTree::DistributedInputNode>(
        root_cb->user_data, 0,
        (FNNZ)root_cb->n,   (FNNZ)root_cb->my,  (FNNZ)root_cb->myl,
        (FNNZ)root_cb->mz,  (FNNZ)root_cb->mzl,
        (FMAT)root_cb->Q,   (FNNZ)root_cb->nnzQ,
        (FVEC)root_cb->c,
        (FMAT)root_cb->A,   (FNNZ)root_cb->nnzA,
        (FMAT)root_cb->B,   (FNNZ)root_cb->nnzB,
        (FMAT)root_cb->Bl,  (FNNZ)root_cb->nnzBl,
        (FVEC)root_cb->b,   (FVEC)root_cb->bl,
        (FMAT)root_cb->C,   (FNNZ)root_cb->nnzC,
        (FMAT)root_cb->D,   (FNNZ)root_cb->nnzD,
        (FMAT)root_cb->Dl,  (FNNZ)root_cb->nnzDl,
        (FVEC)root_cb->clow,  (FVEC)root_cb->iclow,
        (FVEC)root_cb->cupp,  (FVEC)root_cb->icupp,
        (FVEC)root_cb->dllow, (FVEC)root_cb->idllow,
        (FVEC)root_cb->dlupp, (FVEC)root_cb->idlupp,
        (FVEC)root_cb->xlow,  (FVEC)root_cb->ixlow,
        (FVEC)root_cb->xupp,  (FVEC)root_cb->ixupp,
        (FVEC)root_cb->ixtyp, (FSCALAR)root_cb->objconst
    );

    auto* root = new DistributedInputTree(std::move(data_root));

    // Child nodes (id=1..num_blocks)
    for (int id = 1; id <= num_blocks; id++) {
        auto data_child = std::make_unique<DistributedInputTree::DistributedInputNode>(
            block_cb->user_data, id,
            (FNNZ)block_cb->n,   (FNNZ)block_cb->my,  (FNNZ)block_cb->myl,
            (FNNZ)block_cb->mz,  (FNNZ)block_cb->mzl,
            (FMAT)block_cb->Q,   (FNNZ)block_cb->nnzQ,
            (FVEC)block_cb->c,
            (FMAT)block_cb->A,   (FNNZ)block_cb->nnzA,
            (FMAT)block_cb->B,   (FNNZ)block_cb->nnzB,
            (FMAT)block_cb->Bl,  (FNNZ)block_cb->nnzBl,
            (FVEC)block_cb->b,   (FVEC)block_cb->bl,
            (FMAT)block_cb->C,   (FNNZ)block_cb->nnzC,
            (FMAT)block_cb->D,   (FNNZ)block_cb->nnzD,
            (FMAT)block_cb->Dl,  (FNNZ)block_cb->nnzDl,
            (FVEC)block_cb->clow,  (FVEC)block_cb->iclow,
            (FVEC)block_cb->cupp,  (FVEC)block_cb->icupp,
            (FVEC)block_cb->dllow, (FVEC)block_cb->idllow,
            (FVEC)block_cb->dlupp, (FVEC)block_cb->idlupp,
            (FVEC)block_cb->xlow,  (FVEC)block_cb->ixlow,
            (FVEC)block_cb->xupp,  (FVEC)block_cb->ixupp,
            (FVEC)block_cb->ixtyp, (FSCALAR)block_cb->objconst
        );
        root->add_child(std::move(data_child));
    }

    return root;
}

void pips_tree_destroy(void* tree) {
    delete static_cast<DistributedInputTree*>(tree);
}

// Solver
void* pips_solver_create(void* tree, const char* options_file) {
    auto* t = static_cast<DistributedInputTree*>(tree);
    std::string opts = options_file ? options_file : "PIPSIPMpp.opt";
    return new PIPSIPMppInterface(t, MPI_COMM_WORLD, opts);
}

void pips_solver_destroy(void* solver) {
    delete static_cast<PIPSIPMppInterface*>(solver);
}

// .run
PipsStatus pips_solve(void* solver) {
    auto* s = static_cast<PIPSIPMppInterface*>(solver);
    TerminationStatus r = s->run();

    switch(r) {
        case TerminationStatus::SUCCESSFUL_TERMINATION:
            return PIPS_OPTIMAL;
        case TerminationStatus::STOPPED_AFTER_PRESOLVE:
            return PIPS_SOLVED_PRESOLVE;
        default:
            return static_cast<PipsStatus>(r);
    }
}

// ------------------------------- Results ----------------------------------------------

// MVP
double pips_get_objective(void* solver) {
    return static_cast<PIPSIPMppInterface*>(solver)->getObjective();
}

int pips_get_primal(void* solver, double** out, int* size) {
    auto vec = static_cast<PIPSIPMppInterface*>(solver)->gatherPrimalSolution();
    *size = (int)vec.size();
    *out = (double*)malloc(*size * sizeof(double));
    memcpy(*out, vec.data(), *size * sizeof(double));
    return 0;
}

int pips_get_dual_eq(void* solver, double** out, int* size) {
    auto vec = static_cast<PIPSIPMppInterface*>(solver)->gatherDualSolutionEq();
    *size = (int)vec.size();
    *out = (double*)malloc(*size * sizeof(double));
    memcpy(*out, vec.data(), *size * sizeof(double));
    return 0;
}

int pips_get_dual_ineq(void* solver, double** out, int* size) {
    auto vec = static_cast<PIPSIPMppInterface*>(solver)->gatherDualSolutionIneq();
    *size = (int)vec.size();
    *out = (double*)malloc(*size * sizeof(double));
    memcpy(*out, vec.data(), *size * sizeof(double));
    return 0;
}

// Additional
int pips_get_dual_var_bounds(void* solver, double** out, int* size) {
    auto vec = static_cast<PIPSIPMppInterface*>(solver)->gatherDualSolutionVarBounds();
    *size = (int)vec.size();
    *out = (double*)malloc(*size * sizeof(double));
    memcpy(*out, vec.data(), *size * sizeof(double));
    return 0;
}

int pips_get_equality_values(void* solver, double** out, int* size) {
    auto vec = static_cast<PIPSIPMppInterface*>(solver)->gatherEqualityConsValues();
    *size = (int)vec.size();
    *out = (double*)malloc(*size * sizeof(double));
    memcpy(*out, vec.data(), *size * sizeof(double));
    return 0;
}

int pips_get_inequality_values(void* solver, double** out, int* size) {
    auto vec = static_cast<PIPSIPMppInterface*>(solver)->gatherInequalityConsValues();
    *size = (int)vec.size();
    *out = (double*)malloc(*size * sizeof(double));
    memcpy(*out, vec.data(), *size * sizeof(double));
    return 0;
}

// -------------------------------------------------------------------------------------

// Solver option setters. Each forwards to the typed C++ options API; use the
// setter matching how the option was registered (bool / int / double / string).
int pips_set_bool_option(const char* name, int value) {
    pipsipmpp_options::set_bool_parameter(std::string(name), (bool)value);
    return 0;
}

int pips_set_int_option(const char* name, int value) {
    pipsipmpp_options::set_int_parameter(std::string(name), value);
    return 0;
}

int pips_set_double_option(const char* name, double value) {
    pipsipmpp_options::set_double_parameter(std::string(name), value);
    return 0;
}

int pips_set_string_option(const char* name, const char* value) {
    pipsipmpp_options::set_string_parameter(std::string(name), std::string(value));
    return 0;
}

}

// -------------------------------------------------------------------------------------