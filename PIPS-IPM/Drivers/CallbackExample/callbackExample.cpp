/**
 * @file callbackExample.cpp
 * @brief Example of using the PIPSIPMppInterface with C-style callbacks.
 *
 * This file demonstrates how to define a bordered block diagonal structured optimization problem and solve it
 * using the PIPS-IPM++ solver. The problem structure and data are provided
 * to the solver through a set of user-defined C-style callback functions.
 *
 * The example sets up a linear program with a root node
 * and two block nodes.
 */

#include "PIPSIPMppInterface.hpp"
#include "PIPSIPMppOptions.h"
#include "DistributedInputTree.h"

#include <iomanip>

/**
 * @brief Function pointer type for callbacks that return a single integer value (e.g., a size or count).
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node in the problem tree.
 * @param[out] nnz A pointer to an integer where the result will be stored.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (* FNNZ)(void* user_data, int id, int* nnz);

/**
 * @brief Function pointer type for callbacks that provide matrix data in compressed sparse row (CSR) format.
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node in the problem tree.
 * @param[out] krowM Array of row pointers for the CSR matrix.
 * @param[out] jcolM Array of column indices for the CSR matrix.
 * @param[out] M Array of non-zero matrix values.
 * @return 0 on success, non-zero on failure.
 */
/* Row-major format */
extern "C" typedef int (* FMAT)(void* user_data, int id, int* krowM, int* jcolM, double* M);

/**
 * @brief Function pointer type for callbacks that provide vector data.
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node in the problem tree.
 * @param[out] vec A pointer to a pre-allocated array to be filled with vector data.
 * @param len The length of the `vec` array.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (* FVEC)(void* user_data, int id, double* vec, int len);

/**
 * @class ProbData
 * @brief A simple class to hold user-defined data.
 *
 * An instance of this class is passed to the callback functions via the `user_data`
 * pointer. This allows the user to maintain state or pass problem-specific
 * parameters to the callbacks.
 */
class ProbData {
public: //data
   //! The number of blocks in the linear problem.
   int nBlocks;

public: //methods
   /**
    * @brief Constructor for ProbData.
    * @param nBlocks The number of blocks.
    */
   explicit ProbData(int nBlocks) { this->nBlocks = nBlocks; };

   //  ~ProbData();
};

extern "C" {

/**
 * @brief Callback to get the number of primal variables (x) for a given node.
 * @param user_data Unused in this implementation.
 * @param id The ID of the node. ID 0 is the root, others are block nodes.
 * @param[out] nnz The number of local primal variables.
 */
int nSize(void*, int id, int* nnz) {
   if (id == 2)
      *nnz = 4; // Node 2 has 4 variables
   else
      *nnz = 2; // Nodes 0 and 1 have 2 variables

   return 0;
}

/**
 * @brief Callback to get the number of equality constraints for a given node.
 * @param user_data Unused in this implementation.
 * @param id Unused in this implementation.
 * @param[out] nnz The number of local equality constraints.
 */
int mySize(void*, int, int* nnz) {
   *nnz = 2;
   return 0;
}

/**
 * @brief Callback to get the number of inequality constraints for a given node.
 * @param user_data Unused in this implementation.
 * @param id Unused in this implementation.
 * @param[out] nnz The number of local inequality constraints.
 */
int mzSize(void*, int, int* nnz) {
   *nnz = 1;
   return 0;
}

/**
 * @brief Callback to get the number of linking equality constraints.
 * @param user_data Unused in this implementation.
 * @param id Unused in this implementation.
 * @param[out] nnz The number of linking equality constraints.
 */
int mylSize(void*, int, int* nnz) {
   *nnz = 2;
   return 0;
}

/**
 * @brief Callback to get the number of linking inequality constraints.
 * @param user_data Unused in this implementation.
 * @param id Unused in this implementation.
 * @param[out] nnz The number of linking inequality constraints.
 */
int mzlSize(void*, int, int* nnz) {
   *nnz = 1;
   return 0;
}

/**
 * @brief Callback to get the number of non-zeros in the first-stage equality constraint matrix (A).
 */
int nnzMatEqStage1(void*, int id, int* nnz) {
   if (id == 0) // Root node
      *nnz = 2;
   else // Block nodes
      *nnz = 2;

   return 0;
}

/**
 * @brief Callback to get the number of non-zeros in the first-stage inequality constraint matrix (C).
 */
int nnzMatIneqStage1(void*, int id, int* nnz) {
   if (id == 0) // Root node
      *nnz = 1;
   else // Block nodes
      *nnz = 1;

   return 0;
}

/**
 * @brief Callback to get the number of non-zeros in the second-stage equality constraint matrix (B).
 */
int nnzMatEqStage2(void*, int id, int* nnz) {
   if (id == 0) // Root node has no second-stage variables
      *nnz = 0;
   else // Block nodes
      *nnz = 2;
   return 0;
}

/**
 * @brief Callback to get the number of non-zeros in the second-stage inequality constraint matrix (D).
 */
int nnzMatIneqStage2(void*, int id, int* nnz) {
   if (id == 0) // Root node has no second-stage variables
      *nnz = 0;
   else // Block nodes
      *nnz = 1;
   return 0;
}

/**
 * @brief Callback to get the number of non-zeros in the equality linking matrix (Bl).
 */
int nnzMatEqLink(void*, int id, int* nnz) {
   *nnz = 3;

   if (id == 2)
      *nnz = 4;

   return 0;
}

/**
 * @brief Callback to get the number of non-zeros in the inequality linking matrix (Dl).
 */
int nnzMatIneqLink(void*, int, int* nnz) {
   *nnz = 1;

   return 0;
}

/**
 * @brief Callback to specify zero non-zeros for matrices that are empty.
 */
int nnzAllZero(void*, int, int* nnz) {
   *nnz = 0;
   return 0;
}

/**
 * @brief Callback to provide a vector of all zeros.
 */
int vecAllZero(void*, int, double* vec, int len) {
   for (int i = 0; i < len; i++)
      vec[i] = 0.0;

   return 0;
}

/**
 * @brief Callback to provide the right-hand side vector (b) for the equality constraints.
 */
int vecEqRhs(void*, int id, double* vec, int) {
   if (id == 0) {
      vec[0] = 2.0;
      vec[1] = 7.0;
   }
   else if (id == 1) {
      vec[0] = 3.0;
      vec[1] = 7.0;
   }
   else if (id == 2) {
      vec[0] = 2.0;
      vec[1] = 7.0;
   }

   return 0;
}

/**
 * @brief Callback to provide the upper bound vector for the inequality constraints.
 */
int vecIneqRhs(void*, int, double* vec, int len) {
   for (int i = 0; i < len; i++)
      vec[i] = 5.0;

   return 0;
}

/**
 * @brief Callback to provide the upper bound vector for the linking inequality constraints.
 */
int vecIneqRhsLink(void*, int, double* vec, int) {
   vec[0] = 4.0;

   return 0;
}

/**
 * @brief Callback to provide the indicator vector for the upper bounds on inequality constraints.
 * A value of 1.0 indicates that the bound is active.
 */
int vecIneqRhsActive(void*, int, double* vec, int len) {
   for (int i = 0; i < len; i++)
      vec[i] = 1.0;

   return 0;
}

/**
 * @brief Callback to provide the indicator vector for the upper bounds on linking inequality constraints.
 */
int vecIneqRhsActiveLink(void*, int, double* vec, int) {
   vec[0] = 1.0;
   return 0;
}

/**
 * @brief Callback to provide the objective function vector (c).
 */
int vecObj(void*, int, double* vec, int len) {
   for (int i = 0; i < len; i++)
      vec[i] = 2.0;

   return 0;
}

/**
 * @brief Callback to provide the lower bound vector for the primal variables (x).
 */
int vecXlb(void*, int, double* vec, int len) {
   for (int i = 0; i < len; i++)
      vec[i] = 0.0;

   return 0;
}

/**
 * @brief Callback to provide the indicator vector for the lower bounds on x.
 */
int vecXlbActive(void*, int, double* vec, int len) {
   for (int i = 0; i < len; i++)
      vec[i] = 1.0;

   return 0;
}

/**
 * @brief Callback to provide the right-hand side for the linking equality constraints.
 */
int vecLinkRhs(void*, int, double* vec, int) {
   vec[0] = 6.0;
   vec[1] = 4.0;
   return 0;
}

/**
 * @brief Callback to provide matrix data for an empty (all-zero) matrix.
 */
int matAllZero(void*, int, int*, int*, double*) {
   return 0;
}

/**
 * @brief Callback to provide data for the first-stage equality constraint matrix (A).
 */
int matEqStage1(void*, int id, int* krowM, int* jcolM, double* M) {
   if (id == 0) {
      M[0] = 2.0;
      M[1] = 7.0;
      krowM[0] = 0;
      krowM[1] = 1;
      krowM[2] = 2;
      jcolM[0] = 0;
      jcolM[1] = 1;
   }
   else if (id == 1) {
      M[0] = 2.0;
      M[1] = 5.0;
      krowM[0] = 0;
      krowM[1] = 1;
      krowM[2] = 2;
      jcolM[0] = 0;
      jcolM[1] = 1;
   }
   else if (id == 2) {
      M[0] = 2.0;
      M[1] = 4.0;
      krowM[0] = 0;
      krowM[1] = 1;
      krowM[2] = 2;
      jcolM[0] = 0;
      jcolM[1] = 1;
   }
   return 0;
}

/**
 * @brief Callback to provide data for the inequality linking matrix (Dl).
 */
int matIneqLink(void*, int, int* krowM, int* jcolM, double* M) {
   M[0] = 1.0;
   krowM[0] = 0;
   jcolM[0] = 0;
   krowM[1] = 1;
   return 0;
}

/**
 * @brief Callback to provide data for the first-stage inequality constraint matrix (C).
 */
int matIneqStage1(void*, int, int* krowM, int* jcolM, double* M) {
   M[0] = 2.0;
   krowM[0] = 0;
   krowM[1] = 1;
   jcolM[0] = 0;
   return 0;
}

/**
 * @brief Callback to provide data for the second-stage equality constraint matrix (B).
 */
int matEqStage2(void*, int id, int* krowM, int* jcolM, double* M) {
   if (id == 0) { // Root node
      krowM[0] = 0;
      krowM[1] = 0;
   }
   else if (id == 1) { // Block 1
      M[0] = 1.0;
      M[1] = 2.0;
      krowM[0] = 0;
      krowM[1] = 1;
      krowM[2] = 2;
      jcolM[0] = 0;
      jcolM[1] = 1;
   }
   else { // Block 2
      M[0] = 0.0;
      M[1] = 3.0;
      krowM[0] = 0;
      krowM[1] = 1;
      krowM[2] = 2;
      jcolM[0] = 0;
      jcolM[1] = 1;
   }
   return 0;
}

/**
 * @brief Callback to provide data for the second-stage inequality constraint matrix (D).
 */
int matIneqStage2(void*, int id, int* krowM, int* jcolM, double* M) {
   if (id == 0) { // Root node
      krowM[0] = 0;
      krowM[1] = 0;
   }
   else { // Block nodes
      M[0] = 3.0;
      krowM[0] = 0;
      krowM[1] = 1;
      jcolM[0] = 0;
   }
   return 0;
}

/**
 * @brief Callback to provide data for the equality linking matrix (Bl).
 */
int matEqLink(void*, int id, int* krowM, int* jcolM, double* M) {
   if (id == 2) {
      M[0] = 1.0;
      M[1] = 1.0;
      M[2] = 1.0;
      M[3] = 1.0;
      krowM[0] = 0;
      krowM[1] = 2;
      krowM[2] = 4;
      jcolM[0] = 1;
      jcolM[1] = 3;
      jcolM[2] = 2;
      jcolM[3] = 3;
   }
   else {
      M[0] = 1.0;
      M[1] = 1.0;
      M[2] = 1.0;
      krowM[0] = 0;
      krowM[1] = 2;
      krowM[2] = 3;
      jcolM[0] = 0;
      jcolM[1] = 1;
      jcolM[2] = 0;
   }
   return 0;
}

} /* extern C */

/**
 * @brief Main entry point for the callback example.
 *
 * This function performs the following steps:
 * 1. Initializes MPI.
 * 2. Sets up the function pointers for all the necessary callbacks.
 * 3. Creates a `ProbData` object to hold user data (in this case, just the number of blocks).
 * 4. Builds the problem structure as a `DistributedInputTree`.
 *    - A root node (ID 0) is created.
 *    - Child nodes for each block (ID 1 and 2) are created and added to the root.
 * 5. Sets some PIPS-IPM++ options.
 * 6. Creates an instance of the `PIPSIPMppInterface`, passing it the problem tree.
 * 7. Calls the `run()` method to start the solver.
 * 8. After the solver finishes, retrieves and prints the optimal objective value.
 * 9. Cleans up allocated memory and finalizes MPI.
 */
int main(int argc, char** argv) {

   MPI_Init(&argc, &argv);
   MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN); // Important: let PIPS-IPM++ handle MPI errors

   int nBlocks = 2;

   // set callbacks
   FNNZ nCall = &nSize;
   FNNZ myCall = &mySize;
   FNNZ mzCall = &mzSize;
   FNNZ mylCall = &mylSize;
   FNNZ mzlCall = &mzlSize;
   FNNZ fnnzQ = &nnzAllZero;
   FNNZ fnnzA = &nnzMatEqStage1;
   FNNZ fnnzB = &nnzMatEqStage2;

   FNNZ fnnzC = &nnzMatIneqStage1;//FNNZ fnnzC = &nnzAllZero;
   FNNZ fnnzD = &nnzMatIneqStage2;//FNNZ fnnzD = &nnzAllZero;

   FNNZ fnnzBl = &nnzMatEqLink;
   FVEC fbl = &vecLinkRhs;
   FMAT fBl = &matEqLink;
   FMAT fDl = &matIneqLink;
   FNNZ fnnzDl = &nnzMatIneqLink;

   FVEC fdlupp = &vecIneqRhsLink;
   FVEC fdllow = &vecAllZero;
   FVEC fidlupp = &vecIneqRhsActiveLink;
   FVEC fidllow = &vecAllZero;

   FVEC fc = &vecObj;
   FVEC fb = &vecEqRhs;

   FVEC fclow = &vecAllZero;
   FVEC fcupp = &vecIneqRhs;//FVEC fcupp = &vecAllZero;
   FVEC fxlow = &vecXlb;
   FVEC fxupp = &vecAllZero;
   FVEC ficlow = &vecAllZero;
   FVEC fixlow = &vecXlbActive;
   FVEC ficupp = &vecIneqRhsActive;//FVEC ficupp = vecAllZero;
   FVEC fixupp = &vecAllZero;


   FMAT fQ = &matAllZero;
   FMAT fA = &matEqStage1;
   FMAT fB = &matEqStage2;
   FMAT fC = &matIneqStage1;//FMAT fC = &matAllZero;
   FMAT fD = &matIneqStage2;//FMAT fD = &matAllZero;

   ProbData probData(nBlocks);

   int rank;
   int size;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);

   if (rank == 0)
      PIPSIPMppInterface::print_banner(std::cout);

   //build the problem tree
   std::unique_ptr<DistributedInputTree::DistributedInputNode> data_root = std::make_unique<DistributedInputTree::DistributedInputNode>(&probData, 0, nCall, myCall, mylCall, mzCall, mzlCall, fQ, fnnzQ, fc, fA, fnnzA, fB, fnnzB, fBl,
         fnnzBl, fb, fbl, fC, fnnzC, fD, fnnzD, fDl, fnnzDl, fclow, ficlow, fcupp, ficupp, fdllow, fidllow, fdlupp, fidlupp, fxlow, fixlow, fxupp,
         fixupp, nullptr, nullptr, false);

   auto* root = new DistributedInputTree(std::move(data_root));

   for (int id = 1; id <= nBlocks; id++) {
      std::unique_ptr<DistributedInputTree::DistributedInputNode> data_child = std::make_unique<DistributedInputTree::DistributedInputNode>(&probData, id, nCall, myCall, mylCall, mzCall, mzlCall, fQ, fnnzQ, fc, fA, fnnzA, fB, fnnzB,
            fBl, fnnzBl, fb, fbl, fC, fnnzC, fD, fnnzD, fDl, fnnzDl, fclow, ficlow, fcupp, ficupp, fdllow, fidllow, fdlupp, fidlupp, fxlow, fixlow,
            fxupp, fixupp, nullptr, nullptr, false);

      root->add_child(std::make_unique<DistributedInputTree>(std::move(data_child)));
   }

   if (rank == 0)
      std::cout << "Using a total of " << size << " MPI processes.\n";

   /* use BiCGStab for outer solve */
   pipsipmpp_options::set_parameter("PRESOLVE", false);
   pipsipmpp_options::set_parameter("SCALER", "geometricmean");
   PIPSIPMppInterface pipsIpm(root, MPI_COMM_WORLD);

   if (rank == 0)
      std::cout << "PIPSIPMppInterface created\n";

   if (rank == 0)
      std::cout << "solving...\n";

   pipsIpm.run();

   const double objective = pipsIpm.getObjective();

   auto primalSolVec = pipsIpm.gatherPrimalSolution();
   auto dualSolVarBounds = pipsIpm.gatherDualSolutionVarBounds();

   auto eqValues = pipsIpm.gatherEqualityConsValues();
   auto ineqValues = pipsIpm.gatherInequalityConsValues();
   auto dualSolEqVec = pipsIpm.gatherDualSolutionEq();
   auto dualSolIneqVec = pipsIpm.gatherDualSolutionIneq();

   if (rank == 0) {
      std::cout << "solving finished ... objective value: " << objective << "\n";

      std::cout << "\n--- Primal Solution (variables) ---\n";
      for (size_t i = 0; i < primalSolVec.size(); i++)
         std::cout << " x" << std::left << std::setw(10) << i << " " << std::right << std::setw(20) << primalSolVec[i] << "\n";

      std::cout << "\n--- Dual Solution (variable bounds) ---\n";
      for (size_t i = 0; i < dualSolVarBounds.size(); i++)
         std::cout << " x" << std::left << std::setw(10) << i << " " << std::right << std::setw(20) << dualSolVarBounds[i] << "\n";

      std::cout << "\n--- Constraint Levels (equality first, then inequalities) ---\n";
      for (size_t i = 0; i < eqValues.size(); i++)
         std::cout << " e" << std::left << std::setw(10) << i << " " << std::right << std::setw(20) << eqValues[i] << "\n";
      for (size_t i = 0; i < ineqValues.size(); i++)
         std::cout << " i" << std::left << std::setw(10) << i << " " << std::right << std::setw(20) << ineqValues[i] << "\n";

      std::cout << "\n--- Dual Solution (equality first, then inequalities) ---\n";
      for (size_t i = 0; i < dualSolEqVec.size(); i++)
         std::cout << " e" << std::left << std::setw(10) << i << " " << std::right << std::setw(20) << dualSolEqVec[i] << "\n";
      for (size_t i = 0; i < dualSolIneqVec.size(); i++)
         std::cout << " i" << std::left << std::setw(10) << i << " " << std::right << std::setw(20) << dualSolIneqVec[i] << "\n";

      std::cout << std::left;
   }

   delete root;

   MPI_Finalize();

   return 0;
}
