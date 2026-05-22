/**
 * @file gmspips_reader.cpp
 * @brief Implements a reader for GAMS-based stochastic optimization problems.
 * @author bzfkempk
 * @date 19.03.2021
 *
 * This file provides an interface to read stochastic problem data from GAMS Data
 * Exchange (GDX) files and formulate it for the PIPS-IPM++ solver. It uses a
 * callback mechanism to feed the data into the PIPS-IPM++ API. The reader is
 * capable of handling problems where each scenario is in a separate GDX file or
 * all scenarios are combined in a single GDX file.
 */

#include "gmspips_reader.hpp"

#include "../../../Core/Interface/PIPSIPMppInterface.hpp"
#include "../../../Core/InteriorPointMethod/TerminationStatus.hpp"

#include <cstring>
#include <sstream>

const size_t MAX_PATH_LENGHT = 1024;

//! Function pointer for callbacks returning sizes or non-zero counts.
extern "C" typedef int (* FNNZ)(void* user_data, int id, int* nnz);
//! Function pointer for callbacks providing matrix data.
/* Row-major format */
extern "C" typedef int (* FMAT)(void* user_data, int id, int* krowM, int* jcolM, double* M);
//! Function pointer for callbacks providing vector data.
extern "C" typedef int (* FVEC)(void* user_data, int id, double* vec, int len);

extern "C" {

//! The MPI rank of the current process.
static int gms_rank{0};
//! Flag indicating if all data is in a single GDX file.
static bool allGDX{false};
//! The base name of the input GDX file(s).
static char fileName[MAX_PATH_LENGHT];
//! The total number of blocks/scenarios.
static int numBlocks = 0;
//! Log file pointer for debugging.
FILE* fLog;

/**
 * @def checkAndAlloc(blk)
 * @brief A macro to ensure that the data for a specific block (scenario) is loaded.
 *
 * This macro checks if the data for block `blk` has already been loaded. If not,
 * it allocates memory for the `GMSPIPSBlockData_t` struct and calls the `readBlock`
 * function to load the data from the corresponding GDX file. This provides
 * on-demand loading of scenario data.
 *
 * @param blk The ID of the block/scenario to load.
 */
#define checkAndAlloc(blk)                                                        \
   if (!blocks[blk])                                                                 \
   {                                                                                 \
      int rc;                                                                        \
      fprintf(fLog,"Block %d read on gms_rank %d\n", blk, gms_rank);                   \
      blocks[blk] = (GMSPIPSBlockData_t*) malloc(sizeof(GMSPIPSBlockData_t));        \
      if ( !allGDX )                                                                 \
      {                                                                              \
         char fname[MAX_PATH_LENGHT];                                                \
         int r = snprintf(fname, MAX_PATH_LENGHT, "%s%d.gdx", fileName, blk);        \
         if( r < 0 )  abort();                                                       \
         rc = readBlock(numBlocks,blk,0,1,fname,blocks[blk]);       \
      }                                                                              \
      else                                                                           \
         rc = readBlock(numBlocks,blk,0,1,fileName,blocks[blk]);    \
      if (rc) {fprintf(fLog,"Block %d read on gms_rank %d failed rc=%d\n", blk, gms_rank, rc); return rc;} \
   }

/**
 * @def nCB(nType)
 * @brief A macro to generate callback functions for retrieving problem dimensions.
 *
 * This macro generates functions like `fsizeni`, `fsizemA`, etc., which are
 * used as callbacks by PIPS-IPM++ to query the dimensions (number of variables,
 * constraints) of a specific block.
 *
 * @param nType The type of dimension to query (e.g., `ni` for variables, `mA` for equality constraints).
 */
#define nCB(nType)                                                   \
   int fsize##nType(void* user_data, int id, int* nnz)                  \
   {                                                                    \
      GMSPIPSBlockData_t** blocks = (GMSPIPSBlockData_t**) user_data;   \
      checkAndAlloc(id);                                                \
      GMSPIPSBlockData_t* blk = blocks[id];                             \
      assert(blk);                                                      \
      *nnz = blk->nType;                                                \
      fprintf(fLog,"nCB blk=%d " #nType " %d\n",id,*nnz);               \
      return 0;                                                         \
   }

nCB(ni)  //!< Generates `fsizeni` for number of variables.
nCB(mA)  //!< Generates `fsizemA` for number of equality constraints.
nCB(mC)  //!< Generates `fsizemC` for number of inequality constraints.
nCB(mBL) //!< Generates `fsizemBL` for number of linking equality constraints.
nCB(mDL) //!< Generates `fsizemDL` for number of linking inequality constraints.

/**
 * @def nnzCB(nnzType)
 * @brief A macro to generate callback functions for retrieving non-zero counts of matrices.
 *
 * This macro generates functions like `fnonzeroA`, `fnonzeroB`, etc., which are
 * used as callbacks by PIPS-IPM++ to query the number of non-zero elements in
 * the problem matrices for a specific block.
 *
 * @param nnzType The matrix type (e.g., `A`, `B`, `C`, `D`, `BL`, `DL`).
 */
#define nnzCB(nnzType)                                               \
   int fnonzero##nnzType(void* user_data, int id, int* nnz)             \
   {                                                                    \
      GMSPIPSBlockData_t** blocks = (GMSPIPSBlockData_t**) user_data;   \
      checkAndAlloc(id);                                                \
      GMSPIPSBlockData_t* blk = blocks[id];                             \
      assert(blk);                                                      \
      *nnz = blk->nnz##nnzType;                                         \
      fprintf(fLog,"nnzCB blk=%d " #nnzType " %d\n",id,*nnz);           \
      return 0;                                                         \
   }

nnzCB(A)  //!< Generates `fnonzeroA` for non-zeros in matrix A.
nnzCB(B)  //!< Generates `fnonzeroB` for non-zeros in matrix B.
nnzCB(C)  //!< Generates `fnonzeroC` for non-zeros in matrix C.
nnzCB(D)  //!< Generates `fnonzeroD` for non-zeros in matrix D.
nnzCB(BL) //!< Generates `fnonzeroBL` for non-zeros in matrix BL.
nnzCB(DL) //!< Generates `fnonzeroDL` for non-zeros in matrix DL.

/**
 * @def vecCB(vecType, size)
 * @brief A macro to generate callback functions for retrieving vector data.
 *
 * This macro generates functions like `fvecc`, `fvecxlow`, etc., which are
 * used as callbacks by PIPS-IPM++ to get the actual data for various problem vectors.
 *
 * @param vecType The vector type (e.g., `c`, `xlow`, `b`).
 * @param size The dimension of the vector, used for an assertion check.
 */
#define vecCB(vecType, size)                                         \
   int fvec##vecType(void* user_data, int id, double* vec, int len)     \
   {                                                                    \
      GMSPIPSBlockData_t** blocks = (GMSPIPSBlockData_t**) user_data;   \
      checkAndAlloc(id);                                                \
      GMSPIPSBlockData_t* blk = blocks[id];                             \
      assert(blk);                                                      \
      fprintf(fLog,"vecCB blk=%d " #vecType " len=%d allocLen %d\n",id,blk->size,len); \
      assert(len == blk->size);                                         \
      for( int i = 0; i < len; i++ ) {                                  \
         vec[i] = blk->vecType[i];                                      \
         fprintf(fLog,"  i=%d val=%g\n",i,vec[i]);                      \
      }                                                                 \
      return 0;                                                         \
   }

vecCB(c, ni)      //!< Generates `fvecc` for the cost vector.
vecCB(xlow, ni)   //!< Generates `fvecxlow` for the variable lower bounds vector.
vecCB(ixlow, ni)  //!< Generates `fvecixlow` for the variable lower bounds indicator vector.
vecCB(xupp, ni)   //!< Generates `fvecxupp` for the variable upper bounds vector.
vecCB(ixupp, ni)  //!< Generates `fvecixupp` for the variable upper bounds indicator vector.
vecCB(ixtyp, ni)  //!< Generates `fvecixtyp` for the variable type indicator vector.
vecCB(b, mA)      //!< Generates `fvecb` for the bound vector for the equality constraint matrix.
vecCB(clow, mC)   //!< Generates `fvecclow` for the lower bound vector for the inequality constraint matrix.
vecCB(iclow, mC)  //!< Generates `fveciclow` for the lower bound indicator vector for the inequality constraint matrix.
vecCB(cupp, mC)   //!< Generates `fveccupp` for the upper bound vector for the inequality constraint matrix.
vecCB(icupp, mC)  //!< Generates `fvecicupp` for the upper bound indicator vector for the inequality constraint.
vecCB(bL, mBL)    //!< Generates `fvecbL` for the bound vector for the linking equality constraint matrix.
vecCB(dlow, mDL)  //!< Generates `fvecdlow` for the lower bound vector for the inequality linking constraint matrix.
vecCB(idlow, mDL) //!< Generates `fvecidlow` for the lower bound indicator vector for the inequality linking constraint matrix.
vecCB(dupp, mDL)  //!< Generates `fvecdupp` for the upper bound vector for the inequality linking constraint matrix.
vecCB(idupp, mDL) //!< Generates `fvecidupp` for the upper bound indicator vector for the inequality linking constraint matrix.

/**
 * @def matCB(mat, mmat)
 * @brief A macro to generate callback functions for retrieving matrix data.
 *
 * This macro generates functions like `fmatA`, `fmatB`, etc., which are
 * used as callbacks by PIPS-IPM++ to get the matrix data in compressed row storage (CRS) format.
 *
 * @param mat The matrix identifier (e.g., `A`, `B`, `C`).
 * @param mmat The row dimension identifier for the matrix (e.g., `A` for matrix `A` and `B`).
 */
#define matCB(mat, mmat)                                                     \
   int fmat##mat(void* user_data, int id, int* krowM, int* jcolM, double* M) \
   {                                                                         \
      assert(krowM && jcolM && M);                                           \
      GMSPIPSBlockData_t** blocks = (GMSPIPSBlockData_t**) user_data;        \
      checkAndAlloc(id);                                                     \
      GMSPIPSBlockData_t* blk = blocks[id];                                  \
      assert(blk);                                                           \
      fprintf(fLog,"matCB blk=%d " #mat " mLen %d nzLen %" PRId64 "\n",id,blk->m##mmat,blk->nnz##mat); \
      if ( 0==blk->m##mmat )                                                 \
      {                                                                      \
        fprintf(fLog," empty\n"); \
        krowM[0] = 0;                                                        \
        return 0;                                                            \
      }                                                                      \
                                                                             \
      assert(blk->rm##mat);                                                  \
      for( int i = 0; i <= blk->m##mmat; i++ ) {                             \
         krowM[i] = blk->rm##mat[i];                                         \
         fprintf(fLog,"  i=%d krowM=%d\n",i,krowM[i]);                       \
      }                                                                      \
                                                                             \
      for( int k = 0; k < blk->nnz##mat; k++ ) {                             \
         jcolM[k] = blk->ci##mat[k];                                         \
         M[k] = blk->val##mat[k];                                            \
         fprintf(fLog,"  k=%d jcolM=%d M=%g\n",k,jcolM[k],M[k]);             \
      }                                                                      \
      return 0;                                                              \
   }

matCB(A, A)    //<! Generates `fmatA` for the linking variable blocks of the equality constraint matrix
matCB(B, A)    //<! Generates `fmatB` for the blocks of the equality constraint matrix
matCB(C, C)    //<! Generates `fmatC` for the linking variable blocks of the inequality constraint matrix
matCB(D, C)    //<! Generates `fmatD` for the blocks of the inequality constraint matrix
matCB(BL, BL)  //<! Generates `fmatBL` for the linking constraint blocks for the equality constraint matrix
matCB(DL, DL)  //<! Generates `fmatDL` for the linking constraint block for the inequality constraint matrix

/**
 * @brief Callback for getting the objective function constant.
 */
int fscalarobjconst(void* user_data, int id, double* scalar) {
  GMSPIPSBlockData_t** blocks = (GMSPIPSBlockData_t**) user_data;
  checkAndAlloc(id);
  GMSPIPSBlockData_t* blk = blocks[id];
  assert(blk);
  fprintf(fLog,"scalarCB blk=%d objconst\n",id);
  *scalar = blk->objconstant;
  return 0;
}

/**
 * @brief Callback for getting the number of non-zeros in the Hessian (Q), which is zero for LPs.
 */
int fnonzeroQ(void*, int, int* nnz) {
   *nnz = 0;
   return 0;
}

/**
 * @brief Callback for getting the data of the Hessian matrix (Q), which is empty for LPs.
 */
int fmatQ(void* user_data, int id, int* krowM, int*, double*) {
   GMSPIPSBlockData_t* blk = ((GMSPIPSBlockData_t**) user_data)[id];
   assert(blk);

   // The row pointer array for an empty matrix should contain only a single zero.
   for (int i = 0; i <= blk->ni; i++)
      krowM[i] = 0;

   return 0;
}
} /* extern C */

gmspips_reader::gmspips_reader(std::string path_to_problem_, size_t n_blocks_) : pips_reader(std::move(path_to_problem_), n_blocks_) {
   // Initialize the GAMS-PIPS I/O library.
   initGMSPIPSIO();

   // Resize the vector of block data pointers to be able to hold all blocks.
   blocks.resize(n_blocks);

   // Store the MPI rank of the current process.
   gms_rank = PIPS_MPIgetRank();

   // Check if the problem is stored in a single GDX file or multiple files.
   const std::string gdx_end = ".gdx";
   if (gdx_end.size() <= path_to_problem.size() && std::equal(gdx_end.rbegin(), gdx_end.rend(), path_to_problem.rbegin()))
      allGDX = true;

   // Copy the problem path to a character array for use with C-style file I/O.
   assert(path_to_problem.size() < MAX_PATH_LENGHT);
   strcpy(fileName, path_to_problem.c_str());

   // Set up logging for this MPI rank.
   const std::string log_file = log_reading ? "log" + std::to_string(gms_rank) + ".txt" : "/dev/null";
   fLog = fopen(log_file.c_str(), "w+");
   fprintf(fLog, "PIPS Log for gms_rank %d\n", gms_rank);

   // Store the total number of blocks (scenarios).
   numBlocks = n_blocks;
}

gmspips_reader::~gmspips_reader() {
   // Free the memory allocated for each block's data.
   for (auto& block : blocks) {
      freeBlock(block);
      free(block);
   }

   // Close the log file.
   fclose(fLog);
}

std::unique_ptr<DistributedInputTree> gmspips_reader::read_problem() {
   // Set up function pointers to all the C-style callbacks defined above.
   FNNZ fsni = &fsizeni;
   FNNZ fsmA = &fsizemA;
   FNNZ fsmC = &fsizemC;
   FNNZ fsmBL = &fsizemBL;
   FNNZ fsmDL = &fsizemDL;
   FNNZ fnnzQ = &fnonzeroQ;
   FNNZ fnnzA = &fnonzeroA;
   FNNZ fnnzB = &fnonzeroB;
   FNNZ fnnzC = &fnonzeroC;
   FNNZ fnnzD = &fnonzeroD;
   FNNZ fnnzBL = &fnonzeroBL;
   FNNZ fnnzDL = &fnonzeroDL;
   FVEC fc = &fvecc;
   FVEC fxlow = &fvecxlow;
   FVEC fixlow = &fvecixlow;
   FVEC fxupp = &fvecxupp;
   FVEC fixupp = &fvecixupp;
   FVEC fixtyp = &fvecixtyp;
   FVEC fb = &fvecb;
   FVEC fclow = &fvecclow;
   FVEC ficlow = &fveciclow;
   FVEC fcupp = &fveccupp;
   FVEC ficupp = &fvecicupp;
   FVEC fbL = &fvecbL;
   FVEC fdlow = &fvecdlow;
   FVEC fidlow = &fvecidlow;
   FVEC fdupp = &fvecdupp;
   FVEC fidupp = &fvecidupp;
   FSCALAR fobjconst = &fscalarobjconst;

   FMAT fA = &fmatA;
   FMAT fB = &fmatB;
   FMAT fC = &fmatC;
   FMAT fD = &fmatD;
   FMAT fBL = &fmatBL;
   FMAT fDL = &fmatDL;
   FMAT fQ = &fmatQ;

   // Build the problem tree structure for PIPS-IPM++.
   // The user_data pointer for the nodes is a pointer to the vector of GMSPIPSBlockData_t pointers.
   // Create the root node (id 0).
   std::unique_ptr<DistributedInputTree::DistributedInputNode> data_root = std::make_unique<DistributedInputTree::DistributedInputNode>(blocks.data(), 0, fsni, fsmA, fsmBL, fsmC, fsmDL, fQ, fnnzQ, fc, fA, fnnzA, fB, fnnzB, fBL, fnnzBL, fb, fbL,
         fC, fnnzC, fD, fnnzD, fDL, fnnzDL, fclow, ficlow, fcupp, ficupp, fdlow, fidlow, fdupp, fidupp, fxlow, fixlow, fxupp, fixupp, fixtyp, fobjconst, false);
   std::unique_ptr<DistributedInputTree> root = std::make_unique<DistributedInputTree>(std::move(data_root));

   // Create and add child nodes for each scenario (block 1 to N-1).
   for (int blk = 1; blk < numBlocks; blk++) {
      std::unique_ptr<DistributedInputTree::DistributedInputNode> data = std::make_unique<DistributedInputTree::DistributedInputNode>(blocks.data(), blk, fsni, fsmA, fsmBL, fsmC, fsmDL, fQ, fnnzQ, fc, fA, fnnzA, fB, fnnzB, fBL, fnnzBL, fb,
            fbL, fC, fnnzC, fD, fnnzD, fDL, fnnzDL, fclow, ficlow, fcupp, ficupp, fdlow, fidlow, fdupp, fidupp, fxlow, fixlow, fxupp, fixupp, fixtyp, fobjconst, false);

      root->add_child(std::make_unique<DistributedInputTree>(std::move(data)));
   }

   return root;
}

void gmspips_reader::write_solution(PIPSIPMppInterface& solver_instance, const std::string& file_name) const {

   // Do not write a solution if the solver did not terminate successfully.
   if (solver_instance.termination_status() != TerminationStatus::SUCCESSFUL_TERMINATION) {
      if (my_rank == 0)
         std::cout << "Not printing solution even though requested - PIPSIPMpp solve did not terminate successfully!\n";

      return;
   }

   // Gather all solution components from the solver.
   const double objective = solver_instance.getObjective();
   auto primalSolVec = solver_instance.gatherPrimalSolution();
   auto dualSolEqVec = solver_instance.gatherDualSolutionEq();
   auto dualSolIneqVec = solver_instance.gatherDualSolutionIneq();
   auto dualSolVarBounds = solver_instance.gatherDualSolutionVarBounds();

   auto eqValues = solver_instance.gatherEqualityConsValues();
   auto ineqValues = solver_instance.gatherInequalityConsValues();

   // Rank 0 is responsible for writing the solution.
   printf("numcol: %d numrow: %d\n", primalSolVec.size(), dualSolEqVec.size());
   if (PIPS_MPIgetRank() == 0) {
      const int rc = writeSolution(file_name.c_str(), primalSolVec.size(), dualSolEqVec.size(), dualSolIneqVec.size(), objective, gdxobjcoef(),
            primalSolVec.data(), dualSolVarBounds.data(), eqValues.data(), ineqValues.data(), dualSolEqVec.data(), dualSolIneqVec.data(), write_gdx_,
            print_sol_, pips_eps0); // Pass the new printToStdout flag

      // Report the outcome of the write operation.
      if (0 == rc) {
         if (print_sol_) {
            std::cout << "Solution printed to stdout.\n";
         }

         if (write_gdx_) {
            std::cout << "Solution written to " << file_name << "_sol.gdx\n";
         }
      }
      else if (-1 == rc) {
         std::cout << "Error reading " << file_name << ".map. Unable to print to stdout or write GDX\n";
      }
      else if (-2 == rc) {
         if (print_sol_) {
            std::cout << "Solution printed to stdout.\n";
         }
         std::cout << "Could not access " << file_name << ".map (needed for GDX output).\n";
      }
      else if (-3 == rc) {
         if (print_sol_) {
            std::cout << "Solution printed to stdout.\n";
         }
         std::cout << "Could not open " << file_name << "_dict.gdx (needed for GDX output).\n";
      }
      else {
         std::cout << "Other error writing solution: rc=" << rc << "\n";
      }
   }
}

/**
 * @brief Retrieves the objective function coefficient from the GDX data.
 *
 * This is used to correctly scale the objective value when writing the solution.
 * @return The objective coefficient, or 1.0 if not available.
 */
double gmspips_reader::gdxobjcoef() const {
   if (!blocks.empty() && blocks[0] != NULL)
      return blocks[0]->gdxobjcoef;
   else
      return 1.0;
}

/**
 * @brief sets whether the solution should be written to a GDX file and/or printed to the terminal
 *
 * @param write flag to indicate if the solution should be written to a GDX file.
 * @param print flag to indicate if the solution should be printed to the terminal
 */
void gmspips_reader::set_solution_output(bool write, bool print) {
   write_gdx_ = write;
   print_sol_ = print;
}
