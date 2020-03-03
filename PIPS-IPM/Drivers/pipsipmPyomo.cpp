#include "StochInputTree.h"
#include "PIPSIpmInterface.h"
#include "GondzioStochSolver.h"
#include "GondzioStochLpSolver.h"
#include "sFactoryAug.h"
#include "sFactoryAugMumpsLeaf.h"
#include "sFactoryAugSchurLeaf.h"

#include "mpi.h"

#include "pyomopipsIO.h"

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>

#include <iostream>
#include <fstream>
#include <string>

#define BICGSTAB
#define LINKING_CONS 1

extern int gOuterSolve;
extern int gInnerSCsolve;

extern "C" typedef int (*FNNZ)(void* user_data, int id, int* nnz);
/* Row-major format */
extern "C" typedef int (*FMAT)(void* user_data, int id, int* krowM, int* jcolM, double* M);

extern "C" typedef int (*FVEC)(void* user_data, int id, double* vec, int len);

/** Problem parameters and data */
class ProbData
{
public: //data
  int nScenarios;
  std::vector<PyomoBlock> blocks;

public: //methods
  ProbData(int nScenarios)
  {
     this->nScenarios = nScenarios;
  };

//  ~ProbData();
};

static int my_rank = 0;
static int mpi_size = 0;

static std::string file_name;
static ofstream logfile;
static int n_scenarios;
static const PyomoReader reader;

static std::vector<PyomoBlock> blocks;

extern "C" {

void checkAndAlloc(int block_id)
{
   assert( -1 <= block_id && block_id < n_scenarios );

   if( blocks.at(block_id).isDummyBlock() )
   {
      logfile << "Start reading block " << block_id << " on rank " << my_rank << "\n";

      const bool success = reader.readBlock(blocks[block_id], file_name, my_rank);
      if (!success)
         logfile << "Reading of block " << block_id << " on rank " << my_rank << " failed\n";
      else
         logfile << "Reading of block " << block_id << " on rank " << my_rank << " sucessful\n";

      if(!success)
         assert(false);
   }
};

/* callbacks for problem sizes m rows and n columns */
int n_cols(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.n_coli;
   return 0;
}

int m_eq(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.mA;
   return 0;
}

int m_ineq(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.mC;
   return 0;
}

int m_eq_link(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.mBL;
   return 0;
}

int m_ineq_link(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.mDL;
   return 0;
}

/* callbacks for non-zeros in matrices - stage1 is linking variables stage two is non-linking vars */
int nnz_mat_eq_stage1(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.nnzA;
   // * nnz = ?
   return 0;
}


int nnz_mat_ineq_stage1(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.nnzC;
   return 0;
}

int nnz_mat_eq_stage2(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.nnzB;
   return 0;
}


int nnz_mat_ineq_stage2(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.nnzD;
   return 0;
}

int nnz_mat_eq_link(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.nnzBL;
   return 0;
}

int nnz_mat_ineq_link(void* user_data, int id, int* nnz)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   *nnz = block.nnzDL;
   return 0;
}

/* callbacks for vectors b, xlow, xupp, ixlow, ixupp, clow, cupp, iclow, icupp, obj */
int vec_b(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.b, block.b + len, vec);
   return 0;
}

int vec_b_link(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.bL, block.bL + len, vec);
   return 0;
}

int vec_cupp(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.cupp, block.cupp + len, vec);
   return 0;
}

int vec_cupp_link(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.dupp, block.dupp + len, vec);
   return 0;
}

int vec_icupp(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.icupp, block.icupp + len, vec);
   return 0;
}

int vec_icupp_link(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.idupp, block.idupp + len, vec);
   return 0;
}

int vec_clow(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.clow, block.clow + len, vec);
   return 0;
}

int vec_clow_link(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.dlow, block.dlow + len, vec);
   return 0;
}

int vec_iclow(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.iclow, block.iclow + len, vec);
   return 0;
}

int vec_iclow_link(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.idlow, block.idlow + len, vec);
   return 0;
}

int vec_obj(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.c, block.c + len, vec);
   return 0;
}

int vec_xlow(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.xlow, block.xlow + len, vec);
   return 0;
}

int vec_ixlow(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.ixlow, block.ixlow + len, vec);
   return 0;
}

int vec_xupp(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.xupp, block.xupp + len, vec);
   return 0;
}

int vec_ixupp(void* user_data, int id, double* vec, int len)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.ixupp, block.ixupp + len, vec);
   return 0;
}

/* callbacks for matrices */
int mat_eq_stage1(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.rmA, block.rmA+ block.mA, jcolM);
   std::copy(block.ciA, block.ciA+ block.nnzA, M);
   std::copy(block.valA, block.valA + block.nnzA, krowM);
   return 0;
}

int mat_eq_link(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.rmBL, block.rmBL + block.mBL, jcolM);
   std::copy(block.ciBL, block.ciBL + block.nnzBL, M);
   std::copy(block.valBL, block.valBL + block.nnzBL, krowM);
   return 0;
}

int mat_eq_stage2(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.rmB, block.rmB + block.mA, jcolM);
   std::copy(block.ciB, block.ciB + block.nnzB, M);
   std::copy(block.valB, block.valB + block.nnzB, krowM);
   return 0;
}

int mat_ineq_stage1(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.rmC, block.rmC + block.mC, jcolM);
   std::copy(block.ciC, block.ciC + block.nnzC, M);
   std::copy(block.valC, block.valC + block.nnzC, krowM);
   return 0;
}

int mat_ineq_link(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.rmDL, block.rmDL + block.mDL, jcolM);
   std::copy(block.ciDL, block.ciDL + block.nnzDL, M);
   std::copy(block.valDL, block.valDL + block.nnzDL, krowM);
    return 0;
}

int mat_ineq_stage2(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( -1 <= id && id < n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id + 1);

   std::copy(block.rmD, block.rmD + block.mC, jcolM);
   std::copy(block.ciD, block.ciD + block.nnzD, M);
   std::copy(block.valD, block.valD + block.nnzD, krowM);
   return 0;
}


/* dummy callbacks for empty vec/nnz/mat */
int nnz_all_zero(void* user_data, int id, int* nnz)
{
   *nnz = 0;
   return 0;
}

int vec_all_zero(void* user_data, int id, double* vec, int len)
{
   int i;
   for( i = 0; i < len; i++ )
      vec[i] = 0.0;

   return 0;
}

int mat_all_zero(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
    return 0;
}


} /* extern C */

static void setParams(ScalerType& scaler_type, bool& stepDiffLp, bool& presolve, bool& printsol, const char* paramname)
{
   if( strcmp(paramname, "scale") == 0 || strcmp(paramname, "scaleEqui") == 0 )
      scaler_type = SCALER_EQUI_STOCH;
   else if( strcmp(paramname, "scaleGeo") == 0 )
      scaler_type = SCALER_GEO_STOCH;
   else if( strcmp(paramname, "scaleGeoEqui") == 0 )
      scaler_type = SCALER_GEO_EQUI_STOCH;
   else if( strcmp(paramname, "stepLp") == 0 )
      stepDiffLp = true;
   else if( strcmp(paramname, "presolve") == 0 )
      presolve = true;
   else if( strcmp(paramname, "printsol") == 0 )
      printsol = true;
}

int main(int argc, char ** argv)
{
   MPI_Init(&argc, &argv);

   MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
   MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

   const double t0 = MPI_Wtime();

   /* initialize parameters */
   ScalerType scaler_type = SCALER_NONE;
   bool stepDiffLp = false;
   bool presolve = false;
   bool printsol = false;

   if ( (argc < 3) || (argc > 7) )
   {
      std::cout << "Usage: " << argv[0] << " num_blocks file_name [scale] [stepLp] [presolve] [printsol]" << std::endl;
      std::cout << "Expecting files to be of the form file_name_i, where i specifies a block from 0 to num_blocks!" << std::endl;
      exit(1);
   }

   n_scenarios = atoi(argv[1]);
   file_name = argv[2];

   for( int i = 4; i <= argc; i++ )
      setParams(scaler_type, stepDiffLp, presolve, printsol, argv[i - 1]);

   ProbData probData(n_scenarios);
   blocks.reserve(n_scenarios+ 1);
   std::fill(blocks.begin(), blocks.end(), PyomoBlock() );

   // set callbacks
   /* problem dimensions */
   FNNZ nCall = &n_cols;
   FNNZ myCall = &m_eq;
   FNNZ mzCall = &m_ineq;
   FNNZ mylCall = &m_eq_link;
   FNNZ mzlCall = &m_ineq_link;

   /* non-zeros */
   FNNZ fnnzQ = &nnz_all_zero;
   FNNZ fnnzA = &nnz_mat_eq_stage1;
   FNNZ fnnzB = &nnz_mat_eq_stage2;

   FNNZ fnnzC = &nnz_mat_ineq_stage1;
   FNNZ fnnzD = &nnz_mat_ineq_stage2;

   /* vectors */

   /* objective */
   FVEC fc = &vec_obj;

   /* rhs equalities */
   FVEC fb = &vec_b;

   /* upper lower bound inequalities */
   FVEC fclow = &vec_clow;
   FVEC ficlow = &vec_iclow;

   FVEC fcupp = &vec_cupp;
   FVEC ficupp = &vec_icupp;

   /* bounds variables */
   FVEC fxlow = &vec_xlow;
   FVEC fixlow = &vec_ixlow;

   FVEC fxupp = &vec_xupp;
   FVEC fixupp = &vec_ixupp;

   /* matrices */

   FMAT fQ = &mat_all_zero;
   FMAT fA = &mat_eq_stage1;
   FMAT fB = &mat_eq_stage2;
   FMAT fC = &mat_ineq_stage1;
   FMAT fD = &mat_ineq_stage2;

   /* linking parts of everything */
 #if LINKING_CONS

   /* non-zeros */
   FNNZ fnnzBl = &nnz_mat_eq_link;
   FNNZ fnnzDl = &nnz_mat_ineq_link;

   /* vectors */

   /* rhs equalities */
   FVEC fbl = &vec_b_link;

   /* upper lower bound inequalities */
   FVEC fdllow = &vec_clow_link;
   FVEC fidllow = &vec_iclow_link;

   FVEC fdlupp = &vec_cupp_link;
   FVEC fidlupp = &vec_icupp_link;

   /* matrices */
   FMAT fBl = &mat_eq_link;
   FMAT fDl = &mat_ineq_link;

 #else
   // TODO
   FNNZ fnnzBl = &nnzAllZero;
   FVEC fbl = &vecAllZero;
   FMAT fBl = &matAllZero;

   FMAT fDl = &matAllZero;
   FNNZ fnnzDl = &nnzAllZero;

   FVEC fdlupp = &vecAllZero;
   FVEC fdllow = &vecAllZero;
   FVEC fidlupp = &vecAllZero;
   FVEC fidllow = &vecAllZero;
 #endif

 #if LINKING_CONS
   //build the problem tree
   StochInputTree::StochInputNode dataLinkCons(&probData, 0,
                   nCall, myCall, mylCall, mzCall, mzlCall,
                   fQ, fnnzQ, fc,
                   fA, fnnzA,
                   fB, fnnzB,
                   fBl, fnnzBl,
                   fb, fbl,
                   fC, fnnzC,
                   fD, fnnzD,
                   fDl, fnnzDl,
                   fclow, ficlow, fcupp, ficupp,
                   fdllow, fidllow, fdlupp, fidlupp,
                   fxlow, fixlow, fxupp, fixupp, false );

   StochInputTree* root = new StochInputTree(dataLinkCons);
 #else
   assert(false); // TODO
 #endif


   for( int id = 1; id <= n_scenarios; id++ ) {
 #if LINKING_CONS
      StochInputTree::StochInputNode dataLinkConsChild(&probData, id,
                nCall, myCall, mylCall, mzCall, mzlCall,
                fQ, fnnzQ, fc,
                fA, fnnzA,
                fB, fnnzB,
                fBl, fnnzBl,
                fb, fbl,
                fC, fnnzC,
                fD, fnnzD,
                fDl, fnnzDl,
                fclow, ficlow, fcupp, ficupp,
                fdllow, fidllow, fdlupp, fidlupp,
                fxlow, fixlow, fxupp, fixupp, false);

      root->AddChild(new StochInputTree(dataLinkConsChild));
 #else
      assert(false); // TODO
 #endif

   }

   if( my_rank == 0 )
      std::cout << "Using a total of " << mpi_size << " MPI processes." << std::endl;

   /* use BiCGStab for outer solve */
   gOuterSolve = 2;
   gInnerSCsolve = 0;
 #if defined(WITH_MUMPS_LEAF)
   PIPSIpmInterface<sFactoryAugMumpsLeaf, GondzioStochSolver> pipsIpm(root, MPI_COMM_WORLD, SCALER_EQUI_STOCH, PRESOLVER_NONE);
 #elif defined(WITH_PARDISO) && !defined(PARDISO_BLOCKSC)
   PIPSIpmInterface<sFactoryAugSchurLeaf, GondzioStochSolver> pipsIpm(root, MPI_COMM_WORLD, SCALER_EQUI_STOCH, PRESOLVER_NONE);
 #else
   PIPSIpmInterface<sFactoryAug, GondzioStochSolver> pipsIpm(root, MPI_COMM_WORLD, SCALER_EQUI_STOCH, PRESOLVER_NONE);
 #endif

   if( my_rank == 0 )
      std::cout << "PIPSIpmInterface created" << std::endl;

   if( my_rank == 0 )
      std::cout << "solving..." << std::endl;

   pipsIpm.go();

   const double tn = MPI_Wtime();
   const double objective = pipsIpm.getObjective();

   if( my_rank == 0 )
   {
      std::cout << "solving finished ... objective value: " << objective << std::endl;
      std::cout << "solving took " << tn-t0 << " seconds " << std::endl;
   }

   delete root;
   // todo : free all blocks in the blocks vector
   MPI_Finalize();

   return 0;
}
