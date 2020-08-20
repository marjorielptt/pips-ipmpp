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
#include <algorithm>
#include <fstream>
#include <numeric>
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
static const PyomoReader* reader;

static std::vector<PyomoBlock> blocks(n_scenarios + 1);

extern "C" {

void checkAndAlloc(int block_id)
{
   assert( 0 <= block_id && block_id <= n_scenarios );

   if( blocks.at(block_id).isDummyBlock() )
   {
      if( my_rank == 0 )
         logfile << "Start reading block " << block_id << " on rank " << my_rank << "\n";

      std::cout << "Start reading block " << block_id << " on rank " << my_rank << "\n";
      const bool success = reader->readBlockInOrder(blocks[block_id], file_name, block_id);
      if (!success)
      {
         if( my_rank == 0 )
            logfile << "Reading of block " << block_id << " on rank " << my_rank << " failed\n";
         std::cerr << "Reading of block " << block_id << " on rank " << my_rank << " failed\n";
         std::cerr << "Aborting ..." << std::endl;

         PIPS_MPIabortFatal(MPI_COMM_WORLD, "Could not read problem properly", "pipsipmPyomo.cpp", "checkAndAlloc");
      }
      else
         if( my_rank == 0 )
            logfile << "Reading of block " << block_id << " on rank " << my_rank << " successful\n";

      if(!success)
         assert(false);
   }
};

/* callbacks for problem sizes m rows and n columns */
int n_cols(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.n_coli;
   return 0;
}

int m_eq(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.mA;
   return 0;
}

int m_ineq(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.mC;
   return 0;
}

int m_eq_link(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.mBL;
   return 0;
}

int m_ineq_link(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.mDL;
   return 0;
}

/* callbacks for non-zeros in matrices - stage1 is linking variables stage two is non-linking vars */
int nnz_mat_eq_stage1(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.nnzA;
   return 0;
}


int nnz_mat_ineq_stage1(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.nnzC;
   return 0;
}

int nnz_mat_eq_stage2(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.nnzB;
   return 0;
}


int nnz_mat_ineq_stage2(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.nnzD;
   return 0;
}

int nnz_mat_eq_link(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.nnzBL;
   return 0;
}

int nnz_mat_ineq_link(void* user_data, int id, int* nnz)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   *nnz = block.nnzDL;
   return 0;
}

/* callbacks for vectors b, xlow, xupp, ixlow, ixupp, clow, cupp, iclow, icupp, obj */
int vec_b(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.b.begin(), block.b.end(), vec);
   return 0;
}

int vec_b_link(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.bL.begin(), block.bL.end(), vec);
   return 0;
}

int vec_cupp(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.cupp.begin(), block.cupp.end(), vec);
   return 0;
}

int vec_cupp_link(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.dupp.begin(), block.dupp.end(), vec);
   return 0;
}

int vec_icupp(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.icupp.begin(), block.icupp.end(), vec);
   return 0;
}

int vec_icupp_link(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.idupp.begin(), block.idupp.end(), vec);
   return 0;
}

int vec_clow(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.clow.begin(), block.clow.end(), vec);
   return 0;
}

int vec_clow_link(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.dlow.begin(), block.dlow.end(), vec);
   return 0;
}

int vec_iclow(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.iclow.begin(), block.iclow.end(), vec);
   return 0;
}

int vec_iclow_link(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.idlow.begin(), block.idlow.end(), vec);
   return 0;
}

int vec_obj(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.c.begin(), block.c.end(), vec);
   return 0;
}

int vec_xlow(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.xlow.begin(), block.xlow.end(), vec);
   return 0;
}

int vec_ixlow(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.ixlow.begin(), block.ixlow.end(), vec);
   return 0;
}

int vec_xupp(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.xupp.begin(), block.xupp.end(), vec);
   return 0;
}

int vec_ixupp(void* user_data, int id, double* vec, int len)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.ixupp.begin(), block.ixupp.end(), vec);
   return 0;
}

/* callbacks for matrices */
int mat_eq_stage1(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.ciA.begin(), block.ciA.end(), jcolM);
   std::copy(block.valA.begin(), block.valA.end(), M);
   std::copy(block.rmA.begin(), block.rmA.end(), krowM);
   return 0;
}

int mat_eq_link(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert(  0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.rmBL.begin(), block.rmBL.end(), krowM);
   std::copy(block.ciBL.begin(), block.ciBL.end(), jcolM);
   std::copy(block.valBL.begin(), block.valBL.end(), M);
   return 0;
}

int mat_eq_stage2(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.rmB.begin(), block.rmB.end(), krowM);
   std::copy(block.ciB.begin(), block.ciB.end(), jcolM);
   std::copy(block.valB.begin(), block.valB.end(), M);
   return 0;
}

int mat_ineq_stage1(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.rmC.begin(), block.rmC.end(), krowM);
   std::copy(block.ciC.begin(), block.ciC.end(), jcolM);
   std::copy(block.valC.begin(), block.valC.end(), M);
   return 0;
}

int mat_ineq_link(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.rmDL.begin(), block.rmDL.end(), krowM);
   std::copy(block.ciDL.begin(), block.ciDL.end(), jcolM);
   std::copy(block.valDL.begin(), block.valDL.end(), M);
    return 0;
}

int mat_ineq_stage2(void* user_data, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id <= n_scenarios );
   checkAndAlloc(id);
   const PyomoBlock& block = blocks.at(id);

   std::copy(block.rmD.begin(), block.rmD.end(), krowM);
   std::copy(block.ciD.begin(), block.ciD.end(), jcolM);
   std::copy(block.valD.begin(), block.valD.end(), M);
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

template <class FORMULATION, class IPMSOLVER>
static void writeSolutionXML(PIPSIpmInterface<FORMULATION, IPMSOLVER>& ipm_interface)
{
    /// get objective
   const double objective = ipm_interface.getObjective();

   /// gather primal residuals and abs errors
   std::vector<double> primal_resids_eq = ipm_interface.gatherPrimalResidsEQ();
   std::vector<double> primal_resids_ineq_up = ipm_interface.gatherPrimalResidsIneqUp();
   std::vector<double> primal_resids_ineq_low = ipm_interface.gatherPrimalResidsIneqLow();

   /// gather dual residuals and errors
   std::vector<double> dual_resids = ipm_interface.gatherDualResids();

   /// gather primal solution
   std::vector<double> x_vals = ipm_interface.gatherPrimalSolution();


   /// gather dual solution
   std::vector<double> eq_duals = ipm_interface.gatherDualSolutionEq();
   std::vector<double> ineq_duals = ipm_interface.gatherDualSolutionIneq();

   /* reduced costs */
   std::vector<double> vars_duals = ipm_interface.gatherDualSolutionVarBounds();

   /// gather slacks
   std::vector<double> slacks_ineq_up = ipm_interface.gatherSlacksInequalityUp();
   std::vector<double> slacks_ineq_low = ipm_interface.gatherSlacksInequalityLow();
   std::vector<double> slacks_vars_up = ipm_interface.gatherSlacksVarsUp();
   std::vector<double> slacks_vars_low = ipm_interface.gatherSlacksVarsLow();

   std::vector<unsigned int> col_block_lengths(n_scenarios + 1);
   std::vector<unsigned int> rowA_block_lengths(n_scenarios + 2);
   std::vector<unsigned int> rowC_block_lengths(n_scenarios + 2);
   ipm_interface.allgatherBlocksizes(col_block_lengths, rowA_block_lengths, rowC_block_lengths);

   /// write solution
   if( my_rank == 0 )
   {
      assert( std::accumulate(col_block_lengths.begin(), col_block_lengths.end(), decltype(col_block_lengths)::value_type(0)) == x_vals.size() );
      assert( std::accumulate(rowA_block_lengths.begin(), rowA_block_lengths.end(), decltype(rowA_block_lengths)::value_type(0)) == eq_duals.size() );
      assert( std::accumulate(rowC_block_lengths.begin(), rowC_block_lengths.end(), decltype(rowC_block_lengths)::value_type(0)) == ineq_duals.size() );
      std::ofstream sol;
      sol.open("pips.sol");
      if( !sol.is_open() )
      {
         std::cout << "error when trying to create the sol-file pips.sol - cannot write solution" << std::endl;
         return;
      }

      const double max_res_eq = *std::max_element(primal_resids_eq.begin(), primal_resids_eq.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); });
      const double max_res_inequp = *std::max_element(primal_resids_ineq_up.begin(), primal_resids_ineq_up.end(),
            [](const double& a, const double& b){ return std::abs(a) < std::abs(b); });
      const double max_res_ineqlow = *std::max_element(primal_resids_ineq_low.begin(), primal_resids_ineq_low.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); });

      const double max_primal_res = std::max( std::max(max_res_eq, max_res_ineqlow), max_res_inequp );

      const double max_dual_res = *std::max_element( dual_resids.begin(), dual_resids.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); });
      const double max_primal_solution = *std::max_element(x_vals.begin(), x_vals.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); });
      const double max_eq_dual = *std::max_element(eq_duals.begin(), eq_duals.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );
      const double max_ineq_dual = *std::max_element(ineq_duals.begin(), ineq_duals.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );
      const double max_vars_dual = *std::max_element(vars_duals.begin(), vars_duals.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );

      const double max_dual = std::max( max_eq_dual, max_ineq_dual );

      const double max_slack_ineq_up = *std::max_element(slacks_ineq_up.begin(), slacks_ineq_up.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );
      const double max_slack_ineq_low = *std::max_element(slacks_ineq_low.begin(), slacks_ineq_low.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );
      const double max_slack_vars_up = *std::max_element(slacks_vars_up.begin(), slacks_vars_up.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );
      const double max_slack_vars_low = *std::max_element(slacks_vars_low.begin(), slacks_vars_low.end(),
            [](const double& a, const double& b) { return std::abs(a) < std::abs(b); } );

      const double max_slack = std::max( std::max(max_slack_ineq_up, max_slack_ineq_low), std::max(max_slack_vars_low, max_slack_vars_up) );

      sol.precision(16);
      sol << "<?xml version = \"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
      sol << "<PIPSsolution version=\"1.0\">\n";
      /// write the header
      sol << "<header\n";
      sol << "   objectiveValue=\"" << objective << "\"\n";
   //   sol <<    solutionStatusValue="1"
   //      primalFeasible="1"
   //            dualFeasible="1"
   //   sol << "   ipmInterations=\"" << iter << "\"\n";
      sol << "/>\n";

      /// write the quality part
      sol << "<quality\n";
   //           epRHS="9.9999999999999995e-07"
   //           epOpt="9.9999999999999995e-07"
   //   sol << "   maxPrimalInfeas=\"" << max_primal_res << "\"\n";
   //   sol << "   maxDualInfeas=\"" << max_dual_res << "\"\n";
      sol << "   maxPrimalResidual=\"" << max_primal_res << "\"\n";
      sol << "   maxDualResidual=\"" << max_dual_res << "\"\n";
      sol << "   maxX=\"" << max_primal_solution << "\"\n";
      sol << "   maxPi=\"" << max_dual << "\"\n";
      sol << "   maxSlack=\"" << max_slack << "\"\n";
      sol << "   maxRedCost=\"" << max_vars_dual << "\"\n";
      sol << "/>\n";

      /// write all constraints
      sol << "<linearConstraints>\n";


      /// equality constraints
      unsigned int offset = 0;
      for( unsigned int block = 0; block < rowA_block_lengths.size(); ++block )
      {
         /* 0 to n block */
         if( block != static_cast<unsigned int>(n_scenarios) + 1 )
         {
            for( unsigned int i = 0; i < rowA_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"eq_b" << block << "_" << i << "\" slack=\"" << primal_resids_eq[offset] << "\" dual=\"" << eq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
         /* linking block */
         else
         {
            for( unsigned int i = 0; i < rowA_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"eq_bl" << "_" << i << "\" slack=\"" << primal_resids_eq[offset] << "\" dual=\"" << eq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
      }
      assert( offset == eq_duals.size() );

      /// inequality constraints
      offset = 0;
      for( unsigned int block = 0; block < rowC_block_lengths.size(); ++block )
      {
         /* 0 to n block */
         if( block != static_cast<unsigned int>(n_scenarios) + 1 )
         {
            for( unsigned int i = 0; i < rowC_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"ineq_b" << block << "_" << i << "\" slack_lower=\"" << slacks_ineq_low[offset] << "\" slack_upper=\"" <<
                     slacks_ineq_up[offset] << "\" dual=\"" << ineq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
         /* linking block */
         else
         {
            for( unsigned int i = 0; i < rowC_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"ineq_bl" << "_" << i << "\" slack_lower=\"" << slacks_ineq_low[offset] << "\" slack_upper=\"" <<
                     slacks_ineq_up[offset] << "\" dual=\"" << ineq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
      }
      assert( offset == ineq_duals.size() );
      sol <<  "</linearConstraints>\n";

      /// write out the variables
      sol << "<variables>\n";

      offset = 0;
      for( unsigned int block = 0; block < col_block_lengths.size(); ++block )
      {
         /* 0 to n block */
         for( unsigned int i = 0; i < col_block_lengths[block]; ++i )
         {
            sol << "   <variable name=\"var_b" << block << "_" << i << "\" index=\"" << offset << "\" value=\"" << x_vals[offset] << "\" reducedCost=\"" <<
                  vars_duals[offset] << "\"/>\n";
            offset++;
         }
      }
      assert( offset == x_vals.size() );

      sol << "</variables>\n";
      sol << "</PIPSsolution>\n";
      sol.close();
   }
   return;
}


/*
 * call like
 * mpirun -np 2 ~/git/PIPS_beamme/build/pipsipmPyomo 2 ~/git/PIPS_beamme/PIPS-IPM/Drivers/pyomoTest/Block presolve scaleGeo
 *
 * mpirun -np [NumberMPIThreads] [relative or absolute path to executable] [Number of Blocks] [Relative or Absolute Path to the Problem Files] [presolve] [scaling] [stepLP]
 *
 * setting presolve currently has no effect
 * Relative or absolute path to the problem files:
 *
 * If you called your files ABC0.txt ... ABCN.txt
 * with N the number of blocks then the filename specified must only be ABC
 *
 * File ending so far must be .txt
 */
// TODO: check presolve on Callback Example and let user enable it
// TODO: the reader should not loop over the files a thousand times - make order in which vars and array are written into files mandatory
// TODO: tailing spaces should be ignored
// TODO: probably also preceeding spaces should be ignored (in a line read from the files)
// TODO: we need a mechanism to give back the solution
// TODO: we can always think about a different way of writing stuff to the files
// TODO: the linking non-linking defines are not properly done - disabling linking constraints will fail
// TODO: we should free all blocks before doing the go operation - by that time the original callback stuff is no longer necessary and well save some ram
// TODO: check for memory leaks
int main(int argc, char ** argv)
{
   MPI_Init(&argc, &argv);

   MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
   MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

   const double t0 = MPI_Wtime();

   if( my_rank == 0 )
      logfile.open("pyomo_read_log.txt", std::ios_base::out);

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

   reader = new PyomoReader(n_scenarios);
   ProbData probData(n_scenarios);
   blocks.resize(n_scenarios + 1);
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

   MPI_Barrier(MPI_COMM_WORLD);
   if( my_rank == 0 )
      std::cout << "Using a total of " << mpi_size << " MPI processes." << std::endl;

   /* use BiCGStab for outer solve */
   gOuterSolve = 2;
   gInnerSCsolve = 0;

   if( stepDiffLp )
   {
      if( my_rank == 0 )
         std::cout << "Creating PIPSIpmInterface ..." << std::endl;
#if defined(WITH_MUMPS_LEAF)
      PIPSIpmInterface<sFactoryAugMumpsLeaf, GondzioStochLpSolver> pipsIpm(root, MPI_COMM_WORLD, scaler_type, presolve ? PRESOLVER_STOCH : PRESOLVER_NONE));
#elif defined(WITH_PARDISO) && !defined(PARDISO_BLOCKSC)
      PIPSIpmInterface<sFactoryAugSchurLeaf, GondzioStochLpSolver> pipsIpm(root, MPI_COMM_WORLD, scaler_type, presolve ? PRESOLVER_STOCH : PRESOLVER_NONE);
#else
      PIPSIpmInterface<sFactoryAug, GondzioStochLpSolver> pipsIpm(root, MPI_COMM_WORLD, scaler_type, presolve ? PRESOLVER_STOCH : PRESOLVER_NONE);
#endif

      if( my_rank == 0 )
         std::cout << "PIPSIpmInterface created" << std::endl;
      if( my_rank == 0 )
         logfile.close();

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

      if( printsol)
         writeSolutionXML(pipsIpm);
   }
   else
   {
#if defined(WITH_MUMPS_LEAF)
      PIPSIpmInterface<sFactoryAugMumpsLeaf, GondzioStochSolver> pipsIpm(root, MPI_COMM_WORLD, scaler_type, presolve ? PRESOLVER_STOCH : PRESOLVER_NONE));
#elif defined(WITH_PARDISO) && !defined(PARDISO_BLOCKSC)
      PIPSIpmInterface<sFactoryAugSchurLeaf, GondzioStochSolver> pipsIpm(root, MPI_COMM_WORLD, scaler_type, presolve ? PRESOLVER_STOCH : PRESOLVER_NONE);
#else
      PIPSIpmInterface<sFactoryAug, GondzioStochSolver> pipsIpm(root, MPI_COMM_WORLD, scaler_type, presolve ? PRESOLVER_STOCH : PRESOLVER_NONE);
#endif

      if( my_rank == 0 )
      {
         std::cout << "PIPSIpmInterface created" << std::endl;
         logfile.close();
      }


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

      if( printsol)
         writeSolutionXML(pipsIpm);
   }

   delete root;
   delete reader;
   // todo : free all blocks in the blocks vector
   MPI_Finalize();

   return 0;
}
