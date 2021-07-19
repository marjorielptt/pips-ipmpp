#include "PIPSIPMppInterface.hpp"
#include "DistributedInputTree.h"

#include "PIPSIPMppOptions.h"
#include "PreprocessType.h"
#include "InteriorPointMethodType.hpp"

#include "pipsdef.h"
#include "pyomopipsIO.h"

#include <cstdlib>
#include <cassert>
#include <cstring>

#include <iostream>
#include <algorithm>
#include <fstream>
#include <numeric>
#include <string>

static void setParams(ScalerType& scaler_type, bool& stepDiffLp, bool& presolve, bool& printsol, bool& hierarchical, const char* paramname) {
   if (strcmp(paramname, "scale") == 0 || strcmp(paramname, "scaleEqui") == 0)
      scaler_type = ScalerType::EQUILIBRIUM;
   else if (strcmp(paramname, "scaleGeo") == 0)
      scaler_type = ScalerType::GEOMETRIC_MEAN;
   else if (strcmp(paramname, "scaleGeoEqui") == 0)
      scaler_type = ScalerType::GEOMETRIC_MEAN_EQUILIBRIUM;
   else if (strcmp(paramname, "scaleCurtisReid") == 0)
      scaler_type = ScalerType::CURTIS_REID;
   else if (strcmp(paramname, "stepLp") == 0)
      stepDiffLp = true;
   else if (strcmp(paramname, "presolve") == 0)
      presolve = true;
   else if (strcmp(paramname, "printsol") == 0)
      printsol = true;
   else if (strcmp(paramname, "hierarchical") == 0)
      hierarchical = true;
}

static void writeSolutionXML(PIPSIPMppInterface& ipm_interface, size_t n_blocks)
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

   std::vector<unsigned int> col_block_lengths(n_blocks);
   std::vector<unsigned int> rowA_block_lengths(n_blocks + 1);
   std::vector<unsigned int> rowC_block_lengths(n_blocks + 1);
   ipm_interface.allgatherBlocksizes(col_block_lengths, rowA_block_lengths, rowC_block_lengths);

   /// write solution
   if(PIPS_MPIgetRank() == 0 )
   {
      assert( std::accumulate(col_block_lengths.begin(), col_block_lengths.end(), decltype(col_block_lengths)::value_type(0)) == x_vals.size() );
      assert( std::accumulate(rowA_block_lengths.begin(), rowA_block_lengths.end(), decltype(rowA_block_lengths)::value_type(0)) == eq_duals.size() );
      assert( std::accumulate(rowC_block_lengths.begin(), rowC_block_lengths.end(), decltype(rowC_block_lengths)::value_type(0)) == ineq_duals.size() );
      std::ofstream sol;
      sol.open("pips.sol");
      if( !sol.is_open() )
      {
         std::cout << "error when trying to create the sol-file pips.sol - cannot write solution\n";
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
         if(block != n_blocks)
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
         if(block != n_blocks)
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
}


/*
 * call like
 * mpirun -np 2 ~/git/PIPS_beamme/build/pipsipmPyomo 2 ~/git/PIPS_beamme/PIPS-IPM/Drivers/pyomoTest/test1/Block presolve scaleGeo
 *
 * mpirun -np [NumberMPIThreads] [relative or absolute path to executable] [Number of Blocks] [Relative or Absolute Path to the Problem Files] [presolve] [scaling] [stepLP] [hierarchical]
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
// TODO: tailing spaces should be ignored
// TODO: probably also preceeding spaces should be ignored (in a line read from the files)
// TODO: we need a mechanism to give back the solution
// TODO: we can always think about a different way of writing stuff to the files
// TODO: the linking non-linking defines are not properly done - disabling linking constraints will fail
// TODO: we should free all blocks before doing the go operation - by that time the original callback stuff is no longer necessary and well save some ram
// TODO: check for memory leaks
int main(int argc, char ** argv) {

   MPI_Init(&argc, &argv);
   const int my_rank = PIPS_MPIgetRank();

   MPI_Barrier(MPI_COMM_WORLD);
   const double t0 = MPI_Wtime();

   ScalerType scaler_type = ScalerType::NONE;
   bool primal_dual_step_length = false;
   bool presolve = false;
   bool printsol = false;
   bool hierarchical = false;

   if ((argc < 3) || (argc > 8))
   {
      std::cout << "Usage: " << argv[0] << " num_blocks file_name [scale] [stepLp] [presolve] [printsol] [hierarchical]\n";
      std::cout << "Expecting files to be of the form file_name_i, where i specifies a block from 0 to num_blocks!\n";
      exit(1);
   }

   size_t n_blocks = atoi(argv[1]) + 1;
   const std::string file_name{argv[2]};

   for(int i = 4; i <= argc; ++i) {
      setParams(scaler_type, primal_dual_step_length, presolve, printsol, hierarchical, argv[i - 1]);
   }

   if (my_rank == 0) {
      std::cout << "reading " << file_name << "\n";
   }

   PyomoReader reader(file_name, n_blocks);

   std::unique_ptr<DistributedInputTree> root{reader.read_problem()};

   MPI_Barrier(MPI_COMM_WORLD);
   if (my_rank == 0)
      std::cout << "Using a total of " << PIPS_MPIgetSize() << " MPI processes.\n";

   if (hierarchical) {
      if (my_rank == 0)
         std::cout << "Using Hierarchical approach\n";
      pipsipmpp_options::activate_hierarchial_approach();
   }

   pipsipmpp_options::set_int_parameter("OUTER_SOLVE", 2);
   if (my_rank == 0)
      std::cout << "Using outer BICGSTAB\n";

   if (my_rank == 0 && pipsipmpp_options::get_int_parameter("INNER_SC_SOLVE") == 2)
      std::cout << "Using inner BICGSTAB\n";

   pipsipmpp_options::set_bool_parameter("GONDZIO_ADAPTIVE_LINESEARCH", !primal_dual_step_length);
   if (primal_dual_step_length && my_rank == 0) {
      std::cout << "Different steplengths in primal and dual direction are used.\n";
   }

   if( my_rank == 0 )
      std::cout << "Creating PIPSIpmInterface ...\n";

   PIPSIPMppInterface pipsIpm(root.get(), primal_dual_step_length ? InteriorPointMethodType::PRIMAL_DUAL : InteriorPointMethodType::PRIMAL, MPI_COMM_WORLD, scaler_type,
      presolve ? PresolverType::PRESOLVE : PresolverType::NONE);

   if (my_rank == 0) {
      std::cout << "PIPSIpmInterface created\n";
      std::cout << "solving...\n";
   }

   const TerminationStatus status = pipsIpm.run();
   const double objective = pipsIpm.getObjective();

   const double t1 = MPI_Wtime();

   if (my_rank == 0){
      if (status != TerminationStatus::SUCCESSFUL_TERMINATION) {
         std::cout << "Failed to solve Instance successfully.\n";
      } else {
         std::cout << "Solving finished.\n";
      }

      std::cout << "---Objective value: " << objective << "\n";
      std::cout << "solving took " << t1 - t0 << " seconds\n";
   }

   if (printsol)
      writeSolutionXML(pipsIpm, n_blocks);

   MPI_Barrier(MPI_COMM_WORLD);
   const double tn = MPI_Wtime();

   if (my_rank == 0)
      std::cout << "---total time (in sec.): " << tn - t0 << "\n";

   MPI_Finalize();

   return 0;
}
