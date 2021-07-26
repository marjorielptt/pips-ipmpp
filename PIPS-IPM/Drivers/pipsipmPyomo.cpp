#include "PIPSIPMppInterface.hpp"
#include "DistributedInputTree.h"

#include "PIPSIPMppOptions.h"
#include "PreprocessType.h"
#include "InteriorPointMethodType.hpp"

#include "pipsdef.h"
#include "pyomopipsIO.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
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

   if (printsol) {
      reader.write_solution(pipsIpm, "pips.sol");
   }

   MPI_Barrier(MPI_COMM_WORLD);
   const double tn = MPI_Wtime();

   if (my_rank == 0)
      std::cout << "---total time (in sec.): " << tn - t0 << "\n";

   MPI_Finalize();
   return 0;
}
