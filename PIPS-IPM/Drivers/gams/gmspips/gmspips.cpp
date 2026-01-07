#include "../../../Core/Interface/PIPSIPMppInterface.hpp"
#include "../../../Core/Options/PIPSIPMppOptions.h"
#include "DistributedInputTree.h"
#include "gmspips_reader.hpp"

#include "mpi.h"

#include <cstdlib>
#include <cstring>
#include <iostream>

static void setParams(bool& printsol, const char* paramname) {
   const char* eqpos;
   if (strcmp(paramname, "scale") == 0 || strcmp(paramname, "scaleEqui") == 0) {
      std::cout << "Commandline arguments 'scale' and 'scaleEqui' deprecated. Use 'SCALER equilibrium' in options file instead." << std::endl;
      pipsipmpp_options::set_string_parameter("SCALER", "equilibrium");
   }
   else if (strcmp(paramname, "scaleGeo") == 0) {
      std::cout << "Commandline argument 'scaleGeo' deprecated. Use 'SCALER geometricmean' in options file instead." << std::endl;
      pipsipmpp_options::set_string_parameter("SCALER", "geometricmean");
   }
   else if (strcmp(paramname, "scaleGeoEqui") == 0) {
      std::cout << "Commandline argument 'scaleGeoEqui' deprecated. Use 'SCALER geometricequ' in options file instead." << std::endl;
      pipsipmpp_options::set_string_parameter("SCALER", "geometricequ");
   }
   else if (strcmp(paramname, "scaleCurtisReid") == 0) {
      std::cout << "Commandline argument 'scaleCurtisReid' deprecated. Use 'SCALER curtisreid' in options file instead." << std::endl;
      pipsipmpp_options::set_string_parameter("SCALER", "curtisreid");
   }
   else if (strcmp(paramname, "stepLp") == 0) {
      std::cout << "Commandline argument 'stepLP' deprecated. Use 'IP_METHOD primal-dual' in options file instead." << std::endl;
      pipsipmpp_options::set_string_parameter("IP_METHOD", "primal-dual");
   }
   else if (strcmp(paramname, "presolve") == 0)
      std::cout << "Commandline argument 'presolve' ignored. Presolve enabled by default." << std::endl;
   else if (strcmp(paramname, "printsol") == 0)
      printsol = true;
   else if (strcmp(paramname, "hierarchical") == 0) {
      std::cout << "Commandline argument 'hierarchical' deprecated. Use 'HIERARCHICAL true' in options file instead." << std::endl;
      pipsipmpp_options::set_bool_parameter("HIERARCHICAL", true);
   }
   else if (strncmp(paramname, "--", 2) == 0 && (eqpos = strchr(paramname + 2, '=')) != NULL) { // try to parse anything --X=Y as option setting
      char* paramcopy = strdup(paramname + 2);
      paramcopy[eqpos - paramname - 2] = ' ';
      pipsipmpp_options::set_option(paramcopy);
      free(paramcopy);
   }
   else {
      std::cerr << "Error: Unknown commandline argument " << paramname << std::endl;
      MPI_Finalize();
      exit(1);
   }
}

int main(int argc, char** argv) {

   MPI_Init(&argc, &argv);
   const int my_rank = PIPS_MPIgetRank();

   MPI_Barrier(MPI_COMM_WORLD);
   const double t0 = MPI_Wtime();

   bool printsol = false;

   if ((argc >= 2) && strcmp(argv[1], "printopt") == 0) {
      if (my_rank == 0)
         pipsipmpp_options::print_options_docu(std::cout);

      MPI_Finalize();
      exit(0);
   }

   if ((argc < 2) || (argc > 8)) {
      std::cout << "Usage: " << argv[0] << " numBlocks file_name[.gdx] [printsol] { --PARAMNAME=PARAMVALUE }\n";
      std::cout << "Expecting files to be of the form \"file_nameXX\", where XX specifies a block from 0 to num_blocks!\n";
      std::cout << "\nPrint options docu: " << argv[0] << " printopt\n";

      MPI_Finalize();
      exit(1);
   }

   const size_t numBlocks = atoi(argv[1]);
   const std::string file_name{argv[2]};

   for (int i = 3; i < argc; ++i) {
      setParams(printsol, argv[i]);
   }

   if (my_rank == 0) {
      std::cout << "reading " << file_name << "\n";
   }

   gmspips_reader reader(file_name, numBlocks);

   std::unique_ptr<DistributedInputTree> root{reader.read_problem()};

   MPI_Barrier(MPI_COMM_WORLD);
   if (my_rank == 0)
      std::cout << "Using a total of " << PIPS_MPIgetSize() << " MPI processes.\n";

   if (my_rank == 0 && pipsipmpp_options::get_string_parameter("OUTER_SOLVE") == "bicgstab")
      std::cout << "Using outer BICGSTAB\n";

   if (my_rank == 0 && pipsipmpp_options::get_string_parameter("INNER_SC_SOLVE") == "bicgstab")
      std::cout << "Using inner BICGSTAB\n";

   PIPSIPMppInterface pipsIpm(root.get(), MPI_COMM_WORLD);

   const TerminationStatus status = pipsIpm.run();
   const double objective = pipsIpm.getObjective();

   const double t1 = MPI_Wtime();

   if (my_rank == 0){
      std::cout << "\n";
      std::cout << "PIPS-IPM++ completed\n";
      std::cout << "====================\n";
      std::cout << "Status: " << status << "\n";
      switch (status) {
      case TerminationStatus::SUCCESSFUL_TERMINATION:
         std::cout << "Instance solved to optimality successfully.\n";
         break;
      case TerminationStatus::INFEASIBLE:
         std::cout << "Instance found to be infeasible.\n";
         break;
      case TerminationStatus::UNBOUNDED:
         std::cout << "Instance found to be unbounded.\n";
         break;
      case TerminationStatus::MAX_ITS_EXCEEDED:
         std::cout << "Iteration limit was exceeded.\n";
         break;
      case TerminationStatus::TIMELIMIT:
         std::cout << "Time limit was exceeded.\n";
         break;
      case TerminationStatus::NOT_FINISHED:
         std::cout << "Solution algorithm was not finished successfully.\n";
         break;
      case TerminationStatus::DID_NOT_RUN:
         std::cout << "Solution algorithm was not run.\n";
         break;
      default:
         std::cout << "Termination status is unknown.\n";
      }
      std::cout << "\n";

      std::cout << "---Objective value: " << objective << "\n";
      std::cout << "solving took " << t1 - t0 << " seconds\n";
   }

   if (printsol) {
      reader.write_solution(pipsIpm, file_name);
   }

   MPI_Barrier(MPI_COMM_WORLD);
   const double tn = MPI_Wtime();

   if (my_rank == 0)
      std::cout << "---total time (in sec.): " << tn - t0 << "\n";

   MPI_Finalize();

   return 0;
}
