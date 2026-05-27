/* PIPS-IPM                                                           *
 * Author:  Cosmin G. Petra                                           *
 * (C) 2012 Argonne National Laboratory. See Copyright Notification.  */

#ifndef PIPSIPMPPINTERFACE_H
#define PIPSIPMPPINTERFACE_H

#include <vector>
#include <string>
#include <memory>

#include "../InteriorPointMethod/TerminationStatus.hpp"
#include "../Utilities/pipsdef.h"

template<typename T>
class Vector;

class DistributedInputTree;
class DistributedFactory;
class Residuals;
class Variables;
class DistributedProblem;
class Problem;
class Presolver;
class Postsolver;
class Scaler;
class PIPSIPMppSolver;

/**
 * @class PIPSIPMppInterface
 * @brief The main interface class for PIPS-IPM++.
 *
 * This class provides a high-level interface for setting up and solving
 * block structured linear optimization problems using the PIPS-IPM++ solver.
 * It handles problem reading, presolving, solving, and postsolving.
 */
class PIPSIPMppInterface {
public:
   /**
    * @brief Constructor for PIPSIPMppInterface.
    * @param tree The distributed input tree defining the problem structure.
    * @param comm The MPI communicator.
    * @param settings The path to the settings file.
    */
   PIPSIPMppInterface(DistributedInputTree* tree, MPI_Comm comm = MPI_COMM_WORLD, const std::string& settings = "PIPSIPMpp.opt");

   /**
    * @brief Destructor.
    */
   ~PIPSIPMppInterface();

   /**
    * @brief Runs the complete solution process (presolve, solve, postsolve).
    * @return The termination status of the solver.
    */
   TerminationStatus run();
   /**
    * @brief Runs the presolve step.
    * @return The termination status of the presolve step.
    */
   TerminationStatus presolve();
   /**
    * @brief Gets the current termination status.
    * @return The termination status.
    */
   TerminationStatus termination_status() const;

   /**
    * @brief Resets the printing behavior of PIPS-IPM++.
    *
    * Many components (such as linear solvers, linear systems ...) track via static
    * variables that print exactly once during a run. In order to reset these,
    * call reset_print() between PIPS-IPM++ runs.
    */
   static void reset_print();

   /**
    * @brief Prints the PIPS-IPM++ version banner.
    * @param out The output stream to print to.
    */
   static void print_banner(std::ostream& out);

   /**
    * @brief Gets the objective value of the solved problem.
    * @return The objective value.
    */
   double getObjective();

   /**
    * @brief Gets the number of iterations performed by the solver.
    * @return The number of iterations, or -1 if the solver did not run.
    */
   [[nodiscard]] int n_iterations() const;

   /**
    * @brief Gets the first-stage objective value.
    * @return The first-stage objective value.
    */
   [[nodiscard]] double getFirstStageObjective() const;

   /**
    * @brief Gathers the primal solution from all processes.
    * @return A vector containing the primal solution.
    */
   std::vector<double> gatherPrimalSolution();

   /**
    * @brief Gathers the dual solution for equality constraints from all processes.
    * @return A vector containing the dual solution for equality constraints.
    */
   std::vector<double> gatherDualSolutionEq();

   /**
    * @brief Gathers the dual solution for inequality constraints from all processes.
    * @return A vector containing the dual solution for inequality constraints.
    */
   std::vector<double> gatherDualSolutionIneq();

   /**
    * @brief Gathers the dual solution for upper bounds on inequality constraints from all processes.
    * @return A vector containing the duals.
    */
   std::vector<double> gatherDualSolutionIneqUpp();

   /**
    * @brief Gathers the dual solution for lower bounds on inequality constraints from all processes.
    * @return A vector containing the duals.
    */
   std::vector<double> gatherDualSolutionIneqLow();

   /**
    * @brief Gathers the dual solution for variable bounds from all processes.
    * @return A vector containing the duals.
    */
   std::vector<double> gatherDualSolutionVarBounds();

   /**
    * @brief Gathers the dual solution for upper bounds on variables from all processes.
    * @return A vector containing the duals.
    */
   std::vector<double> gatherDualSolutionVarBoundsUpp();

   /**
    * @brief Gathers the dual solution for lower bounds on variables from all processes.
    * @return A vector containing the duals.
    */
   std::vector<double> gatherDualSolutionVarBoundsLow();

   /**
    * @brief Gathers the slack variables for upper bounds on inequality constraints from all processes.
    * @return A vector containing the slack variables.
    */
   std::vector<double> gatherSlacksInequalityUp();

   /**
    * @brief Gathers the slack variables for lower bounds on inequality constraints from all processes.
    * @return A vector containing the slack variables.
    */
   std::vector<double> gatherSlacksInequalityLow();

   /**
    * @brief Gathers the slack variables for upper bounds on variables from all processes.
    * @return A vector containing the slack variables.
    */
   std::vector<double> gatherSlacksVarsUp();

   /**
    * @brief Gathers the slack variables for lower bounds on variables from all processes.
    * @return A vector containing the slack variables.
    */
   std::vector<double> gatherSlacksVarsLow();

   /**
    * @brief Gathers the primal residuals for equality constraints from all processes.
    * @return A vector containing the residuals.
    */
   std::vector<double> gatherPrimalResidsEQ();

   /**
    * @brief Gathers the primal residuals for upper bounds on inequality constraints from all processes.
    * @return A vector containing the residuals.
    */
   std::vector<double> gatherPrimalResidsIneqUp();

   /**
    * @brief Gathers the primal residuals for lower bounds on inequality constraints from all processes.
    * @return A vector containing the residuals.
    */
   std::vector<double> gatherPrimalResidsIneqLow();

   /**
    * @brief Gathers the dual residuals (gradient of the Lagrangian) from all processes.
    * @return A vector containing the dual residuals.
    */
   std::vector<double> gatherDualResids();

   /**
    * @brief Gets the block 0 (the root) primal column solution from the current process.
    * @return A vector containing the local part of the first-stage solution.
    */
   [[nodiscard]] std::vector<double> getRootPrimalColSolution() const;

   /**
    * @brief Gets the primal column solution for the given block from the current process.
    * @param block The block index.
    * @return A vector containing the local part of the block solution.
    */
   [[nodiscard]] std::vector<double> getBlockPrimalColSolution(int block) const;

   /**
    * @brief Gathers the sizes of all blocks from all processes.
    * @param[out] block_lengths_col Vector to store column block lengths.
    * @param[out] block_lengths_A Vector to store equality constraint block lengths.
    * @param[out] block_lengths_C Vector to store inequality constraint block lengths.
    */
   void allgatherBlocksizes(std::vector<unsigned int>& block_lengths_col,
      std::vector<unsigned int>& block_lengths_A, std::vector<unsigned int>& block_lengths_C) const;

   /**
    * @brief Postsolves the computed solution to obtain the solution to the original problem.
    */
   void postsolveComputedSolution();

   /**
    * @brief Gathers the values of the equality constraints Ax-b from all processes.
    * @return A vector containing the constraint values.
    */
   std::vector<double> gatherEqualityConsValues();

   /**
    * @brief Gathers the values of the inequality constraints Cx-d from all processes.
    * @return A vector containing the constraint values.
    */
   std::vector<double> gatherInequalityConsValues();

   /**
    * @brief Gets the unscaled and unpermuted variables.
    */
   void getVarsUnscaledUnperm();

   /**
    * @brief Gets the unscaled and unpermuted residuals.
    */
   void getResidsUnscaledUnperm();
   //more get methods to follow here

private:
   /**
    * @brief Prints the complementarity residuals.
    * @param vars The variables for which to print the residuals.
    * @param dnorm The norm of the problem data.
    */
   static void printComplementarityResiduals(const Variables& vars, double dnorm);

   /**
    * @brief Helper function to gather data from a member of the Variables class.
    * @param member_to_gather A pointer to the member variable in the Variables class.
    * @return A vector containing the gathered data.
    */
   std::vector<double> gatherFromSolution(std::unique_ptr<Vector<double>> Variables::* member_to_gather);
   /**
    * @brief Helper function to gather data from a member of the Residuals class.
    * @param member_to_gather A pointer to the member variable in the Residuals class.
    * @return A vector containing the gathered data.
    */
   std::vector<double> gatherFromResiduals(std::unique_ptr<Vector<double>> Residuals::* member_to_gather);

protected:
   std::unique_ptr<DistributedFactory> factory; //!< Factory for creating problem-related objects.

   std::unique_ptr<Problem> presolved_problem; //!< The problem after presolving (possibly the same as original).
   std::unique_ptr<Problem> dataUnpermNotHier; //!< Data after presolve but before permutation, scaling, and hierarchical data structure creation.
   std::unique_ptr<Problem> original_problem; //!< The original problem data.
   std::unique_ptr<Variables> variables; //!< Variables of the (presolved) problem.
   std::unique_ptr<Variables> unscaleUnpermNotHierVars; //!< Unscaled and unpermuted variables.
   std::unique_ptr<Variables> postsolved_variables; //!< Variables of the original problem after postsolving.

   std::unique_ptr<Residuals> residuals; //!< Residuals of the (presolved) problem.
   std::unique_ptr<Residuals> unscaleUnpermNotHierResids; //!< Unscaled and unpermuted residuals.
   std::unique_ptr<Residuals> postsolvedResids; //!< Residuals after postsolving.

   std::unique_ptr<Presolver> presolver; //!< The presolver instance.
   std::unique_ptr<Postsolver> postsolver; //!< The postsolver instance.
   std::unique_ptr<Scaler> scaler; //!< The scaler instance.
   std::unique_ptr<PIPSIPMppSolver> solver; //!< The main solver instance.

   MPI_Comm comm = MPI_COMM_NULL; //!< The MPI communicator.

   const int my_rank = -1; //!< The rank of the current MPI process.
   TerminationStatus result{TerminationStatus::DID_NOT_RUN}; //!< The result status of the solution process.
   bool ran_solver = false; //!< Flag indicating whether the solver has been run.
};

#endif // PIPSIPMPPINTERFACE_H
