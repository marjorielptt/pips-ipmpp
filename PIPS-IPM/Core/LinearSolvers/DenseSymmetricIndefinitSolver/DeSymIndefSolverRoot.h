#pragma once

#include "DeSymIndefSolver.h"

class DeSymIndefSolverRoot : public DeSymIndefSolver {

public:
   DeSymIndefSolverRoot(const DenseSymmetricMatrix& sgm, bool solve_in_parallel, MPI_Comm mpiComm = MPI_COMM_WORLD);
   DeSymIndefSolverRoot(const SparseSymmetricMatrix& sgm, bool solve_in_parallel, MPI_Comm mpiComm = MPI_COMM_WORLD);

   ~DeSymIndefSolverRoot() override = default;

   void matrixChanged() override;
   bool reports_inertia() const override;

   using DeSymIndefSolver::solve;

   void solve(Vector<double>& rhs) override;

private:
   const bool solve_in_parallel;
   const MPI_Comm comm;
};
