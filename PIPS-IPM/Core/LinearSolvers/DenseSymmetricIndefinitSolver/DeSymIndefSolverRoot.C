#include "DeSymIndefSolverRoot.h"
#include "DenseVector.hpp"

DeSymIndefSolverRoot::DeSymIndefSolverRoot(const DenseSymmetricMatrix& sgm, bool solve_in_parallel, MPI_Comm mpiComm)
    : DeSymIndefSolver(sgm), solve_in_parallel(solve_in_parallel), comm(mpiComm) {
   assert(mpiComm != MPI_COMM_NULL);
}

DeSymIndefSolverRoot::DeSymIndefSolverRoot(const SparseSymmetricMatrix& sgm, bool solve_in_parallel, MPI_Comm mpiComm)
    : DeSymIndefSolver(sgm), solve_in_parallel(solve_in_parallel), comm(mpiComm) {
   assert(mpiComm != MPI_COMM_NULL);
}

DoubleLinearSolver::STATUS DeSymIndefSolverRoot::matrixChanged() {
   if (solve_in_parallel || PIPS_MPIgetRank(comm) == 0)
      return DeSymIndefSolver::matrixChanged();

   return SUCCESS;
}

DoubleLinearSolver::STATUS DeSymIndefSolverRoot::solve(Vector<double>& rhs) {
   auto& sv = dynamic_cast<DenseVector<double>&>(rhs);
   DoubleLinearSolver::STATUS status = SUCCESS;

   assert(n == rhs.length());

   if (solve_in_parallel || PIPS_MPIgetRank(comm) == 0)
      status = DeSymIndefSolver::solve(sv);

   if (!solve_in_parallel && PIPS_MPIgetSize(comm) > 0)
      MPI_Bcast(sv.elements(), n, MPI_DOUBLE, 0, comm);

   return status;
}

bool DeSymIndefSolverRoot::reports_inertia() const {
   return solve_in_parallel || PIPS_MPIgetRank(comm) == 0;
}