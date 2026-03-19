#include "DeSymIndefSolver2Root.h"
#include "DenseVector.hpp"

DeSymIndefSolver2Root::DeSymIndefSolver2Root(const DenseSymmetricMatrix& sgm, int nx, bool solve_in_parallel, MPI_Comm mpiComm)
    : DeSymIndefSolver2(sgm, nx), solve_in_parallel(solve_in_parallel), comm(mpiComm) {
   assert(mpiComm != MPI_COMM_NULL);
}

DoubleLinearSolver::STATUS DeSymIndefSolver2Root::matrixChanged() {
   if (solve_in_parallel || PIPS_MPIgetRank(comm) == 0)
      return DeSymIndefSolver2::matrixChanged();
   return SUCCESS;
}

DoubleLinearSolver::STATUS DeSymIndefSolver2Root::solve(Vector<double>& rhs) {
   auto& sv = dynamic_cast<DenseVector<double>&>(rhs);
   DoubleLinearSolver::STATUS status = SUCCESS;

   assert(n == rhs.length());

   if (solve_in_parallel || PIPS_MPIgetRank(comm) == 0)
      status = DeSymIndefSolver2::solve(sv);

   if (!solve_in_parallel && PIPS_MPIgetSize(comm) > 0)
      MPI_Bcast(sv.elements(), n, MPI_DOUBLE, 0, comm);

   return status;
}

bool DeSymIndefSolver2Root::reports_inertia() const {
   return solve_in_parallel || PIPS_MPIgetRank(comm) == 0;
}