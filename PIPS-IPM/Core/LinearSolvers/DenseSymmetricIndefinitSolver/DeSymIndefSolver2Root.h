#pragma once

#include "DeSymIndefSolver2.h"

class DeSymIndefSolver2Root : public DeSymIndefSolver2 {

public:
   DeSymIndefSolver2Root(const DenseSymmetricMatrix& sgm, int nx, bool solve_in_parallel, MPI_Comm mpiComm = MPI_COMM_WORLD);

   ~DeSymIndefSolver2Root() override = default;

   STATUS matrixChanged() override;
   bool reports_inertia() const override;

   using DeSymIndefSolver2::solve;

   STATUS solve(Vector<double>& rhs) override;

private:
   const bool solve_in_parallel;
   const MPI_Comm comm;
};
