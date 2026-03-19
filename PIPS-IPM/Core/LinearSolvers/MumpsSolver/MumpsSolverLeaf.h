/*
 * MumpsSolverLeaf.h
 */

#ifndef PIPS_IPM_CORE_LINEARSOLVERS_MumpsSolverLeaf_MumpsSolverLeafLEAF_H_
#define PIPS_IPM_CORE_LINEARSOLVERS_MumpsSolverLeaf_MumpsSolverLeafLEAF_H_

#include "mpi.h"
#include "MumpsSolverBase.h"
#include "../../LinearAlgebra/Sparse/SparseSymmetricMatrix.h"


/** implements linear solver class for leaf nodes that uses the MUMPS solver
 */

class MumpsSolverLeaf : public MumpsSolverBase {

public:
   using DoubleLinearSolver::solve;
   MumpsSolverLeaf(const SparseSymmetricMatrix& sgm);

   ~MumpsSolverLeaf() = default;

   STATUS matrixChanged() override;

   // rhs need to be in CSC Fortran format
   STATUS solve(/* const */ GeneralMatrix& rhs_f, int startRow, int range, double* sol);
};


#endif /* PIPS_IPM_CORE_LINEARSOLVERS_MumpsSolverLeaf_MumpsSolverLeafLEAF_H_ */
