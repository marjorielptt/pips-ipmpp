/*
 * MumpsSolverRoot.C
 *
 *  Created on: 25.06.2019
 *      Author: bzfrehfe
 */

// #define PIPS_DEBUG
#include "../../Utilities/pips_debug_message.h"

#include "MumpsSolverRoot.h"
#include <stdlib.h>

#include "../../LinearAlgebra/Dense/DenseVector.hpp"

MumpsSolverRoot::MumpsSolverRoot(MPI_Comm mpiComm, const SparseSymmetricMatrix& sgm, bool solve_in_parallel) : MumpsSolverBase(mpiComm, mpiComm, sgm),
      solve_in_parallel(solve_in_parallel) {
   if (solve_in_parallel) {
      assert(false && "TODO : MUMPS NOT AVAILABLE FOR HIERARCHICAL APPROACH !! ");
      MPI_Abort(MPI_COMM_WORLD, -1);
   }

   assert(rankMumps == rankPips);
}

MumpsSolverRoot::MumpsSolverRoot(const SparseSymmetricMatrix& sgm, bool solve_in_parallel) : MumpsSolverBase(sgm), solve_in_parallel(solve_in_parallel) {
}

DoubleLinearSolver::STATUS MumpsSolverRoot::matrixRebuild(const AbstractMatrix& matrixNew) {
   if (mpiCommMumps == MPI_COMM_NULL)
      return SUCCESS;

   if (n == 0)
      return SUCCESS;

   Msys = &dynamic_cast<const SparseSymmetricMatrix&>(matrixNew);
   assert(n == Msys->size());

   delete[] tripletIrn;
   delete[] tripletJcn;
   delete[] tripletA;
   tripletIrn = nullptr;
   tripletJcn = nullptr;
   tripletA = nullptr;

   if (Msys->getStorage().fortranIndexed()) {
      Msys->getSparseTriplet_fortran2fortran(tripletIrn, tripletJcn, tripletA);
   } else {
      Msys->getSparseTriplet_c2fortran(tripletIrn, tripletJcn, tripletA);
   }

   return this->factorize();
}

DoubleLinearSolver::STATUS MumpsSolverRoot::matrixChanged() {
   PIPSdebugMessage("matrix changed \n");

   if (mpiCommMumps == MPI_COMM_NULL)
      return SUCCESS;

   if (n == 0)
      return SUCCESS;

   assert(Msys);

#ifdef TIME_Triplet_c2fortran
   const double t1 = MPI_Wtime();
#endif

   delete[] tripletIrn;
   delete[] tripletJcn;
   delete[] tripletA;
   tripletIrn = nullptr;
   tripletJcn = nullptr;
   tripletA = nullptr;

   Msys->getSparseTriplet_c2fortran(tripletIrn, tripletJcn, tripletA);

#ifdef TIME_Triplet_c2fortran
   const double t2 = MPI_Wtime();
   std::cout << "Triplet_c2fortran time=" << t2 - t1 << std::endl;
#endif

   return this->factorize();
}

DoubleLinearSolver::STATUS MumpsSolverRoot::factorize() {
   if (n == 0)
      return SUCCESS;
   mumps->n = n;
   mumps->nnz = Msys->numberOfNonZeros();
   mumps->irn = tripletIrn;
   mumps->jcn = tripletJcn;
   mumps->a = tripletA;

   // todo test whether 7 or 5 is better
   // symmetric permutation for factorization, 5: METIS, 7: automatic choice; meaningless if mumps->ICNTL(28) == 2
   mumps->ICNTL(7) = 5;

   mumps->ICNTL(28) = 0; // choice of analysis, 0: automatic, 1: sequential, 2: parallel

   mumps->ICNTL(29) = 0; // parallel ordering, 0: automatic, 1: PT-SCOTCH, 2: ParMetis

   // relative threshold for numerical pivoting; 0.01 is default for sym. indef., larger values increase accuracy
   //  mumps->ICNTL(1) = 0.01;

   // relative threshold for static pivoting; -1.0: not used (default), 0.0: use with automatic choice of threshold
   //  mumps->ICNTL(4) = -1.0;


   // analysis phase
   mumps->job = 1;

   double starttime = MPI_Wtime();

   // do analysis
   dmumps_c(mumps);

   if (processMumpsResultAnalysis(starttime) == FAILURE)
      return FAILURE;

   // factorization phase
   mumps->job = 2;

   starttime = MPI_Wtime();

   // do factorization
   dmumps_c(mumps);

   return processMumpsResultFactor(starttime);
}

DoubleLinearSolver::STATUS MumpsSolverRoot::solve(Vector<double>& rhs) {
   PIPSdebugMessage("MUMPS solver: solve (single rhs) \n");

   if (n == 0)
      return SUCCESS;

   DenseVector<double>& sv = dynamic_cast<DenseVector<double>&>(rhs);

   STATUS status = SUCCESS;
   if (mpiCommMumps != MPI_COMM_NULL) {
      assert(n == rhs.length());
      int sizeMPI;
      MPI_Comm_size(mpiCommPips, &sizeMPI);

      mumps->nrhs = 1;
      mumps->lrhs = n;

      mumps->ICNTL(20) = 0; // right-hand side is in dense format
      // todo try sparse also for single rhs?
      status = MumpsSolverBase::solve(sv.elements());

      if (sizeMPI > 0)
         MPI_Bcast(sv.elements(), n, MPI_DOUBLE, 0, mpiCommPips);
   }

   return status;
}
