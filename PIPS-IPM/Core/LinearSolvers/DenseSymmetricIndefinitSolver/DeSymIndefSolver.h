/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP */

#ifndef DESYMINDEFSOLVER_H
#define DESYMINDEFSOLVER_H

#include "DoubleLinearSolver.h"
#include "SparseSymmetricMatrix.h"
#include "DenseSymmetricMatrix.h"
#include "DenseStorage.h"

#include <vector>
#include <memory>

/** A linear solver for dense, symmetric indefinite systems
 * @ingroup DenseLinearAlgebra
 * @ingroup LinearSolvers
 */
class DeSymIndefSolver : public DoubleLinearSolver {
public:
   explicit DeSymIndefSolver(const DenseSymmetricMatrix& storage);
   explicit DeSymIndefSolver(const SparseSymmetricMatrix& storage);

   STATUS diagonalChanged(int idiag, int extent) override;
   STATUS matrixChanged() override;

   using DoubleLinearSolver::solve;
   STATUS solve(Vector<double>& vec) override;
   STATUS solve(GeneralMatrix& vec) override;

   ~DeSymIndefSolver() override = default;

   [[nodiscard]] bool reports_inertia() const override { return true; };
   [[nodiscard]] std::tuple<unsigned int, unsigned int, unsigned int> get_inertia() const override;

protected:

   void calculate_inertia_from_factorization() const;

   /* In PIPS the dense symmetric Schur complement is upper triangular which make is lower triangular in Fortran memory layout. */
   const char fortranUplo = 'L';

   const SymmetricMatrix& matrix;
   bool is_mat_sparse{false};

   const int n;
   std::unique_ptr<DenseStorage> mStorage;
   std::vector<double> work;
   std::vector<int> ipiv;

   mutable int positive_eigenvalues{-1};
   mutable int negative_eigenvalues{-1};
   mutable int zero_eigenvalues{0};
};

#endif
