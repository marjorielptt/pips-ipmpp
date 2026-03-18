/*
 * PardisoMKLSchurSolver.h
 *
 *  Created on: 10.12.2020
 *      Author: Nils-Christian Kempke
 */

#ifndef PARDISO_MKL_SCHUR_LINSYS_H
#define PARDISO_MKL_SCHUR_LINSYS_H

#include "PardisoSchurSolver.h"

class PardisoMKLSchurSolver : public PardisoSchurSolver {
public:

   /** Reset printing behavior. */
   static void reset_print() {
      printed_mkl_schur = false;
      PardisoSchurSolver::reset_print();
   }

   explicit PardisoMKLSchurSolver(const SparseSymmetricMatrix& sgm);
   ~PardisoMKLSchurSolver() override;

   void solve(Vector<double>& rhs) override;

   using DoubleLinearSolver::solve;

protected:

   void computeSC(int nSCO, const SparseMatrix& R, const SparseMatrix& A, const SparseMatrix& C, const SparseMatrix& F, const SparseMatrix& G,
         int*& rowptrSC, int*& colidxSC, double*& eltsSC) override;

   void setIparm(int* iparm) const override;

   void initPardiso() override;

private:
   /** Whether additional output should be displayed; returns true on the first call and after each invocation of reset_print(). */
   static bool should_print();
   /** Static member tracking for should_print's behavior. */
   static inline bool printed_mkl_schur = false;
};

#endif /* PARDISO_MKL_SCHUR_LINSYS_H */
