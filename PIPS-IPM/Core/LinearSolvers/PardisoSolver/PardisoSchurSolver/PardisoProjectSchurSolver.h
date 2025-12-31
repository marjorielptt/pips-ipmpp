/*
 * PardisoProjectSchurSolver.h
 *
 *  Created on: 10.12.2020
 *      Author: bzfkempk
 */

#ifndef PARDISO_PROJECT_SCHUR_LINSYS_H
#define PARDISO_PROJECT_SCHUR_LINSYS_H

#include "PardisoSchurSolver.h"

class PardisoProjectSchurSolver : public PardisoSchurSolver {
public:

   /** Reset printing behavior. */
   static void reset_print() {
      printed_pardiso_project_schur = false;
      PardisoSchurSolver::reset_print();
   };

   explicit PardisoProjectSchurSolver(const SparseSymmetricMatrix& sgm);
   ~PardisoProjectSchurSolver() override;

   void solve(Vector<double>& rhs_in) override;

   using DoubleLinearSolver::solve;

protected:
   void computeSC(int nSCO, const SparseMatrix& R, const SparseMatrix& A, const SparseMatrix& C, const SparseMatrix& F, const SparseMatrix& G,
         int*& rowptrSC, int*& colidxSC, double*& eltsSC) override;
   void initPardiso() override;
   void setIparm(int* iparm) const override;

   double dparm[64]{};

   int solver{0};
   int num_threads{1};

private:
   /** Whether additional output should be displayed; returns true on the first call and after each invocation of reset_print(). */
   static bool should_print();
   /** Static member tracking for should_print's behavior. */
   static inline bool printed_pardiso_project_schur = false;
};

#endif /* PARDISO_PROJECT_SCHUR_LINSYS_H */
