/*
 * PardisoPanuaSchurSolver.h
 *
 *  Created on: 10.12.2020
 *      Author: bzfkempk
 */

#ifndef PARDISO_PANUA_SCHUR_SOLVER_H
#define PARDISO_PANUA_SCHUR_SOLVER_H

#include "PardisoSchurSolver.h"

class PardisoPanuaSchurSolver : public PardisoSchurSolver {
public:

   /** Reset printing behavior. */
   static void reset_print() {
      printed_pardiso_project_schur = false;
      PardisoSchurSolver::reset_print();
   };

   explicit PardisoPanuaSchurSolver(const SparseSymmetricMatrix& sgm);
   ~PardisoPanuaSchurSolver() override;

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

#endif /* PARDISO_PANUA_SCHUR_SOLVER_H */
