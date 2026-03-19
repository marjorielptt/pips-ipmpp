/*
 * PardisoPanuaSolver.h
 *
 *  Created on: 10.12.2020
 *      Author: bzfkempk
 */

#ifndef PARDISO_PANUA_SOLVER_H
#define PARDISO_PANUA_SOLVER_H

#include "PardisoSolver.h"

class PardisoPanuaSolver : public PardisoSolver {
public:
   void firstCall() override;

   PardisoPanuaSolver(const SparseSymmetricMatrix& sgm);
   PardisoPanuaSolver(const DenseSymmetricMatrix& m);
   ~PardisoPanuaSolver() override;

protected:
   void setIparm(int* iparm) const override;

   void
   pardisoCall(void* pt, const int* maxfct, const int* mnum, const int* mtype, const int* phase, int* n, double* M, int* krowM, int* jcolM, int* perm,
         int* nrhs, int* iparm, const int* msglev, double* rhs, double* sol, int* error) override;


private:
   double dparm[64];

   int solver;
   int num_threads;

};

#endif /* PARDISO_PANUA_SOLVER_H */
