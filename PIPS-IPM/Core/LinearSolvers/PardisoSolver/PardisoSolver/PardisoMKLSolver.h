/*
 * PardisoMKLSolver.h
 *
 *  Created on: 10.12.2020
 *      Author: bzfkempk
 */

#ifndef PARDISO_MKL_LINSYS_H
#define PARDISO_MKL_LINSYS_H

#include "PardisoSolver.h"

class PardisoMKLSolver : public PardisoSolver {

public:
   void firstCall() override;

   explicit PardisoMKLSolver(const SparseSymmetricMatrix& sgm);
   explicit PardisoMKLSolver(const DenseSymmetricMatrix& m);
   ~PardisoMKLSolver() override;

protected:
   void setIparm(int* iparm) const override;

   void
   pardisoCall(void* pt, const int* maxfct, const int* mnum, const int* mtype, const int* phase, int* n, double* M, int* krowM, int* jcolM, int* perm,
         int* nrhs, int* iparm, const int* msglev, double* rhs, double* sol, int* error) override;
};

#endif /* PARDISO_MKL_LINSYS_H */
