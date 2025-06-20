/* PIPS-IPM                                                             
 * Author: Murat Mut
 * (C) 2012 Argonne National Laboratory, see documentation for copyright
 */

#include <iostream>

using namespace std;

#include "Ma86Solver.h"
#include "SparseStorage.h"
#include "SparseSymmetricMatrix.h"
#include "DenseMatrix.h"
#include <cstdio>

#ifdef HAVE_GETRUSAGE
#include <sys/time.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#ifdef WITH_MA86
PIPS_DECL_MA86_DEFAULT_CONTROL(ma86_default_control_d);
PIPS_DECL_MA86_ANALYSE(ma86_analyse_d);
PIPS_DECL_MA86_FACTOR(ma86_factor_d);
PIPS_DECL_MA86_FACTOR_SOLVE(ma86_factor_solve_d);
PIPS_DECL_MA86_SOLVE(ma86_solve_d);
PIPS_DECL_MA86_FINALISE(ma86_finalise_d);

PIPS_DECL_MC68_DEFAULT_CONTROL(mc68_default_control);
PIPS_DECL_MC68_ORDER(mc68_order);
#endif

extern int print_level;

Ma86Solver::Ma86Solver(SparseSymMatrix* sgm, std::shared_ptr<LibraryLoader>& hslloader) {

   Msys = sgm;
   // Construct a copy matrix to work on.
   n = sgm->size();
   nnz = sgm->numberOfNonZeros();

   // give some arbitrary pivot ordering, it will be changed later with mc68_order

   order = new int[n];
   for (int i = 0; i < n; ++i) {
      order[i] = i;
   }


   krowM = new int[n + 1];
   jcolM = new int[nnz];
   M = new double[nnz];

   first = true;
   second = true;

#if WITH_MA86
   // use HSL functions that should be available in linked HSL library
   ma86_default_control_d = &::ma86_default_control_d;
   ma86_analyse_d = &::ma86_analyse_d;
   ma86_factor_d = &::ma86_factor_d;
   ma86_factor_solve_d = &::ma86_factor_solve_d;
   ma86_solve_d = &::ma86_solve_d;
   ma86_finalise_d = &::ma86_finalise_d;
   mc68_default_control_d = &::mc68_default_control_d;
   mc68_order_d = &::mc68_order_d;
#else
   // try to load HSL functions from a shared library at runtime
   assert(hslloader != NULL);

   ma86_default_control_d = (PIPS_DECL_MA86_DEFAULT_CONTROL(*))hslloader->loadSymbol("ma86_default_control_d");
   ma86_analyse_d = (PIPS_DECL_MA86_ANALYSE(*))hslloader->loadSymbol("ma86_analyse_d");
   ma86_factor_d = (PIPS_DECL_MA86_FACTOR(*))hslloader->loadSymbol("ma86_factor_d");
   ma86_factor_solve_d = (PIPS_DECL_MA86_FACTOR_SOLVE(*))hslloader->loadSymbol("ma86_factor_solve_d");
   ma86_solve_d = (PIPS_DECL_MA86_SOLVE(*))hslloader->loadSymbol("ma86_solve_d");
   ma86_finalise_d = (PIPS_DECL_MA86_FINALISE(*))hslloader->loadSymbol("ma86_finalise_d");

   mc68_default_control = (PIPS_DECL_MC68_DEFAULT_CONTROL(*))hslloader->loadSymbol("mc68_default_control");
   mc68_order = (PIPS_DECL_MC68_ORDER(*))hslloader->loadSymbol("mc68_order");
#endif

   assert(ma86_default_control_d != NULL);
   assert(ma86_analyse_d != NULL);
   assert(ma86_factor_d != NULL);
   assert(ma86_factor_solve_d != NULL);
   assert(ma86_solve_d != NULL);
   assert(ma86_finalise_d != NULL);

   assert(mc68_default_control != NULL);
   assert(mc68_order != NULL);

   ma86_default_control_d(&control);
   mc68_default_control(&control68);

   control.scaling = 1;

}

void Ma86Solver::firstCall() {

   Msys->getStorageRef().transpose(krowM, jcolM, M);
   // sparse matrix storage adjustment for PIPS

   ptr = krowM;
   row = jcolM;
   val = M;

   ////////////////////////////////////////////////////////////////
   mc68_order(3, n, ptr, row, order, &control68, &info68);

   // mc68_order(3,...) uses Metis with parameter 3
   ////////////////////////////////////////////////////////////////


   ma86_analyse_d(n, ptr, row, order, &keep, &control, &info);

   if (info.flag < 0) {
      printf("Failure during analyse with info .flag= %i\n", info.flag);
   }

}

void Ma86Solver::diagonalChanged(int /* idiag */, int /* extent */) {
   this->matrixChanged();
}

void Ma86Solver::matrixChanged() {
   if (first) {
      firstCall();
      first = false;
   }


   Msys->getStorageRef().transpose(krowM, jcolM, M);


   // Factorize

   //clock_t startTime = clock();
   // if we use clock(), the time is wrong when the   OMP_NUM_THREADS>=2; instead use omp_get_wtime() in the driver file

   ma86_factor_d(n, ptr, row, val, order, &keep, &control, &info, nullptr);
   if (info.flag < 0) {
      printf("Failure during factor with info. flag = %i\n", info.flag);
   }

//	clock_t endTime = clock();

//	clock_t clockTicksTaken = endTime - startTime;

//	double timeInSeconds = clockTicksTaken / (double) CLOCKS_PER_SEC;

//	cout<<"factorize time = " << timeInSeconds<< endl ;
}

// Solve
void Ma86Solver::solve(Vector<double>& rhs_in) {
   DenseVector<double>& rhs = dynamic_cast<DenseVector<double>&>(rhs_in);
   double* sol = rhs.elements();


   // Solve

   ma86_solve_d(0, 1, n, sol, order, &keep, &control, &info, nullptr);
   if (info.flag < 0) {
      printf("Failure during factor with info. flag = %i\n", info.flag);
   }

}


void Ma86Solver::solve(GenMatrix& rhs_in) {
   DenseGenMatrix& rhs = dynamic_cast<DenseGenMatrix&>(rhs_in);
   int nrows;
   int ncols;
   rhs.getSize(ncols, nrows);
   double* sol = new double[nrows * ncols];
   for (int i = 0; i < n; ++i) {
      sol[i] = rhs[i][0];
   }
   assert(nrows == n);

   // Solve
   ma86_solve_d(0, 1, n, sol, order, &keep, &control, &info, nullptr);
   if (info.flag < 0) {
      printf("Failure during factor with info. flag = %i\n", info.flag);
   }

   memcpy(&rhs[0][0], sol, nrows * ncols * sizeof(double));

   delete[] sol;

   //clock_t endTime = clock();
   //clock_t clockTicksTaken = endTime - startTime;

   //double timeInSeconds = clockTicksTaken / (double) CLOCKS_PER_SEC;

   //cout<<"SOLVE TIME FOR GenMatrix = " << timeInSeconds<< endl ;

}


void Ma86Solver::solve(DenseVector<double>& rhs_in) {

   x = rhs_in.elements();

   // Solve

   ma86_solve_d(0, 1, n, x, order, &keep, &control, &info, nullptr);
   if (info.flag < 0) {
      printf("Failure during factor with info. flag = %i\n", info.flag);
   }

   rhs_in.copyFromArray(x);
}


Ma86Solver::~Ma86Solver() {

   ma86_finalise_d(&keep, &control);
   delete[] order;
   delete[] jcolM;
   delete[] krowM;
   delete[] M;


}




