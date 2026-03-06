/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP
 * Modified by Cosmin Petra to perform solves with the factors.
 */

#include "Ma57Solver.h"
#include "../../Options/PIPSIPMppOptions.h"

#include <limits>

#ifndef FNAME
#define FNAME(f) f ## _
#endif

#ifdef WITH_MA57

// MA57 functions from HSL library (symbols resolved at linktime)
extern "C"
{
   PIPS_DECL_MA57AD(FNAME(ma57ad));
   PIPS_DECL_MA57BD(FNAME(ma57bd));
   PIPS_DECL_MA57CD(FNAME(ma57cd));
   PIPS_DECL_MA57DD(FNAME(ma57dd));
   PIPS_DECL_MA57ED(FNAME(ma57ed));
   PIPS_DECL_MA57ID(FNAME(ma57id));
}
#endif

/** Method to calculate new length for a memory increase based on a recommendation and limits in integer type.
 *
 * Checks whether recommended can be represented by T.
 * If so, sets len to min of recommendation and min.
 * If not, sets len to maximal value available for T, if this is larger than current value for len.
 * If not, issues an MPI_Abort().
 */
template <typename T>
inline void compute_mem_increase(T& len, ///< current length on input, new length on output
      double recommended,                ///< recommended size
      const char* context                ///< context from where this function is called - used for abort message
) {
   if (recommended >= std::numeric_limits<T>::max()) {
      // increase len to the maximum possible, if that is still an increase
      if (len < std::numeric_limits<T>::max()) {
         len = std::numeric_limits<T>::max();
      }
      else {
         std::cerr << "Cannot allocate more than " << std::numeric_limits<T>::max() * sizeof(T) << " bytes for " << context
                   << " due to limitation on integer type" << std::endl;
         MPI_Abort(MPI_COMM_WORLD, -1); // TODO exit gracefully
      }
   }
   else {
      len = (T)recommended;
   }
}

Ma57Solver::Ma57Solver(const SparseSymmetricMatrix& sgm, std::shared_ptr<LibraryLoader> hslloader_, std::string name_)
 : mat_storage{&sgm.getStorage()},
   n{mat_storage->n},
   nnz{mat_storage->numberOfNonZeros()}, lkeep{7 * n + nnz + 2 * std::max(n, nnz) + 42},
   n_threads{PIPSgetnOMPthreads()}, name(std::move(name_)), hslloader(hslloader_) {
   assert(n_threads >= 1);
   x.resize(n * n_threads);
   resid.resize(n * n_threads);
   if (n_threads > 1) {
      info.resize(40 * n_threads);
      rinfo.resize(20 * n_threads);
   }

   init();
}

void Ma57Solver::init() {
   assert(mat_storage->n == mat_storage->m);
   assert(n >= 0);

   assert(name == "leaf" || name == "root" || name == "sLinsysRootAug");
   if (name == "leaf")
      msglev = pipsipmpp_options::get_int_parameter("LINEARSOLVER_LEAF_VERBOSE");
   else
      msglev = pipsipmpp_options::get_int_parameter("LINEARSOLVER_ROOT_VERBOSE");

#ifdef WITH_MA57
      // use HSL functions that should be available in linked HSL library
    ma57ad = &::FNAME(ma57ad);
    ma57bd = &::FNAME(ma57bd);
    ma57cd = &::FNAME(ma57cd);
    ma57dd = &::FNAME(ma57dd);
    ma57ed = &::FNAME(ma57ed);
    ma57id = &::FNAME(ma57id);
#else
    // try to load HSL functions from a shared library at runtime
    assert(hslloader != NULL);
    ma57ad = (PIPS_DECL_MA57AD(*))hslloader->loadSymbol("ma57ad");
    ma57bd = (PIPS_DECL_MA57BD(*))hslloader->loadSymbol("ma57bd");
    ma57cd = (PIPS_DECL_MA57CD(*))hslloader->loadSymbol("ma57cd");
    ma57dd = (PIPS_DECL_MA57DD(*))hslloader->loadSymbol("ma57dd");
    ma57ed = (PIPS_DECL_MA57ED(*))hslloader->loadSymbol("ma57ed");
    ma57id = (PIPS_DECL_MA57ID(*))hslloader->loadSymbol("ma57id");
#endif

   assert(ma57ad != NULL);
   assert(ma57bd != NULL);
   assert(ma57cd != NULL);
   assert(ma57dd != NULL);
   assert(ma57ed != NULL);
   assert(ma57id != NULL);

   ma57id(cntl.data(), icntl.data());

   if (msglev <= 2)
      icntl[4] = 0;          // 0 -> no messages
   else
      icntl[4] = msglev - 1; // 1 -> errors
                             // 2 -> + warnings (default)
                             // 3 -> + terse monitoring
                             // 4 -> + everything

   icntl[5] = 4;  // 0 -> AMD ordering using MC47 (no dense rows)
                  // 1 -> use pivot order in KEEP
                  // 2 -> AMD using MC47
                  // 3 -> min degree MA27
                  // 4 -> METIS ordering
                  // 5 -> auto choice (default)
   icntl[8] = n_iterative_refinement;
   icntl[14] = 1; // 1 -> scale using symmetrized MC64 version (default)
                  // _ -> no scaling
   icntl[15] = 1; // 0 -> nothing (default)
                  // 1 -> remove small entries cntl[1] and place corresponding pivots at the end of factorization. Use for highly rank deficient matrices ..

   /* in the solve stage each solver will need its own copy of icntl to switch between solve and iterative refinement */
   icntl.resize(n_threads * icntl.size());
   for (int i = 1; i < n_threads; ++i)
      std::copy(icntl.begin(), icntl.begin() + 20, icntl.begin() + 20 * i);

   // only use if icntl[6] == 1 (default)
   setThresholdPivoting(default_pivoting);
   // setSmallPivot(default_pivtol);
   //   cntl[2] convergence for Ma57DD iterative refinement (norm improvement by factor..) default 0.5
   //   cntl[3] Ma57BD (reuse of old factorization)
   //   cntl[4] static pivoting
}

void Ma57Solver::firstCall() {
   if (n == 0)
      return;

   irowM.resize(nnz);
   jcolM.resize(nnz);
   getIndices(irowM, jcolM);

   if (keep.size() < static_cast<size_t>(lkeep))
      keep.resize(lkeep);

   iworkn.resize(std::max(5 * n, n_threads * n * 4));

   ma57ad(&n, &nnz, irowM.data(), jcolM.data(), &lkeep, keep.data(), iworkn.data(), icntl.data(), info.data(),
      rinfo.data());
   assert(info[0] >= 0);

   lfact = 0;
   compute_mem_increase(lfact, rpessimism * (double)info[8], "lfact in firstCall()");
   fact.resize(lfact);

   lifact = 0;
   compute_mem_increase(lifact, ipessimism * (double)info[9], "lifact in firstCall()");
   ifact.resize(lifact);

   dworkn.resize(n_threads * n * 4);
}

void Ma57Solver::diagonalChanged(int /* idiag */, int /* extent */) {
   matrixChanged();
}

void Ma57Solver::matrixChanged() {
   if (n == 0)
      return;

   if (keep.empty())
      firstCall();

   bool errors{false};
   int tries = 0;

   do {
      ma57bd(&n, &nnz, mat_storage->M, fact.data(), &lfact, ifact.data(), &lifact, &lkeep, keep.data(),
         iworkn.data(), icntl.data(),
         cntl.data(), info.data(), rinfo.data());
      errors = checkErrorsAndReact();
      ++tries;
   } while (errors && tries < max_tries);

   if (errors) {
      assert(tries == max_tries);
      std::cerr << "ERROR MA57: " << name << ":could not get factorization of matrix after max " << max_tries
                << " tries\n";
      MPI_Abort(MPI_COMM_WORLD, -1);
   }
   freshFactor = true;
}

void Ma57Solver::solve(Vector<double>& rhs_in) {
   if (n == 0)
      return;

   const int my_id = omp_get_thread_num();
   assert(my_id < n_threads);

   assert(dworkn.size() >= static_cast<unsigned int>((my_id + 1) * n * 4 ));
   assert(iworkn.size() >= static_cast<unsigned int>((my_id + 1) * n ));
   assert(icntl.size() >= static_cast<unsigned int>((my_id + 1) * 20 ));
   assert(info.size() >= static_cast<unsigned int>((my_id + 1) * 40 ));
   assert(rinfo.size() >= static_cast<unsigned int>((my_id + 1) * 20 ));
   assert(x.size() >= static_cast<unsigned int>((my_id + 1) * n ));
   assert(resid.size() >= static_cast<unsigned int>((my_id + 1) * n ));
   assert(irowM.size() >= static_cast<size_t>(nnz));
   assert(jcolM.size() >= static_cast<size_t>(nnz));
   assert(fact.size() >= static_cast<size_t>(lfact));
   assert(ifact.size() >= static_cast<size_t>(lifact));

   double* dworkn_loc = dworkn.data() + my_id * n * 4;
   int* iworkn_loc = iworkn.data() + my_id * n;
   int* icntl_loc = icntl.data() + my_id * 20;
   int* info_loc = info.data() + my_id * 40;
   double* rinfo_loc = rinfo.data() + my_id * 20;

   DenseVector<double> x_loc(x.data() + my_id * n, n, true);
   DenseVector<double> resid_loc(resid.data() + my_id * n, n, true);

   auto& rhs = dynamic_cast<DenseVector<double>&>(rhs_in);

   /* job = 0 -> solve + calculate residual + no iterative refinement */
   int job = 0;
   icntl_loc[8] = 1; // No iterative refinement

   const double rhsnorm = rhs.inf_norm();

   bool done = false;

   while (!done) {
      ma57dd(&job, &n, &nnz, mat_storage->M, irowM.data(), jcolM.data(), fact.data(), &lfact, ifact.data(),
         &lifact, rhs.elements(),
         x_loc.elements(), resid_loc.elements(), dworkn_loc, iworkn_loc, icntl_loc, cntl.data(), info_loc, rinfo_loc);

      done = !checkErrorsAndReact();

      const double resid_norm = resid_loc.inf_norm();
      // TODO: when performing iterative refinement MA57 does not compute the final residuals so these computations should be off
      if (resid_norm < precision * (1 + rhsnorm) || resid_norm < precision)
         done = true;
      else {
         if (job == 0) {
            /* switch to iterative refinement */
            job = 2; // set to iterative refinement
            icntl_loc[8] = 10; // do at most 10 iterative refinement steps

            freshFactor = false;
            done = false;

         } else if (job == 2) {
            if (thresholdPivoting() < threshold_pivoting_max) {
               // refactorize with a higher Threshold Pivoting parameter
               setThresholdPivoting(std::min(thresholdPivoting() * threshold_pivoting_factor, threshold_pivoting_max));

               if (msglev >= 2) {
                  std::cout << "WARNING MA57 " << name << ": Setting ThresholdPivoting parameter to "
                            << thresholdPivoting()
                     << " for future factorizations\n";
               }
            } else {
               assert(thresholdPivoting() == threshold_pivoting_max);
               if (msglev >= 2) {
                  std::cout << "WARNING MA57 " << name
                     << ": Unprecise solution but ThresholdPivoting is already at its max\n";
               }
               done = true;
            }
         }
      }
   }

   rhs.copyFrom(x_loc);
}

void Ma57Solver::solve(int solveType, Vector<double>& rhs_in) {
   if (solveType < 1 || solveType > 4)
      assert("Unknown JOB assigned for use in MA57CD!" && 0);
   else if (solveType == 1) {
      solve(rhs_in);
   } else {
      // not thread safe
      int job = solveType;
      int one_rhs = 1;

      auto& rhs = dynamic_cast<DenseVector<double>&>(rhs_in);

      double* drhs = rhs.elements();

      ma57cd(&job, &n, fact.data(), &lfact, ifact.data(), &lifact, &one_rhs, drhs, &n, dworkn.data(), &n,
         iworkn.data(), icntl.data(),
         info.data());
   }
}

// rhs vectors are on the "rows", for continuous memory
void Ma57Solver::solve(GeneralMatrix& rhs_in) {
   auto& rhs = dynamic_cast<DenseMatrix&>(rhs_in);

   assert(n == rhs.n_rows());
   solve(static_cast<int>(rhs.n_columns()), rhs.elements(), nullptr);
}

void Ma57Solver::solve(int nrhss, double* rhss, int*) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
   /* the multiple rhs (macd) option in MA57 does not allow for iterative refinement */
   for (int i = 0; i < nrhss; i++) {
      DenseVector<double> v(rhss + i * n, n, true);

      if (v.isZero())
         continue;
      solve(v);
   }
}

bool Ma57Solver::checkErrorsAndReact() {
   bool error = false;
   const int error_flag = info[0];
   const int error_info = info[1];

   switch (error_flag) {
      case 0 :
         break;
      case -1 : {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": N out of range or < -1: " << error_info << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -2 : {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": NNZ out of range or < -1 : " << error_info << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -3 : {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": insufficient space in fact: " << info[1] << " suggest reset to "
                      << info[16] << "\n";
         rpessimism *= 1.1;

         compute_mem_increase(lfact, rpessimism * std::max(lfact, info[16]), "lfact in handling MA57 error -3");
         fact.resize(lfact);

         if (msglev >= 2)
            std::cout << " resetting to " << lfact << "\n";

         error = true;
      }
         break;
      case -4 : {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": insufficient factorization space in ifact: " << info[1]
                      << " suggest reset to " << info[17]
                      << "\n";;
         ipessimism *= 1.1;

         compute_mem_increase(lifact, ipessimism * std::max(lifact, info[17]), "lifact in handling MA57 error -4");
         ifact.resize(lifact);
         if (msglev >= 2)
            std::cout << " resetting to " << lifact << "\n";

         error = true;
      }
         break;
      case -5: {
         if (msglev >= 2)
            std::cerr << "WARNING MA57 " << name << ": Small pivot found when pivoting disabled\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -6: {
         if (msglev >= 1)
            std::cerr << "ERROR M527 " << name
                   << ": change of sign of pivots detected at stage even though matrix supposedly definiet"
                   << error_info
                   << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -7: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": value new int/real array not bigger than old value in MA57ED "
                   << error_info << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -8: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": iterative refinement failed to converge\n";
         error = true;
      }
         break;
      case -9: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": error in permutation array pos " << error_info << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -10: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": icntl[6] " << error_info << " is out of range\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -11: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": LRHS " << error_info << " smaller than n " << n << " on solve call\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -12: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": invalid value " << error_info << " for job\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      };
         break;
      case -13: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": invalid value " << error_info << " for icntl[8]\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      };
         break;
      case -14: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": MC71AD (icntl > 10) failed inside of MA57DD\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -15: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": lkeep " << error_info << " less than required" << error_info << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -16: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": NRHS " << error_info << " less than one" << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -17: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": lwork too small: " << error_info << "\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case -18: {
         if (msglev >= 1)
            std::cerr << "ERROR MA57 " << name << ": METIS ordering requested but METIS was not linked\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }
         break;
      case 1 : {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": detected " << info[2]
                      << " entries out of range in irowM and jcolM; ignored\n";
      }
         break;
      case 2 : {
         if (msglev >= 2)
            std::cout << "WARNING M57 " << name << ": detected " << info[3]
                      << " duplicate entries in user supplied matrix detected - summing them up\n";
      }
         break;
      case 3: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name
                      << ": out of range entries and duplicates detected .. ignoring/summing them up\n";
      }
         break;
      case 4: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": rank deficient matrix detected; apparent rank is " << info[24]
               << " vs " << n << " expected\n";
      }
         break;
      case 5: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name
                      << ": pivots have different sign when factorizing supposedly definite matrix; " << info[25]
                      << " sign changes detected\n";
      }
         break;
      case 8: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": inf norm of computed solution was zero\n";
      }
         break;
      case 10: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": insufficient space in fact: " << lfact << "\n";
         rpessimism *= 1.2;

         compute_mem_increase(lfact, rpessimism * lfact, "lfact in handling MA57 error 10");
         fact.resize(lfact);

         if (msglev >= 2)
            std::cout << " resetting to " << lfact << "\n";

         error = true;
      }
         break;
      case 11: {
         if (msglev >= 2)
            std::cout << "WARNING MA57 " << name << ": insufficient factorization space in ifact: " << lifact << "\n";
         ipessimism *= 1.2;

         compute_mem_increase(lifact, ipessimism * lifact, "lifact in handling MA57 error 11");
         ifact.resize(lifact);
         if (msglev >= 2)
            std::cout << " resetting to " << lifact << "\n";

         error = true;
      }
         break;
      default : {
         assert(error_flag == 0);
      }
         break;
   }

   return error;
}

// TODO same as the one in MA27 - move somewhere else, some common MA_Solver thing maybe..
void Ma57Solver::getIndices(std::vector<int>& irowM, std::vector<int>& jcolM) const {
   const int* krowM = mat_storage->krowM;
   for (int i = 0; i < mat_storage->n; i++) {
      if (mat_storage->fortranIndexed()) {
         assert(krowM[i] - 1 >= 0);
         for (int k = krowM[i] - 1; k < krowM[i + 1] - 1; k++)
            irowM[k] = i + 1;
      } else
         for (int k = krowM[i]; k < krowM[i + 1]; k++)
            irowM[k] = i + 1;
   }

   for (int k = 0; k < nnz; k++) {
      if (!mat_storage->fortranIndexed())
         jcolM[k] = mat_storage->jcolM[k] + 1;
      else
         jcolM[k] = mat_storage->jcolM[k];
   }
}

std::tuple<unsigned int, unsigned int, unsigned int> Ma57Solver::get_inertia() const {

   const int rank = info[24];
   const int n_negative_eigenvalues = info[23];
   const int n_positive_eigenvalues = rank - n_negative_eigenvalues;
   assert(0 <= n_positive_eigenvalues);

   return {n_positive_eigenvalues, n_negative_eigenvalues, n - rank};
}
