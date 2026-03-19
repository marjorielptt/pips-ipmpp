/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP */

#ifndef MA57LINSYS_H
#define MA57LINSYS_H

#include "../DoubleLinearSolver.h"
#include "../../LinearAlgebra/Dense/DenseVector.hpp"
#include "../../LinearAlgebra/Sparse/SparseSymmetricMatrix.h"
#include "../../LinearAlgebra/Dense/DenseMatrix.h"
#include "../../Utilities/LibraryLoader.h"

#include <vector>
#include <memory>

typedef int ma57int;

#define PIPS_DECL_MA57AD(x) void (x)( \
   const ma57int* n,     /**< Order of matrix. */ \
   const ma57int* ne,    /**< Number of entries. */ \
   ma57int*       irn,   /**< Matrix nonzero row structure */ \
   ma57int*       jcn,   /**< Matrix nonzero column structure */ \
   const ma57int* lkeep, /**< Workspace for the pivot order of lenght 3*n */ \
   ma57int*       keep,  /**< Workspace for the pivot order of lenght 3*n */ \
   /* Automatically iflag = 0; ikeep pivot order iflag = 1 */ \
   ma57int*       iwork, /**< Integer work space. */ \
   ma57int*       icntl, /**< Integer Control parameter of length 30 */ \
   ma57int*       info,  /**< Statistical Information; Integer array of length 20 */ \
   double*        rinfo  /**< Double Control parameter of length 5 */ \
)

#define PIPS_DECL_MA57BD(x) void (x)( \
   const ma57int* n,      /**< Order of matrix. */ \
   const ma57int* ne,     /**< Number of entries. */ \
   const double*  a,      /**< Numerical values. */ \
   double*        fact,   /**< Entries of factors. */ \
   const ma57int* lfact,  /**< Length of array `fact'. */ \
   ma57int*       ifact,  /**< Indexing info for factors. */ \
   const ma57int* lifact, /**< Length of array `ifact'. */ \
   const ma57int* lkeep,  /**< Length of array `keep'. */ \
   const ma57int* keep,   /**< Integer array. */ \
   ma57int*       iwork,  /**< Workspace of length `n'. */ \
   ma57int*       icntl,  /**< Integer Control parameter of length 20. */ \
   double*        cntl,   /**< Double Control parameter of length 5. */ \
   ma57int*       info,   /**< Statistical Information; Integer array of length 40. */ \
   double*        rinfo   /**< Statistical Information; Real array of length 20. */ \
)

#define PIPS_DECL_MA57CD(x) void (x)( \
   const ma57int* job,    /**< Solution job. */ \
   const ma57int* n,      /**< Order of matrix. */ \
   const double*  fact,   /**< Entries of factors. */ \
   const ma57int* lfact,  /**< Length of array `fact'. */ \
   const ma57int* ifact,  /**< Indexing info for factors. */ \
   const ma57int* lifact, /**< Length of array `ifact'. */ \
   const ma57int* nrhs,   /**< Number of right hand sides. */ \
   double*        rhs,    /**< Numerical Values. */ \
   const ma57int* lrhs,   /**< Leading dimensions of `rhs'. */ \
   double*        work,   /**< Real workspace. */ \
   const ma57int* lwork,  /**< Length of `work', >= N*NRHS. */ \
   ma57int*       iwork,  /**< Integer array of length `n'. */ \
   ma57int*       icntl,  /**< Integer Control parameter array of length 20. */ \
   ma57int*       info    /**< Statistical Information; Integer array of length 40. */ \
)

#define PIPS_DECL_MA57DD(x) void (x)( \
    const ma57int* job,     \
    const ma57int* n,       \
    const ma57int* ne,      \
    const double*  a,       \
    const ma57int* irn,     \
    const ma57int* jcn,     \
    const double*  fact,    \
    const ma57int* lfact,   \
    const ma57int* ifact,   \
    const ma57int* lifact,  \
    const double*  rhs,     \
    double*        x_,      \
    double*        resid,   \
    double*        w,       \
    ma57int*       iw,      \
    ma57int*       icntl,   \
    double*        cntl,    \
    ma57int*       info,    \
    double*        rinfo    \
)

#define PIPS_DECL_MA57ED(x) void (x)( \
   const ma57int*  n,      \
   ma57int*        ic,  /**< 0: copy real array.  >=1:  copy integer array. */ \
   ma57int*        keep,   \
   const double*   fact,   \
   const ma57int*  lfact,  \
   double*         newfac, \
   const ma57int*  lnew,   \
   const ma57int*  ifact,  \
   const ma57int*  lifact, \
   ma57int*        newifc, \
   const ma57int*  linew,  \
   ma57int*        info    \
)

#define PIPS_DECL_MA57ID(x) void (x)( \
   double*  cntl, \
   ma57int* icntl \
)

/** implements the linear solver class using the HSL MA57 solver
 *
 * @ingroup LinearSolvers
 */
class Ma57Solver : public DoubleLinearSolver {

protected:
   const SparseStorage* mat_storage;

   /** control structures MA57 */
   std::vector<int> icntl = std::vector<int>(20);
   std::vector<int> info = std::vector<int>(40);
   std::vector<double> cntl = std::vector<double>(5);
   std::vector<double> rinfo = std::vector<double>(20);

   /** precision aimed for with iterative refinement */
   const double precision = 1e-5;

   const int max_tries = 4;
   const int n_iterative_refinement = 2;

   /** 0: silent, 1: errors, 2: warnings from interface, 3: messages from MA57 */
   int msglev{1};

   /** the Threshold Pivoting parameter may need to be increased during
    * the algorithm if poor precision is obtained from the linear
    * solves. Larger values enforce greater stability in the factorization.
    */
   const double threshold_pivoting_max = 1.0;
   const double threshold_pivoting_factor = 10.0;
   const double default_pivoting = 0.01;

   /** During factorization entries smaller than small pivot will not
    * be accepted as pivots and the matrix will be treated as singular.
    *
    * This is the min we are willing to go with our pivots.
    */
   const double threshold_pivtol = 1e-20;
   const double threshold_pivtol_factor = 0.1;
   const double default_pivtol = 1.0e-7;

   /** index arrays for the factorization */
   std::vector<int> irowM, jcolM;

   /** nonzero element of the factors */
   std::vector<double> fact;

   /** vectors for solve */
   std::vector<double> x;
   std::vector<double> resid;

   /** dimension of the whole matrix */
   const int n;

   /** number of nonzeros in the matrix */
   int nnz;

   /** temporary storage */
   int lkeep{-1};
   std::vector<int> keep;

   /** temporary storage for the factorization process */
   int lifact = -1, lfact = -1;
   std::vector<int> ifact;

   std::vector<int> iworkn;
   std::vector<double> dworkn;

   /** amounts by which to increase allocated factorization space when
    * inadequate space is detected. ipessimism is for array "iw",
    * rpessimism is for the array "fact". */
   double ipessimism = 3.0;
   double rpessimism = 3.0;

   /** amount of solvers that might call this routine - used to duplicate data structures
    * where ever necessary to make the solve calls thread safe
    */
   const int n_threads{1};

   /** to distinguish between root and leaf solver in error messages */
   const std::string name;

   bool freshFactor{false};

   /** called the very first time a matrix is factored. Allocates space
    * for the factorization and performs ordering
    */
   virtual void firstCall();

   /** the Threshold Pivoting parameter, stored as U in the ma27dd
    *  common block. Takes values in the range [-0.5,0.5]. If negative no
    *  numerical pivoting will be performed - if positive numerical pivoting
    *  will be performed. If no pivoting is applied the subroutine will fail when
    *  a zero pivot is encountered. Larger values enforce greater stability in the
    *  factorization as they insist on
    *  larger pivots. Smaller values preserve sparsity at the cost of
    *  using smaller pivots.
    */
   [[nodiscard]] double thresholdPivoting() const { return cntl[0]; }
   void setThresholdPivoting(double piv) { cntl[0] = piv; }

   /** the "small pivot" parameter, stored as pivtol in the common
    * block ma27td. The factorization will not accept a pivot whose
    * absolute value is less than this parameter as a 1x1 pivot or as
    * the off-diagonal in a 2x2 pivot.  */
   [[nodiscard]] double getSmallPivot() const { return cntl[1]; }
   void setSmallPivot(double tol) { cntl[1] = tol; }

   [[nodiscard]] int minimumRealWorkspace() const { return info[4]; }
   [[nodiscard]] int minimumIntWorkspace() const { return info[5]; }

   void init();
   bool checkErrorsAndReact();

   void getIndices(std::vector<int>& irowM, std::vector<int>& jcolM) const;

public:
   explicit Ma57Solver(const SparseSymmetricMatrix& sgm, std::shared_ptr<LibraryLoader> hslloader_, std::string name = "leaf");

   ~Ma57Solver() override = default;

   using DoubleLinearSolver::solve;
   STATUS solve(Vector<double>& rhs) override;
   STATUS solve(int nrhss, double* rhss, int*) override;
   STATUS solve(GeneralMatrix& rhs) override;

   STATUS diagonalChanged(int idiag, int extent) override;
   STATUS matrixChanged() override;

   [[nodiscard]] bool reports_inertia() const override { return true; };
   [[nodiscard]] std::tuple<unsigned int, unsigned int, unsigned int> get_inertia() const override;
protected:
   STATUS solve(int solveType, Vector<double>& rhs);
//   int* new_iworkn(int dim);
//   double* new_dworkn(int dim);

   std::shared_ptr<LibraryLoader> hslloader;

   // symbolic factorization
   PIPS_DECL_MA57AD(*ma57ad){};
   // numerical factorization
   PIPS_DECL_MA57BD(*ma57bd){};
   // solution
   PIPS_DECL_MA57CD(*ma57cd){};
   // ?
   PIPS_DECL_MA57DD(*ma57dd){};
   // copy arrays
   PIPS_DECL_MA57ED(*ma57ed){};
   // initialize solver
   PIPS_DECL_MA57ID(*ma57id){};

};

#endif
