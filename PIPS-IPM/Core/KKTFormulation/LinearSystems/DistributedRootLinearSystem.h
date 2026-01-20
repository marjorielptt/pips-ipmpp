/* PIPS
   Authors: Cosmin Petra and Miles Lubin
   See license and copyright information in the documentation */

#ifndef DISTRIBUTEDROOTLINEARSYSTEM_H
#define DISTRIBUTEDROOTLINEARSYSTEM_H

#include "DistributedLinearSystem.h"
#include "DistributedMatrix.h"
#include "SCsparsifier.h"
#include "../../Utilities/LibraryLoader.h"

class SCsparsifier;

class DistributedFactory;

class DistributedProblem;

/**
 * ROOT (= NON-leaf) linear system
 */
class DistributedRootLinearSystem : public DistributedLinearSystem {
   struct MatrixEntryTriplet {
      double val;
      int row;
      int col;
   };

protected:
   void createChildren();

   void print_solver_regularization_and_sc_info(const std::string&& name) const;

private:
   void init();

public:
   /** Reset printing behavior. */
   static void reset_print();

   std::vector<std::unique_ptr<DistributedLinearSystem>> children;

   DistributedRootLinearSystem(const DistributedFactory& factory_, DistributedProblem* prob_, bool is_hierarchy_root = false);

   DistributedRootLinearSystem(const DistributedFactory& factory, DistributedProblem* prob_, std::shared_ptr<Vector<double>> dd_,
      std::shared_ptr<Vector<double>> dq_, std::shared_ptr<Vector<double>> nomegaInv_,
      std::shared_ptr<Vector<double>> primal_reg_, std::shared_ptr<Vector<double>> dual_y_reg_,
      std::shared_ptr<Vector<double>> dual_z_reg_, std::shared_ptr<Vector<double>> rhs_, bool create_sub_root_solver);

   void factor2() override;

   void assembleKKT() override;

   void allreduceAndFactorKKT() override;

   /* Atoms methods of FACTOR2 for a non-leaf linear system */
   virtual void initializeKKT();

   virtual void assembleLocalKKT() = 0;

   void addTermToSchurCompl(size_t childindex, bool use_local_RAC);

   virtual void reduceKKT();

   virtual void factorizeKKT();

   virtual void finalizeKKT() = 0;

   void Ltsolve2(DistributedVector<double>& x, DenseVector<double>& xp, bool) override;

   /* compute (Br0 - sum_j Br_mod_border) - buffer */
   virtual void
   finalizeZ0Hierarchical(DenseMatrix& buffer, BorderLinsys& Br, std::vector<BorderMod>& Br_mod_border, int begin_rows,
      int end_rows);

   /* compute SC += B0_{outer}^T X0 */
   virtual void
   finalize_inner_schur_complement_contribution(AbstractMatrix& SC, DenseMatrix& X0, BorderLinsys& Br, bool is_sym,
      bool is_sparse, int begin_rows,
      int end_rows);

   /* compute -SUM_i Bi_{inner} Ki^-1 Bi_{outer} */
   using DistributedLinearSystem::LsolveHierarchyBorder;

   void
   LsolveHierarchyBorder(DenseMatrix& result, BorderLinsys& Br, std::vector<BorderMod>& Br_mod_border,
      bool use_local_RAC, int begin_cols, int end_cols) override;

   /* compute SUM_i Bli^T X_i = Bli^T Ki^-1 ( ( Bri - sum_j Bmodij Xij ) - Bi_{inner} X0) */
   using DistributedLinearSystem::LtsolveHierarchyBorder;

   void LtsolveHierarchyBorder(AbstractMatrix& res, const DenseMatrix& X0, BorderLinsys& Bl, BorderLinsys& Br,
      std::vector<BorderMod>& br_mod_border,
      bool sym_res, bool sparse_res, bool use_local_RAC, int begin_cols, int end_cols) override;

   void put_primal_diagonal() override;

   void put_dual_inequalites_diagonal() override;

   void clear_dual_equality_diagonal() override;

   void put_barrier_parameter(double barrier) override;

   virtual void AddChild(std::unique_ptr<DistributedLinearSystem> child);

   virtual bool usingSparseKkt() { return hasSparseKkt; };

   ~DistributedRootLinearSystem() override;

   //utilities
   static void myAtPutZeros(DenseSymmetricMatrix* mat);

   static void myAtPutZeros(DenseSymmetricMatrix* mat, int row, int col, int rowExtent, int colExtent);

   // all_reduces specified submatrix (in chunks)
   static void
   submatrixAllReduce(DenseSymmetricMatrix& A, int startRow, int startCol, int nRows, int nCols, MPI_Comm comm);

   void allreduceMatrix(AbstractMatrix& mat, bool is_sparse, bool is_sym, MPI_Comm comm);

   static void
   submatrix_allreduce_full(DenseSymmetricMatrix& A, int startRow, int startCol, int nRows, int nCols, MPI_Comm comm);

   static void submatrix_allreduce_full(DenseMatrix& A, int startRow, int startCol, int nRows, int nCols, MPI_Comm comm);

   // all_reduces specified submatrix as a while
   static void submatrix_allreduce_full(double** A, int startRow, int startCol, int nRows, int nCols, MPI_Comm comm);

   // all_reduces upper half (including diagonal) of specified submatrix
   static void submatrix_allreduce_diag_upper(DenseSymmetricMatrix& A, int substart, int subsize, MPI_Comm comm);

   SCsparsifier precondSC;

protected:

   void createSolverAndSchurComplement(bool sub_root);
   void createSparseSolver(bool sub_root);
   void createDenseSolver();

   /** Initialize C^T * C as a symbolic empty matrix. */
   void create_CTDC_symbolic();
   [[nodiscard]] std::unique_ptr<SymmetricMatrix> create_KKT();

   /* The following are only allocated if we eliminate C from the system. */

   /** Stores C^T (Omega + Reg)^-1 C from the KKT matrix. */
   std::unique_ptr<SparseSymmetricMatrix> CTDC;
   /** Stores for each row of CTDC whether or not that rows contains the diagonal element. */
   std::vector<bool> CTDC_has_diag;


   SparseSymmetricMatrix* kkt_distributed{};

   DenseVector<double>* xDiag{};
   DenseVector<double>* zDiag{};
   DenseVector<double>* zDiagLinkCons{};

   double* sparseKktBuffer{};

   std::unique_ptr<DistributedVector<double>> sol_inner{};

   int childrenProperStart; // first non-dummy child
   int childrenProperEnd;   // end of non-dummy children range (not included)
   bool hasSparseKkt;
   bool usePrecondDist;
   bool allreduce_kkt;

private:
   void initProperChildrenRange();

   void registerMatrixEntryTripletMPI();

   void reduceKKTdist();

   /* collects (reduces) upper right part of dense global symmetric Schur complement; reduces
    *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]       |_ locnx
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ] 0link |
    *   [ 0            0              0    0    0   ] locmy
    *   [ 0            0              0    x    x   ] locmyl
    *   [ 0            0              0    0    x   ] locmzl
    *
    * with C eliminated, or
    *
    *   [ x   0   A0T  C0T   x    x   ]       |_locnx
    *   [ 0  Q00  A00T C00T F00T G00T ] 0link |
    *   [ 0   0    0    0    0    0   ] locmy
    *   [ 0   0    0   Om0   0    0   ] locmz
    *   [ 0   0    0    0    x    x   ] locmyl
    *   [ 0   0    0    0    0    x   ] locmzl
    */
   void reduceKKTdense();

   void reduceKKTsparse();

   void reduceToProc0(int size, double* values);

   void reduceToAllProcs(int size, double* values);

   void syncKKTdistLocalEntries();

   void sendKKTdistLocalEntries(const std::vector<MatrixEntryTriplet>& prevEntries) const;

   [[nodiscard]] std::vector<MatrixEntryTriplet> receiveKKTdistLocalEntries() const;

   [[nodiscard]] std::vector<MatrixEntryTriplet> packKKTdistOutOfRangeEntries(int childStart, int childEnd) const;

   static void finalize_inner_schur_complement_contributionDense(AbstractMatrix& SC_, const DenseMatrix& X0,
      const SparseMatrix* A0_border, const SparseMatrix* C0_border, const SparseMatrix* A00_border,
      const SparseMatrix* F0vec_border, const SparseMatrix* G0vec_border, const SparseMatrix* F0cons_border,
      const SparseMatrix* G0cons_border, bool is_sym,
      int begin_rows, int end_rows);

   static void finalize_inner_schur_complement_contributionSparse(AbstractMatrix& SC_, const DenseMatrix& X0,
      const SparseMatrix* A0_border, const SparseMatrix* C0_border, const SparseMatrix* A00_border,
      const SparseMatrix* F0vec_border, const SparseMatrix* G0vec_border, const SparseMatrix* F0cons_border,
      const SparseMatrix* G0cons_border, int begin_rows,
      int end_rows);

   MPI_Datatype MatrixEntryTriplet_mpi;

#ifdef TIMING
   protected:
    void afterFactor();
#endif
};

#endif
