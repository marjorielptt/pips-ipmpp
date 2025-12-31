/* Implements the solution of the reduced linear root system:
 *
 *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
 *   [ 0            0              0    0    0   ]
 *   [ 0            0              0    x    x   ]
 *   [ 0            0              0    0    x   ]
 *
 * with C eliminated, or
 *
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *   [ 0   0    0    0    0    0   ]
 *   [ 0   0    0   Om0   0    0   ]
 *   [ 0   0    0    0    x    x   ]
 *   [ 0   0    0    0    0    x   ]
 *
 */

#ifndef SAUGLINSYS
#define SAUGLINSYS

#include "DistributedRootLinearSystem.h"
#include <memory>

class DistributedProblem;

/**
 * ROOT (= NON-leaf) linear system in reduced augmented form
 */
class sLinsysRootAug : public DistributedRootLinearSystem {

public:
   /** Reset printing behavior. */
   static void reset_print() { printed_slinsys_root = false; }

   sLinsysRootAug(const DistributedFactory& factory_, DistributedProblem* prob_, bool is_hierarchy_root = false);
   sLinsysRootAug(const DistributedFactory& factory, DistributedProblem* prob_, std::shared_ptr<Vector<double>> dd_, std::shared_ptr<Vector<double>> dq_, std::shared_ptr<Vector<double>> nomegaInv_,
         std::shared_ptr<Vector<double>> regP, std::shared_ptr<Vector<double>> regDy, std::shared_ptr<Vector<double>> regDz, std::shared_ptr<Vector<double>> rhs_, bool creat_solvers);
   ~sLinsysRootAug() override = default;

   void finalizeKKT() override;

   void Lsolve(Vector<double>& x) override;
   void Dsolve(Vector<double>& x) override;
   void Ltsolve(Vector<double>& x) override;

   using DistributedLinearSystem::LsolveHierarchyBorder;
   void LsolveHierarchyBorder(DenseMatrix& result, BorderLinsys& Br, std::vector<BorderMod>& Br_mod_border, int begin_cols,
         int end_cols) override;

   using DistributedLinearSystem::LtsolveHierarchyBorder;
   void LtsolveHierarchyBorder(AbstractMatrix& res, const DenseMatrix& X0, BorderLinsys& Bl, BorderLinsys& Br, std::vector<BorderMod>& br_mod_border,
         bool sym_res, bool sparse_res, int begin_cols, int end_cols) override;

   void
   add_regularization_local_kkt(double primal_regularization, double dual_equality_regularization, double dual_inequality_regularization) override;
   void put_dual_inequalites_diagonal() override;

protected:
   void assembleLocalKKT() override;

   void solveReduced(DenseVector<double>& b);
   void solveReducedBlocked(DenseMatrix& rhs_mat_transp, int rhs_start, int n_rhs);

   using LinearSystem::solve; /* Bring base class solve into scope to avoid hiding with solve(DenseVector<double>&). */
   void solve(DenseVector<double>& b);
   void solveBlocked(DenseMatrix& rhs_mat_transp, int rhs_start, int n_rhs);

   void addBlTKiInvBrToRes(AbstractMatrix& result, BorderLinsys& Bl, BorderLinsys& Br, std::vector<BorderMod>& Br_mod_border, bool sym_res,
         bool sparse_res) override;
   void addBlTKiInvBrToResBlockwise(AbstractMatrix& result, BorderLinsys& Bl, BorderLinsys& Br, std::vector<BorderMod>& Br_mod_border, bool sym_res,
         bool sparse_res, DenseMatrix& buffer_b0, int begin_cols, int end_cols);

private:
   void solveWithIterRef(DenseVector<double>& b);
   void solveWithBiCGStab(DenseVector<double>& b);

   void DsolveHierarchyBorder(DenseMatrix& b, int n_cols) override;

   /** Computes CtDC and adds it to the Schur complement. */
   void schur_complement_compute_CtDC_and_add(const DenseVector<double>& diagonal);

   /** computes CtDC and stores it in CtDC_loc + adds it to the Schur complement. If CtDC == nullptr it will also allocate CtDC */
   void clear_CtDC_from_schur_complement();

   // add specified columns of given matrix Ht (either Ft or Gt) to Schur complement
   void addLinkConsBlock0Matrix(const SparseMatrix& Ht, int nHtOffsetCols, int nKktOffsetCols, int startCol, int endCol) const;

   void addBorderX0ToRhs(DistributedVector<double>& rhs, const DenseVector<double>& x0, BorderLinsys& border) override;

   void addBorderTimesRhsToB0(DistributedVector<double>& rhs, DenseVector<double>& b0, BorderLinsys& border) override;

   /** y = beta*y - alpha* SC * x */
   void SCmult(double beta, DenseVector<double>& y, double alpha, DenseVector<double>& x);

   void schur_complement_put_primal_block(const DenseVector<double>& diagonal) const;
   void schur_complement_put_AT_block() const;
   void schur_complement_put_CT_block() const;
   void schur_complement_put_ineq_duals() const;
   void schur_complement_put_FT_block() const;
   void schur_complement_put_GT_block(const DenseVector<double>& zDiagLinkCons) const;
   void schur_complement_put_FT_and_GT_dist(const DenseVector<double>& zDiagLinkCons) const;
   void schur_complement_put_FT_and_GT_block(const DenseVector<double>& zDiagLinkCons) const;

   /* For elimination of C. */
   template <bool if_neg>
   void schur_complement_sparse_add_CtDC();
   template <bool if_neg>
   void schur_complement_dense_add_CtDC();

   /** Whether additional output should be displayed; returns true on the first call and after each invocation of reset_print(). */
   static bool should_print();
   /** Static member tracking for should_print's behavior. */
   static inline bool printed_slinsys_root = false;

   /** Vectors for computing the right hand side with C eliminated. reduced_rhss_blocked is used for the hierarchical approach. */
   std::vector<double> reduced_rhss_blocked;
   std::unique_ptr<DenseVector<double>> reduced_rhs;

   /** Buffer for (D + reg)^-1. */
   std::unique_ptr<DenseVector<double>> dual_inequality_diagonal_regularized{};


#ifdef TIMING
   double troot_total{0.0};
   double tchild_total{0.0};
   double tcomm_total{0.0};
#endif
};

#endif
