/* PIPS
   Authors: Cosmin Petra
   See license and copyright information in the documentation */

// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "sLinsysRootAug.h"
#include "DistributedProblem.hpp"
#include "BorderedSymmetricMatrix.h"
#include "PIPSIPMppOptions.h"
#include "DistributedFactory.hpp"
#include <memory>
#include <unistd.h>
#include <cmath>

//#define DUMPKKT
#ifdef DUMPKKT
#include <iostream>
#include <fstream>
#endif

/** Whether additional output should be displayed; returns true on the first call and after each invocation of reset_print(). */
bool sLinsysRootAug::should_print() {
   if (PIPS_MPIgetRank() != 0)
      return false;
   if (!printed_slinsys_root) {
      printed_slinsys_root = true;
      return true;
   }
   return false;
}

/* Return the number of indices in the given sparse row idx[inz_start,..,inz_end) that are >= col_start. Row must be sorted. */
static int get_nnz_row_sparse_starting_from_col(int inz_start, int inz_end, int col_start, const int* idx) {
   /* We need to find the first entry in each row with column index >= col_start. */
   while (inz_start < inz_end) {
      const int jcol = idx[inz_start];

      /* Break if we found the start of the subrow. */
      if (jcol >= col_start)
         break;

      ++inz_start;
   }
   assert(inz_start <= inz_end);

   return inz_end - inz_start;
}

sLinsysRootAug::sLinsysRootAug(const DistributedFactory& factory_, DistributedProblem* prob_, bool is_hierarchy_root)
    : DistributedRootLinearSystem(factory_, prob_, is_hierarchy_root) {

   if (!is_hierarchy_root) {
      if (should_print())
         print_solver_regularization_and_sc_info("sLinsysRootAug");
   }

   if (eliminate_c)
      reduced_rhs = std::make_unique<DenseVector<double>>(locnx + locmy + locmyl + locmzl);
}

sLinsysRootAug::sLinsysRootAug(const DistributedFactory& factory_, DistributedProblem* prob_, std::shared_ptr<Vector<double>> dd_,
      std::shared_ptr<Vector<double>> dq_, std::shared_ptr<Vector<double>> nomegaInv_, std::shared_ptr<Vector<double>> regP,
      std::shared_ptr<Vector<double>> regDy, std::shared_ptr<Vector<double>> regDz, std::shared_ptr<Vector<double>> rhs_, bool create_sub_root_solver)
    : DistributedRootLinearSystem(factory_, prob_, std::move(dd_), std::move(dq_), std::move(nomegaInv_), std::move(regP), std::move(regDy),
            std::move(regDz), std::move(rhs_), create_sub_root_solver) {
   assert(pipsipmpp_options::get_bool_parameter("HIERARCHICAL"));
   assert(computeBlockwiseSC);

   if (eliminate_c)
      reduced_rhs = std::make_unique<DenseVector<double>>(locnx + locmy + locmyl + locmzl);
}

/* Add corner block (or its reduced version if eliminate_c == true) to the KKT matrix
 *
 * [ Q0 A0T C0T F0T G0T  ]
 * [ A0  0   0   0   0   ]
 * [ C0  0  Om0  0   0   ]
 * [ F0  0   0   0   0   ]
 * [ G0  0   0   0 OmN+1 ]
 */
void sLinsysRootAug::finalizeKKT() {
   assert_if_then_else(eliminate_c, kkt->size() == locnx + locmy + locmyl + locmzl, kkt->size() == locnx + locmy + locmz + locmyl + locmzl);

   const int myRank = PIPS_MPIgetRank(mpiComm);
   const int mpiCommSize = PIPS_MPIgetSize(mpiComm);
   const bool iAmLastRank = (myRank == mpiCommSize - 1);

   resource_monitor->recFactTmLocal_start();
   resource_monitor->recSchurMultLocal_start();

   /* put Q+ X^{-1} Z - C' * diag(zDiag) * C into Schur complement */

   /* For the distributed KKT, only the last rank adds non-linking blocks. */
   if (!usePrecondDist || iAmLastRank) {

      /* put Q + diag(q) + X^{-1} Z */
      schur_complement_put_primal_block(*xDiag);

      if (eliminate_c && locmz > 0) {
         assert(zDiag);

         /* update Schur complement with -C' diag(zDiag) C */
         schur_complement_compute_CTDC_and_add(*zDiag);
      }

      /* put AT into Schur complement */
      schur_complement_put_AT_block();

      if (!eliminate_c && locmz > 0) {
         schur_complement_put_CT_block();
         schur_complement_put_ineq_duals();
      }
   }

   schur_complement_put_FT_and_GT_block(*zDiagLinkCons);

   resource_monitor->recSchurMultLocal_stop();
   resource_monitor->recFactTmLocal_stop();
}

void sLinsysRootAug::assembleLocalKKT() {
   const bool is_layer_only_twolinks = data->isHierarchySparseTopLayerOnlyTwolinks();
   assert_if_then(!pipsipmpp_options::get_bool_parameter("HIERARCHICAL"), !is_layer_only_twolinks);

   for (size_t c = 0; c < children.size(); ++c) {
      if (children[c]->mpiComm == MPI_COMM_NULL)
         continue;

      children[c]->resource_monitor->recFactTmChildren_start();

      //---------------------------------------------
      addTermToSchurCompl(c, !is_layer_only_twolinks);

      //---------------------------------------------
      children[c]->resource_monitor->recFactTmChildren_stop();
   }
}

void sLinsysRootAug::schur_complement_put_primal_block(const DenseVector<double>& diagonal) const {
   assert(diagonal.length() == locnx);
   assert(data->getLocalQ().krowM()[locnx] == 0 && "Q currently not supported for sparse kkt");

   if (locnx <= 0) {
      return;
   }

   /* put diagonal diag = diag(Q) + X^{-1} Z + primal_regularization */
   kkt->atAddDiagonal(0, diagonal);
}

/* Add Om0 diagonal to Schur complement. */
void sLinsysRootAug::schur_complement_put_ineq_duals() const {
   const int row_offset = locnx + locmy;

   if (hasSparseKkt) {
      auto& sparse_schur_complement = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
      const int* krowKkt = sparse_schur_complement.krowM();
      double* MKkt = sparse_schur_complement.M();

      for (int i_ineq = 0; i_ineq < locmz; ++i_ineq) {
         const int diag_pos = krowKkt[row_offset + i_ineq];
         assert(sparse_schur_complement.jcolM()[diag_pos] == row_offset + i_ineq);

         MKkt[diag_pos] = (*zDiag)[i_ineq];
      }
   }
   else {
      auto& dense_schur_complement = dynamic_cast<DenseSymmetricMatrix&>(*kkt);
      dense_schur_complement.atPutDiagonal(row_offset, *zDiag);
   }
}

/* Put Ct into
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *   [ 0   0    0    0    0    0   ]
 *   [ 0   0    0   Om0   0    0   ]
 *   [ 0   0    0    0    x    x   ]
 *   [ 0   0    0    0    0    x   ]
 */
void sLinsysRootAug::schur_complement_put_CT_block() const {

   if (locmz == 0)
      return;

   const int C_index_offset = locnx + locmy;
   const SparseMatrix& CT = data->getLocalD().getTranspose(); /* yes, D */

   if (hasSparseKkt) {
      const SparseMatrix& AT = data->getLocalB().getTranspose(); /* yes, B */
      auto& sparse_schur_complement = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
      int* krowKkt = sparse_schur_complement.krowM();
#ifndef NDEBUG
      int* jcolKkt = sparse_schur_complement.jcolM();
#endif
      double* MKkt = sparse_schur_complement.M();

      /* the structure for At has been pre-allocated in the schur complement */
      const int* krowAt = AT.krowM();
      const int* krowCt = CT.krowM();
#ifndef NDEBUG
      const int* jcolCt = CT.jcolM();
#endif
      const double* MCt = CT.M();

      const int n_0link_vars = data->getN0LinkVars();
      const int n_true_link_vars = locnx - n_0link_vars;

      /* Add to the first block row. */
      for (int irow = 0; irow < n_true_link_vars; ++irow) {
         const int Ct_row_start = krowCt[irow];
         const int Ct_row_end = krowCt[irow + 1];
         /* Offset 'x'. */
         int Ct_offset = n_true_link_vars - irow;
         /* Offset A0T. */
         Ct_offset += (krowAt[irow + 1] - krowAt[irow]);

         const int Ct_block_start = krowKkt[irow] + Ct_offset;
         assert(Ct_block_start + (Ct_row_end - Ct_row_start) <= krowKkt[irow + 1]);

         for (int inz = Ct_row_start; inz < Ct_row_end; ++inz) {
            assert(jcolCt[inz] < locmz);
            assert(jcolKkt[Ct_block_start + (inz - Ct_row_start)] == (C_index_offset + jcolCt[inz]));

            MKkt[Ct_block_start + (inz - Ct_row_start)] += MCt[inz];
         }
      }

      /* Add the second block row. */
      for (int irow = n_true_link_vars; irow < locnx; ++irow) {
         const int Ct_row_start = krowCt[irow];
         const int Ct_row_end = krowCt[irow + 1];

         /* Offset diagonal and A00T. */
         int Ct_block_start = krowKkt[irow] + 1 + krowAt[irow + 1] - krowAt[irow];
         assert(Ct_block_start + (Ct_row_end - Ct_row_start) <= krowKkt[irow + 1]);

         for (int inz = Ct_row_start; inz < Ct_row_end; ++inz) {
            assert(jcolCt[inz] < locmz);
            assert(jcolKkt[Ct_block_start + (inz - Ct_row_start)] == (C_index_offset + jcolCt[inz]));

            MKkt[Ct_block_start + (inz - Ct_row_start)] += MCt[inz];
         }
      }
   }
   else {
      auto& dense_schur_complement = dynamic_cast<DenseSymmetricMatrix&>(*kkt);
      dense_schur_complement.add_matrix_at(CT, 0, C_index_offset);
   }
}

/* Add F0T and F00T to either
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
 */
void sLinsysRootAug::schur_complement_put_FT_block() const {
   if (locmyl == 0)
      return;

   const int n_0link_vars = data->getN0LinkVars();
   const int offset = eliminate_c ? locnx + locmy : locnx + locmy + locmz;
   const SparseMatrix& Ft = data->getLocalF().getTranspose();

   if (hasSparseKkt) {
      auto& sparse_schur_complement = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
      int* krowKkt = sparse_schur_complement.krowM();
      double* MKkt = sparse_schur_complement.M();

#ifndef NDEBUG
      int* jcolKkt = sparse_schur_complement.jcolM();
#endif

      const double* MFt = Ft.M();
      const int* krowFt = Ft.krowM();
      const int* jcolFt = Ft.jcolM();

      const int* krowGt = nullptr;

      /* We determine the position for F from the back of the matrix. */
      if (locmzl > 0) {
         const SparseMatrix& Gt = data->getLocalG().getTranspose();
         krowGt = Gt.krowM();
      }

      for (int irow = 0; irow < locnx; ++irow) {
         const bool sparseRow = (irow >= locnx - n_0link_vars);
         const int row_start = krowFt[irow];
         const int row_end = krowFt[irow + 1];

         if (sparseRow) {
            int blockStart = krowKkt[irow + 1] - (row_end - row_start);

            if (locmzl > 0)
               blockStart -= (krowGt[irow + 1] - krowGt[irow]);

            assert(blockStart >= krowKkt[irow]);

            for (int inz = row_start, shift = 0; inz < row_end; ++inz, ++shift) {
               assert(jcolFt[inz] < locmyl);
               assert(jcolKkt[blockStart + shift] == offset + jcolFt[inz]);

               MKkt[blockStart + shift] += MFt[inz];
            }
         }
         else {
            const int blockStart = krowKkt[irow + 1] - locmyl - locmzl;
            assert(blockStart >= krowKkt[irow]);

            for (int inz = krowFt[irow]; inz < row_end; ++inz) {
               const int jcol = jcolFt[inz];
               assert(jcol < locmyl);
               assert(jcolKkt[blockStart + jcol] == offset + jcol);

               MKkt[blockStart + jcol] += MFt[inz];
            }
         }
      }
   }
   else {
      dynamic_cast<DenseSymmetricMatrix&>(*kkt).add_matrix_at(Ft, 0, offset);
   }
}

/* Add G0T and G00T to either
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
 */
void sLinsysRootAug::schur_complement_put_GT_block(const DenseVector<double>& zDiagLinkCons) const {

   if (locmzl == 0)
      return;

   const int n_0link_vars = data->getN0LinkVars();
   const int offset = eliminate_c ? locnx + locmy + locmyl : locnx + locmy + locmz + locmyl;
   const SparseMatrix& Gt = data->getLocalG().getTranspose();

   if (hasSparseKkt) {
      auto& sparse_schur_complement = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
      int* krowKkt = sparse_schur_complement.krowM();
      double* MKkt = sparse_schur_complement.M();

      const double* MGt = Gt.M();
      const int* jcolGt = Gt.jcolM();
      const int* krowGt = Gt.krowM();

#ifndef NDEBUG
      int* jcolKkt = sparse_schur_complement.jcolM();
#endif

      for (int irow = 0; irow < locnx; ++irow) {
         const int row_start = krowGt[irow];
         const int row_end = krowGt[irow + 1];
         const bool sparseRow = (irow >= locnx - n_0link_vars);

         if (sparseRow) {
            const int blockStart = krowKkt[irow + 1] - (row_end - row_start);
            assert(blockStart >= krowKkt[irow]);

            for (int inz = row_start, shift = 0; inz < row_end; ++inz, ++shift) {
               assert(jcolGt[inz] < locmzl);
               assert(jcolKkt[blockStart + shift] == offset + jcolGt[inz]);

               MKkt[blockStart + shift] += MGt[inz];
            }
         }
         else {
            const int blockStart = krowKkt[irow + 1] - locmzl;

            assert(blockStart >= krowKkt[irow]);

            for (int inz = row_start; inz < row_end; ++inz) {
               const int col = jcolGt[inz];
               assert(col < locmzl);
               assert(jcolKkt[blockStart + col] == offset + col);

               MKkt[blockStart + col] += MGt[inz];
            }
         }
      }

      kkt->atAddDiagonal(offset, zDiagLinkCons);
   }
   else {
      auto& kkt_dense = dynamic_cast<DenseSymmetricMatrix&>(*kkt);
      kkt_dense.add_matrix_at(Gt, 0, offset);
      kkt_dense.atAddDiagonal(offset, zDiagLinkCons);
   }
}

/* Add F0T and F00T and G0T G00T into either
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
 * In the distributed case, we only put parts of F00T and G00T that correspond to two-link rows that reside on this process (and the rest of the
 * matrix is not allocated). So if this process owns blocks i,..,j, we put F0 like so
 *
 *    Fi      Fi+1        Fj-1      Fj        F0
 *
 *  [   .  ] [   .  ]    [   0  ] [   0  ]   [   ]
 *  [Fli-1'] [   0  ]    [   .  ] [   .  ]   [ x ]
 *  [  Fli ] [ Fli' ]    [   .  ] [   .  ]   [ x ]
 *  [   0  ] [ Fli+1]    [   0  ] [   .  ]   [ x ]
 *  [   .  ] [   0  ] .. [Flj-2'] [   0  ]   [ x ]
 *  [   .  ] [   .  ]    [Flj-1 ] [Flj-1']   [ x ]
 *  [   .  ] [   .  ]    [   0  ] [  Flj ]   [ x ]
 *  [   .  ] [   .  ]    [   .  ] [   0  ]   [   ]
 *  [   .  ] [   .  ]    [   .  ] [   .  ]   [   ]
 *  [   0  ] [   0  ]    [   0  ] [   0  ]   [   ]
 *  [  Fgi ] [ Fgi+1]    [ Fgj-1] [  Fgj ]   [ x ]
 *
 *
 * F00T and G00T is put completely (as it is not being allreduced). The part corresponding to the dense border is only put by one process.
 */
void sLinsysRootAug::schur_complement_put_FT_and_GT_dist(const DenseVector<double>& zDiagLinkCons) const {
   assert(hasSparseKkt);
   auto& kkt_sparse = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
   const int myRank = PIPS_MPIgetRank(mpiComm);
   const int childStart = childrenProperStart;
   const int childEnd = childrenProperEnd;

#ifndef NDEBUG
   const int* const jcolKkt = kkt_sparse.jcolM();
#endif
   int* const krowKkt = kkt_sparse.krowM();
   double* const MKkt = kkt_sparse.M();

   assert(childStart >= 0 && childStart < childEnd);

   assert(!kkt_sparse.is_lower());
   assert(locmyl >= 0 && locmzl >= 0);

   // TODO: instead of true pass childStart + 1 if it is clear enough?
   /* Get this prcesses range of two link diagonal blocks. */
   const auto [local2linksStartEq, local2linksEndEq, local2linksStartIneq, local2linksEndIneq] =
         data->get_schur_complement_start_end_rows_of_local_two_links<true>(childStart, childEnd, eliminate_c);

   const int n_2link_rowsLocalEq = local2linksEndEq - local2linksStartEq;

   PIPSdebugMessage("rank %d FT local columns: %d-%d \n", myRank, local2linksStartEq, local2linksEndEq);
   PIPSdebugMessage("rank %d GT local columns: %d-%d \n", myRank, local2linksStartIneq, local2linksEndIneq);

   /////////////////////////////////////////////////////////////
   // update the KKT with Ft
   /////////////////////////////////////////////////////////////
   const int offset_Ft = eliminate_c ? locnx + locmy : locnx + locmy + locmz;
   if (locmyl > 0) {
      const SparseMatrix& Ft = data->getLocalF().getTranspose();

      /* Add locally owned sparse part of Ft. This would be the part corresponding to the Fli and Fli' blocks. */
      addLinkConsBlock0Matrix(Ft, offset_Ft, 0, local2linksStartEq, local2linksEndEq);

      const int n_2link_rowsEq = data->n_2link_rows_eq();
      const int bordersizeEq = locmyl - n_2link_rowsEq;
      const int borderstartEq = offset_Ft + n_2link_rowsEq;

      /* Rank 0 also adds the rest of FT. This is both, the global part of F */
      if (myRank == 0) {
         PIPSdebugMessage("rank %d FT border columns: %d-%d \n", myRank, borderstartEq, borderstartEq + bordersizeEq);

         /* Add (shared) border part of Ft. */
         addLinkConsBlock0Matrix(Ft, offset_Ft, n_2link_rowsLocalEq, borderstartEq, borderstartEq + bordersizeEq);
      }
   }

   /////////////////////////////////////////////////////////////
   // update the KKT with Gt and add z diagonal
   /////////////////////////////////////////////////////////////
   const int offset_Gt = eliminate_c ? locnx + locmy + locmyl : locnx + locmy + locmz + locmyl;
   if (locmzl > 0) {
      const SparseMatrix& Gt = data->getLocalG().getTranspose();
      const int n_2link_rowsIneq = data->n_2link_rows_ineq();
      const int bordersizeIneq = locmzl - n_2link_rowsIneq;
      const int borderstartIneq = offset_Gt + n_2link_rowsIneq;

      // add locally owned sparse part of Gt
      addLinkConsBlock0Matrix(Gt, offset_Gt, n_2link_rowsLocalEq, local2linksStartIneq, local2linksEndIneq);

      if (myRank == 0) {
         const int n_2link_rowsLocalIneq = local2linksEndIneq - local2linksStartIneq;
         PIPSdebugMessage("rank %d GT border columns: %d-%d\n", myRank, borderstartIneq, borderstartIneq + bordersizeIneq);

         // add (shared) border part of Gt
         addLinkConsBlock0Matrix(Gt, offset_Gt, n_2link_rowsLocalEq + n_2link_rowsLocalIneq, borderstartIneq, borderstartIneq + bordersizeIneq);
      }

      assert(local2linksStartIneq >= offset_Gt);
      assert(local2linksEndIneq <= offset_Gt + locmzl);

      const int szDiagLocalStart = local2linksStartIneq - (offset_Gt);
      assert(szDiagLocalStart >= 0);
      assert(szDiagLocalStart < locmzl || (szDiagLocalStart == locmzl && local2linksStartIneq == local2linksEndIneq));

      // add locally owned part of z diagonal
      for (int i = szDiagLocalStart, iKkt = local2linksStartIneq; iKkt < local2linksEndIneq; ++i, ++iKkt) {
         const int idx = krowKkt[iKkt];
         assert(jcolKkt[idx] == iKkt);
         assert(i < locmzl);

         MKkt[idx] += zDiagLinkCons[i];
      }

      if (myRank == 0) {
         const int szDiagBorderStart = borderstartIneq - (offset_Gt);

         assert(szDiagBorderStart >= 0 && szDiagBorderStart <= locmzl);
         assert(szDiagBorderStart + bordersizeIneq == locmzl);

         // add border part of diagonal
         for (int i = szDiagBorderStart, iKkt = borderstartIneq; iKkt < borderstartIneq + bordersizeIneq; ++i, ++iKkt) {
            const int idx = krowKkt[iKkt];
            assert(jcolKkt[idx] == iKkt);
            assert(i < locmzl);

            MKkt[idx] += zDiagLinkCons[i];
         }
      }
   }
}

void sLinsysRootAug::schur_complement_put_FT_and_GT_block(const DenseVector<double>& zDiagLinkCons) const {

   if (usePrecondDist) {
      schur_complement_put_FT_and_GT_dist(zDiagLinkCons);
   }
   else {
      schur_complement_put_FT_block();
      schur_complement_put_GT_block(zDiagLinkCons);
   }
}

/* Put At into either
 *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
 *   [ 0            0              0    0    0   ]
 *   [ 0            0              0    x    x   ]
 *   [ 0            0              0    0    x   ]
 * or
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *   [ 0   0    0    0    0    0   ]
 *   [ 0   0    0   Om0   0    0   ]
 *   [ 0   0    0    0    x    x   ]
 *   [ 0   0    0    0    0    x   ]
 */
void sLinsysRootAug::schur_complement_put_AT_block() const {
   assert(locnx >= 0);
   if (locmy <= 0)
      return;

   const SparseMatrix& AT = data->getLocalB().getTranspose(); /* yes, B */

   if (hasSparseKkt) {
      auto& kkt_sparse = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
      const int* krowKkt = kkt_sparse.krowM();
      double* MKkt = kkt_sparse.M();

      /* the structure for At has been pre-allocated in the schur complement */
      const double* MAt = AT.M();
      const int* krowAt = AT.krowM();

      const int* jcolCTDC = eliminate_c ? CTDC->jcolM() : nullptr;
      const int* krowCTDC = eliminate_c ? CTDC->krowM() : nullptr;

#ifndef NDEBUG
      const int* jcolAt = AT.jcolM();
      const int* jcolKkt = kkt_sparse.jcolM();
#endif

      const int n_0link_vars = data->getN0LinkVars();
      const int n_true_link_vars = locnx - n_0link_vars;

      /* Start position of sparse At block in the Schur complement. This depends on whether or not we eliminated C. */

      /* Add to the first block row. */
      for (int irow = 0; irow < n_true_link_vars; ++irow) {
         const int At_row_start = krowAt[irow];
         const int At_row_end = krowAt[irow + 1];

         /* Offset 'x'. */
         int At_offset = n_true_link_vars - irow;

         /* Offset CTDC */
         if (n_0link_vars > 0 && locmz > 0 && eliminate_c) {
            const int CTDC_row_start = krowCTDC[irow];
            const int CTDC_row_end = krowCTDC[irow + 1];

            const int nnz = get_nnz_row_sparse_starting_from_col(CTDC_row_start, CTDC_row_end, n_true_link_vars, jcolCTDC);
            At_offset += nnz;
         }

         const int At_block_start = krowKkt[irow] + At_offset;
         assert(At_block_start + (At_row_end - At_row_start) <= krowKkt[irow + 1]);

         for (int inz = At_row_start; inz < At_row_end; ++inz) {
            assert(jcolAt[inz] < locmy);
            assert(jcolKkt[At_block_start + (inz - At_row_start)] == (locnx + jcolAt[inz]));

            MKkt[At_block_start + (inz - At_row_start)] += MAt[inz];
         }
      }

      /* Add the second block row. */
      for (int irow = n_true_link_vars; irow < locnx; ++irow) {
         const int At_row_start = krowAt[irow];
         const int At_row_end = krowAt[irow + 1];
         int At_block_start = krowKkt[irow];

         if (locmz > 0 && eliminate_c) {
            const int CTDC_row_start = krowCTDC[irow];
            const int CTDC_row_end = krowCTDC[irow + 1];

            At_block_start += (CTDC_row_end - CTDC_row_start);
            if (!CTDC_has_diag[irow])
               ++At_block_start;
         }
         else
            At_block_start += 1;

         assert(At_block_start + (At_row_end - At_row_start) <= krowKkt[irow + 1]);

         for (int inz = At_row_start; inz < At_row_end; ++inz) {
            assert(jcolAt[inz] < locmy);
            assert(jcolKkt[At_block_start + (inz - At_row_start)] == (locnx + jcolAt[inz]));

            MKkt[At_block_start + (inz - At_row_start)] += MAt[inz];
         }
      }
   }
   else {
      auto& kkt_dense = dynamic_cast<DenseSymmetricMatrix&>(*kkt);
      kkt_dense.add_matrix_at(AT, 0, locnx);
   }
}

/* compute Schur rhs b0 - sum Bi^T Ki^-1 bi for all children */
void sLinsysRootAug::Lsolve(Vector<double>& x) {
   assert(!is_hierarchy_root);

   auto& b = dynamic_cast<DistributedVector<double>&>(x);
   assert(children.size() == b.children.size());

   auto& b0 = dynamic_cast<DenseVector<double>&>(*b.first);
   assert(!b.last);

   if (iAmDistrib && PIPS_MPIgetRank(mpiComm) > 0)
      b0.setToZero();

   // compute Bi^T Ki^-1 rhs_i and sum it up
   for (size_t it = 0; it < children.size(); it++) {
      children[it]->addLniziLinkCons(b0, *b.children[it], true);
   }
   if (iAmDistrib)
      PIPS_MPIsumArrayInPlace(b0.elements(), b0.length(), mpiComm);
}

/* does Schur Complement solve */
void sLinsysRootAug::Dsolve(Vector<double>& x) {
   /* Ki^-1 bi has already been computed in Lsolve */

   /* children have already computed Li^T\Di\Li\bi in Lsolve() */
   auto& b = dynamic_cast<DistributedVector<double>&>(x);
   auto& b0 = dynamic_cast<DenseVector<double>&>(*b.first);

   if (eliminate_c)
      solveReduced(b0);
   else
      solve(b0);
}

void sLinsysRootAug::Ltsolve(Vector<double>& x) {
   auto& b = dynamic_cast<DistributedVector<double>&>(x);
   auto& b0 = dynamic_cast<DenseVector<double>&>(*b.first);

   DenseVector<double>& z0 = b0; // just another name, for clarity

   for (size_t it = 0; it < children.size(); it++)
      children[it]->Ltsolve2(*b.children[it], z0, true);
}

/* gets called for computing the dense schur complement*/
void sLinsysRootAug::LsolveHierarchyBorder(
      DenseMatrix& result, BorderLinsys& Br, std::vector<BorderMod>& Br_mod_border, int begin_cols, int end_cols) {
   LsolveHierarchyBorder(result, Br, Br_mod_border, true, begin_cols, end_cols);
}

void sLinsysRootAug::LtsolveHierarchyBorder(AbstractMatrix& res, const DenseMatrix& X0, BorderLinsys& Bl, BorderLinsys& Br,
      std::vector<BorderMod>& br_mod_border, bool sym_res, bool sparse_res, int begin_cols, int end_cols) {
   if (Bl.isEmpty() || (Br.isEmpty() && br_mod_border.empty()))
      return;

   LtsolveHierarchyBorder(res, X0, Bl, Br, br_mod_border, sym_res, sparse_res, true, begin_cols, end_cols);
}

extern int gLackOfAccuracy;

void sLinsysRootAug::solve(DenseVector<double>& b_vec) {
   assert(locnx + locmy + locmz + locmyl + locmzl == b_vec.length());

   if (innerSCSolve == CorrectionType::NONE) {
      // Option 1. - solve with the factors
      solver->solveSynchronized(b_vec);
   }
   else if (innerSCSolve == CorrectionType::ITERATIVE_REFINEMENT) {
      // Option 2 - solve with the factors and perform iter. ref.
      solveWithIterRef(b_vec);
   }
   else {
      assert(innerSCSolve == CorrectionType::BICGSTAB);
      // Option 3 - use the factors as preconditioner and apply BiCGStab
      solveWithBiCGStab(b_vec);
   }
}

void sLinsysRootAug::solveReduced(DenseVector<double>& b_vec) {
   assert(locmyl >= 0 && locmzl >= 0);
   assert(locnx + locmy + locmz + locmyl + locmzl == b_vec.length());
   assert(locnx + locmy + locmyl + locmzl == reduced_rhs->length());

   ///////////////////////////////////////////////////////////////////////
   // LOCAL SOLVE WITH SCHUR COMPLEMENT and i-th rhs from buffer
   ///////////////////////////////////////////////////////////////////////
   const SparseMatrix& C = data->getLocalD();
   double* rhs_elems = reduced_rhs->elements();

   ///////////////////////////////////////////////////////////////////////
   // b = [b1; b2; b3; b4; b5] is a locnx + locmy + locmz + locmyl + locmz
   // vector; the new rhs should be
   //           r = [b1-C^T*((Diag + regularization)^{-1}*b3; b2; b4; b5]
   ///////////////////////////////////////////////////////////////////////
   double* b = b_vec.elements();

   // copy all elements from b into r except for the the residual values corresponding to z0 = b3
   // copy b1, b2
   std::copy(b, b + locnx + locmy, rhs_elems);
   // copy b4, b5
   std::copy(b + locnx + locmy + locmz, b + locnx + locmy + locmz + locmyl + locmzl, rhs_elems + locnx + locmy);

   DenseVector<double> rhs1(rhs_elems, locnx, true);
   const DenseVector<double> b3(b + locnx + locmy, locmz, true);

   ///////////////////////////////////////////////////////////////////////
   // compute r1 = b1 - C^T * (zDiag + regularization)^{-1} * b3
   ///////////////////////////////////////////////////////////////////////
   // if we have C part
   if (locmz > 0) {
      assert(dual_inequality_diagonal_regularized);
      assert(b3.length() == dual_inequality_diagonal_regularized->length());

      C.transpose_mult_div(1.0, rhs1, -1.0, b3, *dual_inequality_diagonal_regularized);
   }

   ///////////////////////////////////////////////////////////////////////
   // rhs_reduced now contains all components -> solve for it
   ///////////////////////////////////////////////////////////////////////

   if (innerSCSolve == CorrectionType::NONE) {
      // Option 1. - solve with the factors
      solver->solveSynchronized(*reduced_rhs);
   }
   else if (innerSCSolve == CorrectionType::ITERATIVE_REFINEMENT) {
      // Option 2 - solve with the factors and perform iter. ref.
      solveWithIterRef(*reduced_rhs);
   }
   else {
      assert(innerSCSolve == CorrectionType::BICGSTAB);
      // Option 3 - use the factors as preconditioner and apply BiCGStab
      solveWithBiCGStab(*reduced_rhs);
   }

   ///////////////////////////////////////////////////////////////////////
   // reduced_rhs is now the solution to the reduced system
   // the solution to the augmented system can now be computed as
   //      x = [rhs1; rhs2; (zDiag + regularization)^-1 * (b3 - C * r1); rhs3; rhs4]
   ///////////////////////////////////////////////////////////////////////

   // copy the solution components and calculate r3
   // copy rhs1 and rhs2
   std::copy(rhs_elems, rhs_elems + locnx + locmy, b);
   // compute x3
   if (locmz > 0) {
      DenseVector<double> b3(b + locnx + locmy, locmz, true);
      C.mult(1.0, b3, -1.0, rhs1);

      b3.componentDiv(*dual_inequality_diagonal_regularized);
   }

   // copy rhs3 and rhs4
   std::copy(rhs_elems + locnx + locmy, rhs_elems + locnx + locmy + locmyl + locmzl, b + locnx + locmy + locmz);
}

void sLinsysRootAug::solveBlocked(DenseMatrix& rhs_mat_transp, int rhs_start, int n_rhs) {
   assert(locmyl >= 0 && locmzl >= 0);
   assert(locnx + locmy + locmz + locmyl + locmzl == rhs_mat_transp.n_columns());

   if (innerSCSolve == CorrectionType::NONE)
      /* The right hand side matrix lies in storage row wise! */
      solver->solve(n_rhs, rhs_mat_transp.elements() + rhs_mat_transp.n_columns() * rhs_start, nullptr);
   else
      assert(false && "bicg and iterref not available for blocked solution");
}

void sLinsysRootAug::solveReducedBlocked(DenseMatrix& rhs_mat_transp, int rhs_start, int n_rhs) {
   const int length_rhs = rhs_mat_transp.n_columns();

   assert(locmyl >= 0 && locmzl >= 0);
   assert(locnx + locmy + locmz + locmyl + locmzl == length_rhs);

   const int length_reduced = locnx + locmy + locmyl + locmzl;
   if (reduced_rhss_blocked.size() <= static_cast<unsigned int>(n_rhs * length_reduced))
      reduced_rhss_blocked.resize(n_rhs * length_reduced);

   ///////////////////////////////////////////////////////////////////////
   // LOCAL SOLVE WITH SCHUR COMPLEMENT and set of buffer rhs
   ///////////////////////////////////////////////////////////////////////
   const SparseMatrix& C = data->getLocalD();

   #pragma omp parallel for schedule(dynamic, 1)
   for (int rhs_i = rhs_start; rhs_i < rhs_start + n_rhs; ++rhs_i) {
      assert(rhs_i < rhs_mat_transp.n_rows());

      double* rhs_reduced = reduced_rhss_blocked.data() + (rhs_i - rhs_start) * length_reduced;

      DenseVector<double> b_vec(rhs_mat_transp[rhs_i], length_rhs, true);

      double* b = b_vec.elements();

      ///////////////////////////////////////////////////////////////////////
      // b = [b1; b2; b3; b4; b5] is a locnx + locmy + locmz + locmyl + locmz vector
      // the new rhs should be
      //           r = [b1-C^T*(zDiag + regularization)^{-1}*b3; b2; b4; b5]
      ///////////////////////////////////////////////////////////////////////

      //copy all elements from b into r except for the the residual values corresponding to z0 = b3
      // copy b1, b2
      std::copy(b, b + locnx + locmy, rhs_reduced);

      // copy b4, b5
      std::copy(b + locnx + locmy + locmz, b + locnx + locmy + locmz + locmyl + locmzl, rhs_reduced + locnx + locmy);

      // rhs_reduced now : [ b1; b2; b4; b5 ]

      // alias to r1 part (no mem allocations)
      DenseVector<double> rhs1(rhs_reduced, locnx, true);
      DenseVector<double> b3(b + locnx + locmy, locmz, true);

      ///////////////////////////////////////////////////////////////////////
      // compute r1 = b1 - C^T * (zDiag + regularization)^{-1} * b3
      ///////////////////////////////////////////////////////////////////////
      // if we have C part
      if (locmz > 0) {
         assert(dual_inequality_diagonal_regularized);
         assert(b3.length() == dual_inequality_diagonal_regularized->length());
         b3.componentDiv(*dual_inequality_diagonal_regularized);
         C.transpose_mult(1.0, rhs1, -1.0, b3);
        C.transpose_mult_div(1.0, rhs1, -1.0, b3, *dual_inequality_diagonal_regularized);
      }
   }

   ///////////////////////////////////////////////////////////////////////
   // reduced_rhss_blocked now contains all reduced rhs -> solve for it
   ///////////////////////////////////////////////////////////////////////
   if (innerSCSolve == CorrectionType::NONE)
      solver->solve(n_rhs, reduced_rhss_blocked.data(), nullptr);
   else
      assert(false && "bicg and iterref not available for blocked solution");

   ///////////////////////////////////////////////////////////////////////
   // rhs_small is now the solution to the reduced system
   // the solution to the augmented system can now be computed as
   //      x = [rhs1; rhs2; (zDiag + regularization)^{-1} * (b3 - C * r1); rhs3; rhs4]
   ///////////////////////////////////////////////////////////////////////


   // copy the solution components and calculate r3
   // copy rhs1 and rhs2
   #pragma omp parallel for schedule(dynamic, 1)
   for (int rhs_i = rhs_start; rhs_i < rhs_start + n_rhs; ++rhs_i) {
      double* rhs_reduced = reduced_rhss_blocked.data() + (rhs_i - rhs_start) * length_reduced;

      DenseVector<double> b_vec(rhs_mat_transp[rhs_i], length_rhs, true);
      double* b = b_vec.elements();

      std::copy(rhs_reduced, rhs_reduced + locnx + locmy, b);
      // compute x3
      if (locmz > 0) {
         DenseVector<double> rhs1(rhs_reduced, locnx, true);
         DenseVector<double> b3(b + locnx + locmy, locmz, true);
         C.mult(1.0, b3, -1.0, rhs1);
         b3.componentDiv(*dual_inequality_diagonal_regularized);
      }

      // copy rhs3 and rhs4
      std::copy(rhs_reduced + locnx + locmy, rhs_reduced + locnx + locmy + locmyl + locmzl, b + locnx + locmy + locmz);
   }
}

/** Put either Ft or Gt into the upper triangular sparse KKT. The column indices of Ht are offset by nHtOffsetCols and we put columns
 * [startCol,..,endCol) of H (e.g. the row's of Ht). We are either adding FT and GT to
 *
 *   [ x      - C0T Om0^-1 C00    A0T  x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00  A00T F00T G00T ]
 * or
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *
 *
 * */
void sLinsysRootAug::addLinkConsBlock0Matrix(const SparseMatrix& Ht, int nHtOffsetCols, int nKktOffsetCols, int startCol, int endCol) const {
   assert(0 <= startCol && startCol <= endCol && 0 <= nKktOffsetCols && nKktOffsetCols <= startCol);

   if (startCol == endCol)
      return;

   const SparseMatrix& AT = data->getLocalB().getTranspose();
   const SparseMatrix& CT = data->getLocalD().getTranspose();
   const int* krowAT = AT.krowM();
   const int* krowCT = CT.krowM();
   const int* krowCTDC = eliminate_c ? CTDC->krowM() : nullptr;

   auto& kkts = dynamic_cast<SparseSymmetricMatrix&>(*kkt);

   int* const jcolKkt = kkts.jcolM();
   int* const krowKkt = kkts.krowM();
   double* const MKkt = kkts.M();
   const double* const MHt = Ht.M();
   const int* const krowHt = Ht.krowM();
   const int* const jcolHt = Ht.jcolM();
   const int n0Links = data->getN0LinkVars();
   const int n_true_link_vars = locnx - n0Links;

   /* Iterate all rows in Ht and put the specified column range. */
   for (int irow = 0; irow < locnx; ++irow) {
      /* We need to add F00T / G00T if we have a sparse row, else, we are adding to the dense x. */
      const bool sparseRow = (irow >= n_true_link_vars);

      /* We are looking for */

      // TODO : improve all this. Maybe we do want update maps???
      int pKkt = krowKkt[irow];
      assert(jcolKkt[pKkt] == irow);

      /* We are going to linearly search the row for the indices to add. We can always safely offset the first few entires. */
      /* Always offset AT. */
      pKkt += (krowAT[irow + 1] - krowAT[irow]);

      if (!sparseRow) {
         assert(irow <= n_true_link_vars);

         /* For dense rows, always offset the (1,1) 'x'. */
         pKkt += (n_true_link_vars - irow);
         /* Offset the amount specified for the top right 'x x' block. */
         pKkt += nKktOffsetCols;
      } else {
         if (eliminate_c) {
            /* Offset Q00 - C00T Om0^-1 C00T. */
            pKkt += (krowCTDC[irow + 1] - krowCTDC[irow]);
         }
         else {
            /** Always offset CT. */
            pKkt += (krowCT[irow + 1] - krowCT[irow]);

            /** Offset the diagonal. */
            if (sparseRow)
               ++pKkt;
         }
      }

      /* We should have not offset past the end of the row! */
      assert(pKkt <= krowKkt[irow + 1]);

      if (jcolKkt[pKkt] >= endCol) {
#ifndef NDEBUG
         // make sure that there is no entry of Ht in the given range
         int pHt;

         for (pHt = krowHt[irow]; pHt < krowHt[irow + 1]; pHt++) {
            const int colHt = jcolHt[pHt] + nHtOffsetCols;
            if (colHt >= startCol && colHt < endCol)
               break;
         }

         assert(pHt == krowHt[irow + 1]);
#endif
         continue;
      }

      bool hit = false;

      // get first in-range entry of Kkt
      for (; pKkt < krowKkt[irow + 1]; pKkt++) {
         const int colKkt = jcolKkt[pKkt];
         if (colKkt >= startCol && colKkt < endCol) {
            hit = true;
            break;
         }

         if (colKkt >= endCol)
            break;
      }

      // no entry of Kkt in range?
      if (!hit) {
         assert(startCol == endCol || sparseRow);
         continue;
      }

      assert(pKkt < krowKkt[irow + 1]);

      int pHt;
      int colHt = -1;
      hit = false;

      // get first in-range entry of Ht
      for (pHt = krowHt[irow]; pHt < krowHt[irow + 1]; pHt++) {
         colHt = jcolHt[pHt] + nHtOffsetCols;
         if (colHt >= startCol && colHt < endCol) {
            hit = true;
            break;
         }

         if (colHt >= endCol)
            break;
      }

      // no entry of Ht in range?
      if (!hit)
         continue;

      assert(colHt >= startCol && colHt < endCol);

      // add in-range entries of Ht to Kkt
      for (; pKkt < krowKkt[irow + 1]; pKkt++) {
         const int colKkt = jcolKkt[pKkt];

         if (colKkt >= endCol)
            break;

         if (colKkt == colHt) {
            assert(pHt < krowHt[irow + 1]);

            MKkt[pKkt] += MHt[pHt++];

            // end of Ht row reached?
            if (pHt == krowHt[irow + 1])
               break;

            colHt = jcolHt[pHt] + nHtOffsetCols;
         }
      }

      assert(pHt == krowHt[irow + 1] || jcolHt[pHt] + nHtOffsetCols >= endCol); // asserts that no entry of Ht has been missed
   }
}

// TODO : should be const
/** rxy = beta*rxy + alpha * SC * x */
void sLinsysRootAug::SCmult(double beta, DenseVector<double>& rxy, double alpha, DenseVector<double>& x) {
   assert(false && "TODO: implement regularization");
   //if (iAmDistrib) {
   //only one process subtracts [ (Q+Dx0+C'*Dz0*C)*xx + A'*xy + F'*xxl + G'*xyl ] from r
   //                           [  A*xx  + xReg*xy                              ]
   //                           [  F*xx                 yRegLink*xxl            ]
   //                           [  G*xx                           + Omega * xyl ]

   const int myRank = PIPS_MPIgetRank(mpiComm);
   const int mpiCommSize = PIPS_MPIgetSize(mpiComm);
   const bool iAmLastRank = (myRank == mpiCommSize - 1);
   assert(mpiCommSize >= 1);

   if (iAmLastRank) { // needs to be the last rank because only this rank is guaranteed to have CTDC
      assert(rxy.length() == locnx + locmy + locmyl + locmzl);

      //only this proc subtracts from rxy
      rxy.scalarMult(beta);
      const SparseSymmetricMatrix& Q = data->getLocalQ();
      Q.getStorage().mult(1.0, &rxy[0], alpha, &x[0]);

      if (locmz > 0) {
         CTDC->getStorage().multSym(1.0, &rxy[0], -alpha, &x[0]);
      }

      auto& xDiagv = dynamic_cast<DenseVector<double>&>(*xDiag);
      assert(xDiagv.length() == locnx);
      for (int i = 0; i < xDiagv.length(); i++)
         rxy[i] += alpha * xDiagv[i] * x[i];

      const SparseMatrix& A = data->getLocalB();
      A.getStorage().transMult(1.0, &rxy[0], alpha, &x[locnx]);
      A.getStorage().mult(1.0, &rxy[locnx], alpha, &x[0]);

      assert(locmyl >= 0 && locmzl >= 0);

      if (locmyl > 0) {
         const SparseMatrix& F = data->getLocalF();
         F.getStorage().transMult(1.0, &rxy[0], alpha, &x[locnx + locmy]);
         F.getStorage().mult(1.0, &rxy[locnx + locmy], alpha, &x[0]);
      }

      if (locmzl > 0) {
         const SparseMatrix& G = data->getLocalG();
         G.getStorage().transMult(1.0, &rxy[0], alpha, &x[locnx + locmy + locmyl]);
         G.getStorage().mult(1.0, &rxy[locnx + locmy + locmyl], alpha, &x[0]);

         auto& zDiagLinkConsv = dynamic_cast<DenseVector<double>&>(*zDiagLinkCons);
         assert(zDiagLinkConsv.length() == locmzl);
         const int shift = locnx + locmy + locmyl;
         for (int i = 0; i < zDiagLinkConsv.length(); i++)
            rxy[i + shift] += alpha * zDiagLinkConsv[i] * x[i + shift];
      }
   } else {
      //other processes set r to zero since they will get this portion from process 0
      rxy.setToZero();
   }

#ifdef TIMING
   double taux=MPI_Wtime();
#endif
   // now children add [0 A^T C^T ]*inv(KKT)*[0;A;C] x
   DenseVector<double> xx((locmyl || locmzl) ? (locnx + locmy + locmyl + locmzl) : locnx);
   xx.copyFromArray(x.elements());
   xx.scalarMult(-alpha);

   for (size_t it = 0; it < children.size(); it++) {
      children[it]->addTermToSchurResidual(rxy, xx);
   }

#ifdef TIMING
   tchild_total +=  (MPI_Wtime()-taux);
#endif
   //~done computing residual

#ifdef TIMING
   taux=MPI_Wtime();
#endif
   //all-reduce residual
   if (iAmDistrib) {
      PIPS_MPIsumArrayInPlace(rxy.elements(), locnx + locmy + locmyl + locmzl, mpiComm);
   }
#ifdef TIMING
   tcomm_total += (MPI_Wtime()-taux);
#endif

}


void sLinsysRootAug::solveWithIterRef(DenseVector<double>& r) {
   // assert(false && " TODO : not sure if working correctly...");
   DenseVector<double> r2(&r[locnx], locmy, true);
   DenseVector<double> r1(&r[0], locnx, true);

   //DenseVector<double> realRhs(&r[0], locnx+locmy);
#ifdef TIMING
   double taux=MPI_Wtime();
#endif

   double rhsNorm = r.two_norm(); //r== the initial rhs of the reduced system here

   int myRank;
   MPI_Comm_rank(mpiComm, &myRank);
   DenseVector<double> rxy(locnx + locmy);
   rxy.copyFrom(r);
   DenseVector<double> x(locnx + locmy);
   x.setToZero(); //solution
   DenseVector<double> dx(locnx + locmy);                //update from iter refinement
   DenseVector<double> x_prev(locnx + locmy);
   int refinSteps = 0;
   std::vector<double> histResid;
   int maxRefinSteps = (gLackOfAccuracy > 0 ? 9 : 8);
   do { //iterative refinement
#ifdef TIMING
      taux=MPI_Wtime();
#endif

      x_prev.copyFrom(x);
      //dx = Ainv * r
      dx.copyFrom(rxy);
      solver->Dsolve(dx);
      //update x
      x.add(1.0, dx);

#ifdef TIMING
      troot_total += (MPI_Wtime()-taux);
#endif

      if (gLackOfAccuracy < 0)
         break;
      if (refinSteps == maxRefinSteps)
         break;

      //////////////////////////////////////////////////////////////////////
      //iterative refinement
      //////////////////////////////////////////////////////////////////////
      //compute residual

      //if (iAmDistrib) {
      //only one process substracts [ (Q+Dx0+C'*Dz0*C)*xx + A'*xy ] from r
      //                            [  A*xx                       ]
      if (myRank == 0) {
         rxy.copyFrom(r);
         if (locmz > 0) {
            CTDC->getStorage().multSym(1.0, &rxy[0], 1.0, &x[0]);
         }
         const SparseSymmetricMatrix& Q = data->getLocalQ();
         Q.getStorage().mult(1.0, &rxy[0], -1.0, &x[0]);

         auto& xDiagv = dynamic_cast<DenseVector<double>&>(*xDiag);
         assert(xDiagv.length() == locnx);
         for (int i = 0; i < xDiagv.length(); i++)
            rxy[i] -= xDiagv[i] * x[i];

         const SparseMatrix& A = data->getLocalB();
         A.getStorage().transMult(1.0, &rxy[0], -1.0, &x[locnx]);
         A.getStorage().mult(1.0, &rxy[locnx], -1.0, &x[0]);
      } else {
         //other processes set r to zero since they will get this portion from process 0
         rxy.setToZero();
      }

#ifdef TIMING
      taux=MPI_Wtime();
#endif
      // now children add [0 A^T C^T ]*inv(KKT)*[0;A;C] x
      DenseVector<double> xx(&x[0], locnx, true);
      for (auto & it : children) {
         it->addTermToSchurResidual(rxy, xx);
      }
#ifdef TIMING
      tchild_total +=  (MPI_Wtime()-taux);
#endif
      //~done computing residual

#ifdef TIMING
      taux=MPI_Wtime();
#endif
      //all-reduce residual
      if (iAmDistrib) {
         dx.setToZero(); //we use dx as the recv buffer
         MPI_Allreduce(rxy.elements(), dx.elements(), locnx + locmy, MPI_DOUBLE, MPI_SUM, mpiComm);
         rxy.copyFrom(dx);
      }
#ifdef TIMING
      tcomm_total += (MPI_Wtime()-taux);
#endif

      double relResNorm = rxy.two_norm() / rhsNorm;

      if (relResNorm < 1.0e-10) {
         break;
      } else {
         double prevRelResNorm = 1.0e10;
         if (!histResid.empty())
            prevRelResNorm = histResid[histResid.size() - 1];

         //check for stop, divergence or slow convergence conditions
         if (relResNorm > prevRelResNorm) {
            // diverging; restore iteration
            if (myRank == 0) {
               std::cout << "1st stg - iter refinement diverges relResNorm=" << relResNorm << "  before was "
                         << prevRelResNorm << "\n";
               std::cout << "Restoring iterate.\n";
            }
            x.copyFrom(x_prev);
            break;
         } else {
            //check slow convergence for the last xxx iterates.
            // xxx is 1 for now
            //if(relResNorm>0.*prevRelResNorm) {

            //  if(myRank==0) {
            //    cout << "1st stg - iter refinement stuck relResNorm=" << relResNorm
            //	 << "  before was " << prevRelResNorm << endl;
            //    cout << "exiting refinement." << endl;
            //  }
            //  break;
            //
            //} else {
            //  //really nothing, continue
            //}
         }
         histResid.push_back(relResNorm);
         if (myRank == 0)
            std::cout << "1st stg - sol does NOT  have enough accuracy (" << relResNorm << ") after " << refinSteps
                      << " refinement steps\n";
      }
      refinSteps++;
   } while (refinSteps <= maxRefinSteps);

#ifdef TIMING
   taux = MPI_Wtime();
#endif

   r1.copyFrom(x);
   r2.copyFromArray(&x[locnx]);

#ifdef TIMING
   troot_total += (MPI_Wtime()-taux);
#endif
}

void sLinsysRootAug::solveWithBiCGStab(DenseVector<double>& b) {
   assert(false && "TODO: not sure if working correctly");
   int n = b.length();

   const int maxit = 75; //500
   const double tol = 1e-10, EPS = 1e-15; // EPS=2e-16

   int myRank;
   MPI_Comm_rank(mpiComm, &myRank);

   DenseVector<double> r(n);           //residual
   DenseVector<double> s(n);           //residual associated with half iterate
   DenseVector<double> rt(n);          //shadow residual
   DenseVector<double> xmin(n);        //minimal residual iterate
   DenseVector<double> x(n);           //iterate
   DenseVector<double> xhalf(n);       // half iterate of BiCG
   DenseVector<double> p(n), paux(n);
   DenseVector<double> v(n), t(n);
   int flag;
   double n2b;                  //norm of b
   double normr, normrmin;      //norm of the residual and norm of residual at min-resid iterate
   double normr_act;
   double tolb;                 //relative tolerance
   double rho, omega;
   double alpha = -1;
   int stag, maxmsteps, maxstagsteps, moresteps;
   //double imin;
   //maxit = n/2+1;

   //////////////////////////////////////////////////////////////////
   //  Problem Setup and initialization
   //////////////////////////////////////////////////////////////////

   n2b = b.two_norm();
   tolb = n2b * tol;

   tolb = std::max(tolb, EPS);

#ifdef TIMING
   double relres;
   double iter=0.0;
   if( myRank == 0 )
      std::cout << "initial norm of b " << n2b << "\n";
   double taux = MPI_Wtime();
#endif
   //initial guess
   x.copyFrom(b);

   solver->Dsolve(x);
   //initial residual
   r.copyFrom(b);

#ifdef TIMING
   troot_total += (MPI_Wtime()-taux);
   taux = MPI_Wtime();
#endif

   //applyA(1.0, r, -1.0, x);
   SCmult(1.0, r, -1.0, x);

#ifdef TIMING
   tchild_total +=  (MPI_Wtime()-taux);
#endif

   normr = r.two_norm();
   normr_act = normr;

   if (normr <= tolb) {
      //initial guess is good enough
      b.copyFrom(x);
      flag = 0;
      return;
   }

   if (myRank == 0)
      std::cout << "innerBICG starts: " << normr << " > " << tolb << "\n";

   rt.copyFrom(r); //Shadow residual
   auto* resvec = new double[2 * maxit + 1];
   resvec[0] = normr;
   normrmin = normr;
   rho = 1.0;
   omega = 1.0;
   stag = 0;
   maxmsteps = std::min(std::min(n / 50, 5), n - maxit);
   maxstagsteps = 3;
   moresteps = 0;

   //////////////////////////////////////////////////////////////////
   // loop over maxit iterations
   //////////////////////////////////////////////////////////////////
   int ii = 0;
   while (ii < maxit) {
      //cout << ii << " ";
      flag = -1;
      ///////////////////////////////
      // First half of the iterate
      ///////////////////////////////
      double rho1 = rho;
      double beta;
      rho = rt.dotProductWith(r);
      //printf("rho=%g\n", rho);
      if (0.0 == rho) {
         flag = 4;
         break;
      }

      if (ii == 0)
         p.copyFrom(r);
      else {
         beta = (rho / rho1) * (alpha / omega);
         if (beta == 0.0) {
            flag = 4;
            break;
         }

         //-------- p = r + beta*(p - omega*v) --------
         p.add(-omega, v);
         p.scale(beta);
         p.add(1.0, r);
      }

#ifdef TIMING
      taux = MPI_Wtime();
#endif
      //------ v = A*(M2inv*(M1inv*p)) and ph=M2inv*(M1inv*p)
      //first use v as temp storage
      //applyM1(0.0, v,    1.0, p);
      //applyM2(0.0, paux, 1.0, v);
      //applyA (0.0, v,    1.0, paux);
      paux.copyFrom(p);
      solver->solve(paux);

#ifdef TIMING
      troot_total += (MPI_Wtime()-taux);
#endif

      SCmult(0.0, v, 1.0, paux);

      DenseVector<double>& ph = paux;

      double rtv = rt.dotProductWith(v);
      if (rtv == 0.0) {
         flag = 4;
         break;
      }

      alpha = rho / rtv;
      if (fabs(alpha) * ph.two_norm() < EPS * x.two_norm())
         stag++;
      else
         stag = 0;

      // xhalf = x + alpha*ph and the associated residual
      xhalf.copyFrom(x);
      xhalf.add(alpha, ph);
      s.copyFrom(r);
      s.add(-alpha, v);
      normr = s.two_norm();
      normr_act = normr;
      resvec[2 * ii] = normr;

      //printf("iter %g normr=%g\n", ii+0.5, normr);
      //-------- check for convergence in the middle of the iterate.  --------
      if (normr <= tolb || stag >= maxstagsteps || moresteps) {
         s.copyFrom(b);
         //applyA(1.0, s, -1.0, xhalf); // s=b-Ax
         SCmult(1.0, s, -1.0, xhalf);
         normr_act = s.two_norm();

         if (normr <= tolb) {
            //converged
            x.copyFrom(xhalf);
            flag = 0;
#ifdef TIMING
            iter = 0.5+ii;
#endif
            break;
         } else {
            if (stag >= maxstagsteps && moresteps == 0) {
               stag = 0;
            }
            moresteps++;
            if (moresteps >= maxmsteps) {
               //method stagnated
               flag = 3;
               x.copyFrom(xhalf);
               break;
            }
         }
      }
      if (stag >= maxstagsteps) {
         flag = 3;
         break;
      } //stagnation

      //update quantities related to minimal norm iterate
      if (normr_act < normrmin) {
         xmin.copyFrom(xhalf);
         normrmin = normr_act;
         //imin=0.5+ii;
      }

#ifdef TIMING
      taux = MPI_Wtime();
#endif
      ///////////////////////////////
      // Second half of the iterate
      //////////////////////////////
      //applyM1(0.0, t,    1.0, s); //applyM1(s,     stemp);
      //applyM2(0.0, paux, 1.0, t); //applyM2(stemp, sh);
      //applyA (0.0, t,    1.0, paux); //applyA (sh, t);
      //kkt->mult(0.0,paux, 1.0,s);
      paux.copyFrom(s);
      solver->solve(paux);
#ifdef TIMING
      troot_total += (MPI_Wtime()-taux);
#endif

      SCmult(0.0, t, 1.0, paux);

      DenseVector<double>& sh = paux;
      double tt = t.dotProductWith(t);
      if (tt == 0.0) {
         flag = 4;
         break;
      }

      omega = t.dotProductWith(s);
      omega /= tt;

      if (fabs(omega) * sh.two_norm() < EPS * xhalf.two_norm())
         stag++;
      else
         stag = 0;

      x.copyFrom(xhalf);
      x.add(omega, sh); // x=xhalf+omega*sh
      r.copyFrom(s);
      r.add(-omega, t); // r=s-omega*t

      normr = r.two_norm();
      normr_act = normr;
      resvec[2 * ii + 1] = normr;

      //printf("stag=%d  maxstagsteps=%d moresteps=%d  normr=%g\n",
      //	   stag, maxstagsteps, moresteps, normr);

      //-------- check for convergence at the end of the iterate.  --------
      if (normr <= tolb || stag >= maxstagsteps || moresteps) {
         r.copyFrom(b);
         //applyA(1.0, r, -1.0, x); //r=b-Ax
         SCmult(1.0, r, -1.0, x);
         normr_act = r.two_norm();

         if (normr <= tolb) {
            flag = 0;
#ifdef TIMING
            iter = 1.0+ii;
#endif
            break;
         } else {
            if (stag >= maxstagsteps && moresteps == 0) {
               stag = 0;
            }
            moresteps++;
            if (moresteps >= maxmsteps) {
               //method stagnated
               flag = 3;
               break;
            }
         }
      } // end convergence check
      if (stag >= maxstagsteps) {
         flag = 3;
         break;
      } //stagnation

      //update quantities related to minimal norm iterate
      if (normr_act < normrmin) {
         xmin.copyFrom(x);
         normrmin = normr_act;
         //imin=1.5+ii;
      }
      //printf("iter %g normr=%g\n", ii+1.0, normr);
      ///////////////////////////////
      // Next iterate
      ///////////////////////////////
      ii++;

   }//end while

   if (ii >= maxit) {
#ifdef TIMING
      iter=ii;
#endif
      flag = 10;
   }

   if (flag == 0 || flag == -1) {
#ifdef TIMING
      relres = normr_act/n2b;
      if(myRank==0) {
        printf("INNER BiCGStab converged: normResid=%g relResid=%g iter=%g\n",
             normr_act, relres, iter);
      }
#endif
   } else {
      if (ii == maxit)
         flag = 10;//aaa
      //FAILURE -> return minimum resid-norm iterate
      r.copyFrom(b);
      //applyA(1.0, r, -1.0, xmin);
      SCmult(1.0, r, -1.0, xmin);

      normr = r.two_norm();
      if (normr >= normr_act) {
         x.copyFrom(xmin);
         //iter=imin;
#ifdef TIMING
         relres=normr/n2b;
#endif
      } else {
#ifdef TIMING
         iter=1.0+ii;
         relres = normr/n2b;
#endif
      }

#ifdef TIMING
      if(myRank==0) {
        printf("INNERBiCGStab did not NOT converged after %g[%d] iterations.\n", iter,ii);
        printf("\t - Error code %d\n\t - Act res=%g\n\t - Rel res=%g %g\n\n",
          flag, normr, relres, normrmin);
      }
#endif
   }

   if (myRank == 0)
      std::cout << "innerBICG: " << "ii=" << ii << " flag=" << flag << " normr=" << normr << " normr_act=" << normr_act
                << " tolb=" << tolb << "\n";

   b.copyFrom(x);
   delete[] resvec;
}

template <bool if_neg>
void sLinsysRootAug::schur_complement_dense_add_CTDC() {
   auto& kktd = dynamic_cast<DenseSymmetricMatrix&>(*kkt);
   double** const dKkt = kktd.Mat();

   const int* krow_CTDC = CTDC->krowM();
   const int* jcol_CTDC = CTDC->jcolM();
   const double* M_CTDC = CTDC->M();

   for (int irow = 0; irow < locnx; ++irow) {
      for (int inz = krow_CTDC[irow]; inz < krow_CTDC[irow + 1]; ++inz) {
         const int jcol = jcol_CTDC[inz];

         /* We are building the upper triangular part of the SC. */
         assert(irow <= jcol);
         if (if_neg)
            dKkt[irow][jcol] -= M_CTDC[inz];
         else
            dKkt[irow][jcol] += M_CTDC[inz];
      }
   }
}

/* CTDC is added the the leading 2x2 submatrix of
 *
 *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
 *   [ 0            0              0    0    0   ]
 *   [ 0            0              0    x    x   ]
 *   [ 0            0              0    0    x   ]
 */
template <bool if_neg>
void sLinsysRootAug::schur_complement_sparse_add_CTDC() {
   auto& kkts = dynamic_cast<SparseSymmetricMatrix&>(*kkt);
#ifndef NDEBUG
   int* const jcolKkt = kkts.jcolM();
#endif
   int* const krowKkt = kkts.krowM();
   double* const MKkt = kkts.M();

   const int* krow_CTDC = CTDC->krowM();
   const int* jcol_CTDC = CTDC->jcolM();
   const double* M_CTDC = CTDC->M();

   const int n_0link_vars = data->getN0LinkVars();
   const int n_true_link_vars = locnx - n_0link_vars;

   /* Iterate each row of CTDC and add it to the leading 2x2 matrix. CTDC is upper triangular. Within
    *  [ x      - C0T Om0^-1 C00   ]
    *  [ 0  Q00 - C00T Om0^-1 C00T ]
    * x is dense so the first locnx - n_0link_vars variables can be added densely.
   */
   for (int irow = 0; irow < n_true_link_vars; ++irow) {
      int dense_offset = 0;
      const int row_start_CTDC = krow_CTDC[irow];
      const int row_end_CTDC = krow_CTDC[irow + 1];
      const int row_start_SC = krowKkt[irow];

      for (int inz = row_start_CTDC; inz < row_end_CTDC; ++inz) {
         const int jcol = jcol_CTDC[inz];

         assert(irow <= jcol);
         assert(jcol < locnx);

         if (jcol < n_true_link_vars) {
            /* All variables up to n_true_link_vars can be added simply by position. */
            const int pos = row_start_SC + jcol - irow;
            assert(jcolKkt[pos] == jcol);

            if (if_neg)
               MKkt[pos] -= M_CTDC[inz];
            else
               MKkt[pos] += M_CTDC[inz];
            ++dense_offset;
         }
         else {
            /* Adding to -C0T Om0^-1 C00. We counted in dense_offset how many CTDC entries lie within the 'x' matrix part. */
            const int row_pos = inz - row_start_CTDC;
            const int pos = row_start_SC + (n_true_link_vars - irow) + (row_pos - dense_offset);

            assert(row_pos - dense_offset >= 0);
            assert(jcolKkt[pos] == jcol);

            if (if_neg)
               MKkt[pos] -= M_CTDC[inz];
            else
               MKkt[pos] += M_CTDC[inz];
         }
      }
   }

   /* Now, add the upper triangular part of the (2, 2) submatrix. Note that CTDC does not necessarily contain the diagonal entry, so we add an offset
    * depending on whether or not CTDC does contain the diagonal. */
   for (int irow = n_true_link_vars; irow < locnx; ++irow) {
      const int row_start_CTDC = krow_CTDC[irow];
      const int row_start_SC = krowKkt[irow];

      /* Now, iterate the row and add it to the Schur complement. */
      for (int inz = row_start_CTDC; inz < krow_CTDC[irow + 1]; ++inz) {
         int pos = row_start_SC + (inz - row_start_CTDC);
         if (!CTDC_has_diag[irow])
            ++pos;

         assert(jcolKkt[pos] == jcol_CTDC[inz]);

         if (if_neg)
            MKkt[pos] -= M_CTDC[inz];
         else
            MKkt[pos] += M_CTDC[inz];
      }
   }
}

void sLinsysRootAug::schur_complement_compute_CTDC_and_add(const DenseVector<double>& diagonal) {
   assert(diagonal.all_of([](auto& v) { return v <= 0.0; }));
   assert(CTDC != nullptr);
   assert(CTDC->size() == locnx);

   /* CTDC is empty. */
   if (locmz == 0)
      return;

   const SparseMatrix& C = data->getLocalD();
   C.compute_values_ATDA<true>(diagonal, *CTDC);

   /* Add -CTDC to leading 2x2 SC matrix. */
   if (hasSparseKkt) {
      schur_complement_sparse_add_CTDC<true>();
   }
   else {
      schur_complement_dense_add_CTDC<true>();
   }
}

void sLinsysRootAug::clear_CTDC_from_schur_complement() {
   assert(CTDC != nullptr);
   assert(CTDC->size() == locnx);

   /* Add (so cancel) CTDC to leading SC 2x2 matrix. */
   if (hasSparseKkt) {
      schur_complement_sparse_add_CTDC<false>();
   } else {
      schur_complement_dense_add_CTDC<false>();
   }
}

//   * Br0 = [  0  A00T F0CT G0CT ]
//   *       [[A0]   0   0    0   ]
//   *       [  C    0   0    0   ]
//   *       [ F0V   0   0    0   ]
//   *       [ G0V   0   0    0   ]
void sLinsysRootAug::addBorderX0ToRhs(DistributedVector<double>& rhs, const DenseVector<double>& x0,
   BorderLinsys& border) {
   assert(rhs.children.size() == children.size());
   assert(border.A.children.size() == children.size());

   for (size_t i = 0; i < children.size(); ++i) {
      BorderLinsys child_border = getChild(border, i);
      if (child_border.isEmpty())
         continue;

      children[i]->addBorderX0ToRhs(*rhs.children[i], x0, child_border);
   }

   /* add schur complement part */
   assert(border.A.first);
   assert(border.C.first);

   const auto* A0_border = distributed_tree->was_A0_moved_to_border() ? nullptr : dynamic_cast<const SparseMatrix*>(border.A.first.get());
   long long mA0 = A0_border ? A0_border->n_rows() : 0;

   const auto* A00_border = distributed_tree->was_A0_moved_to_border() ? &data->getLocalB() : nullptr;
   long long mA00 = A00_border ? A00_border->n_rows() : 0;

   auto& C0_border = dynamic_cast<SparseMatrix&>(*border.C.first);
   const auto mC0 = C0_border.n_rows();

   assert(border.F.first);
   assert(border.A.last);

   auto& F0vec_border = dynamic_cast<SparseMatrix&>(*border.A.last);
   auto& G0vec_border = dynamic_cast<SparseMatrix&>(*border.C.last);
   const auto [mF0V, nF0V] = F0vec_border.n_rows_columns();

   auto& F0cons_border = dynamic_cast<SparseMatrix&>(*border.F.first);
   auto& G0cons_border = dynamic_cast<SparseMatrix&>(*border.G.first);
   const auto[mF0C, nF0C] = F0cons_border.n_rows_columns();

#ifndef NDEBUG
   assert(border.C.last);
   assert(border.G.first);

   assert(rhs.first);
   assert(rhs.first->length() == nF0C + mA0 + mC0 + mF0V + G0vec_border.n_rows());
   assert(x0.length() == nF0V + mA00 + mF0C + G0cons_border.n_rows());
#endif

   auto& rhs0 = dynamic_cast<DenseVector<double>&>(*rhs.first);

   double* rhs01 = &rhs0[0];
   double* rhs02 = &rhs0[nF0C];
   double* rhs03 = &rhs0[nF0C + mA0];
   double* rhs04 = &rhs0[nF0C + mA0 + mC0];
   double* rhs05 = &rhs0[nF0C + mA0 + mC0 + mF0V];

   const double* x01 = &x0[0];
   const double* x02 = &x0[nF0V];
   const double* x03 = &x0[nF0V + mA00];
   const double* x04 = &x0[nF0V + mA00 + mF0C];

   if (A0_border)
      A0_border->getStorage().mult(1.0, rhs02, -1.0, x01);
   C0_border.getStorage().mult(1.0, rhs03, -1.0, x01);
   F0vec_border.getStorage().mult(1.0, rhs04, -1.0, x01);
   G0vec_border.getStorage().mult(1.0, rhs05, -1.0, x01);

   if (A00_border)
      A00_border->getStorage().transMult(1.0, rhs01, -1.0, x02);
   F0cons_border.getStorage().transMult(1.0, rhs01, -1.0, x03);
   G0cons_border.getStorage().transMult(1.0, rhs01, -1.0, x04);
}

void sLinsysRootAug::addBorderTimesRhsToB0(DistributedVector<double>& rhs, DenseVector<double>& b0,
   BorderLinsys& border) {
   assert(rhs.children.size() == children.size());
   assert(border.A.children.size() == children.size());

   for (size_t i = 0; i < children.size(); ++i) {
      BorderLinsys child_border = getChild(border, i);
      if (child_border.isEmpty())
         continue;

      children[i]->addBorderTimesRhsToB0(*rhs.children[i], b0, child_border);
   }

   /* add schur complement part */
   if (PIPS_MPIgetSize(mpiComm) == 0 || PIPS_MPIgetRank(mpiComm) == 0) {
      assert(border.A.first);
      assert(border.C.first);

      const auto* A0_border = distributed_tree->was_A0_moved_to_border() ? nullptr : dynamic_cast<const SparseMatrix*>(border.A.first.get());
      long long mA0 = A0_border ? A0_border->n_rows() : 0;

      const auto* A00_border = distributed_tree->was_A0_moved_to_border() ? &data->getLocalB() : nullptr;
      long long mA00 = A00_border ? A00_border->n_rows() : 0;

      auto& C0_border = dynamic_cast<SparseMatrix&>(*border.C.first);
      const auto mC0 = C0_border.n_rows();

      assert(border.F.first);
      assert(border.A.last);
      auto& F0vec_border = dynamic_cast<SparseMatrix&>(*border.A.last);
      const auto [mF0V, nF0V] = F0vec_border.n_rows_columns();
      auto& F0cons_border = dynamic_cast<SparseMatrix&>(*border.F.first);
      const auto [mF0C, nF0C]  = F0cons_border.n_rows_columns();

      assert(border.C.last);
      assert(border.G.first);
      auto& G0vec_border = dynamic_cast<SparseMatrix&>(*border.C.last);
      const auto mG0V = G0vec_border.n_rows();
      auto& G0cons_border = dynamic_cast<SparseMatrix&>(*border.G.first);
      const auto mG0C = G0cons_border.n_rows();

      assert(rhs.first);
      assert(rhs.first->length() == nF0C + mA0 + mC0 + mF0V + mG0V);
      assert(b0.length() == nF0V + mA00 + mF0C + mG0C);

      auto& zi = dynamic_cast<DenseVector<double>&>(*rhs.first);

      DenseVector<double> zi1(&zi[0], nF0C, true);
      DenseVector<double> zi2(&zi[nF0C], mA0, true);
      DenseVector<double> zi3(&zi[nF0C + mA0], mC0, true);
      DenseVector<double> zi4(&zi[nF0C + mA0 + mC0], mF0V, true);
      DenseVector<double> zi5(&zi[nF0C + mA0 + mC0 + mF0V], mG0V, true);

      DenseVector<double> b1(&b0[0], nF0V, true);
      DenseVector<double> b2(&b0[nF0V], mA00, true);
      DenseVector<double> b3(&b0[nF0V + mA00], mF0C, true);
      DenseVector<double> b4(&b0[nF0V + mA00 + mF0C], mG0C, true);

      if (A0_border)
         A0_border->transpose_mult(1.0, b1, -1.0, zi2);
      C0_border.transpose_mult(1.0, b1, -1.0, zi3);
      F0vec_border.transpose_mult(1.0, b1, -1.0, zi4);
      G0vec_border.transpose_mult(1.0, b1, -1.0, zi5);

      if (A00_border)
         A00_border->mult(1.0, b2, -1.0, zi1);
      F0cons_border.mult(1.0, b3, -1.0, zi1);
      G0cons_border.mult(1.0, b4, -1.0, zi1);
   }
}

void sLinsysRootAug::add_regularization_local_kkt(double primal_regularization, double dual_equality_regularization,
   double dual_inequality_regularization) {
   assert(apply_regularization);
   assert(primal_regularization_diagonal);

   assert(dynamic_cast<const DistributedVector<double>*>(this->primal_regularization_diagonal.get()));
   assert(dynamic_cast<const DistributedVector<double>*>(this->dual_equality_regularization_diagonal.get()));
   assert(dynamic_cast<const DistributedVector<double>*>(this->dual_inequality_regularization_diagonal.get()));

   assert(primal_regularization >= 0);
   assert(dual_inequality_regularization >= 0);
   assert(dual_equality_regularization >= 0);

   if (pipsipmpp_options::get_bool_parameter("REGULARIZATION_VERBOSE") && PIPS_MPIgetRank(mpiComm) == 0) {
      std::cout << "regularizing with root " << primal_regularization << " " << dual_equality_regularization << " "
                << dual_inequality_regularization << "\n";
   }

   /* primal diagonal */
   if (locnx > 0) {
      const auto& primal_regularization_vec = dynamic_cast<DistributedVector<double>&>(*this->primal_regularization_diagonal).first;
      assert(primal_regularization_vec);

      primal_regularization_vec->add_constant(primal_regularization);
      kkt->diagonal_add_constant_from(0, locnx, primal_regularization);
   }

   /* C^T reg^-1 C block */
   if (locmz > 0 && eliminate_c) {
      const auto& dual_inequality_regularization_vec = dynamic_cast<DistributedVector<double>&>(*this->dual_inequality_regularization_diagonal).first;
      assert(dual_inequality_regularization_vec);
      dual_inequality_regularization_vec->add_constant(-dual_inequality_regularization);

      assert(zDiag);
      assert(dual_inequality_diagonal_regularized);

      assert(std::all_of(dynamic_cast<const DenseVector<double>&>(*zDiag).elements(),
         dynamic_cast<const DenseVector<double>&>(*zDiag).elements(), [](const double& d) {
            return d <= 0;
         }));

      dual_inequality_diagonal_regularized->add_constant(-dual_inequality_regularization);

      clear_CTDC_from_schur_complement();
      schur_complement_compute_CTDC_and_add(*dual_inequality_diagonal_regularized);
   }

   if (locmy > 0) {
      const auto& dual_equality_regularization_vec = dynamic_cast<DistributedVector<double>&>(*this->dual_equality_regularization_diagonal).first;
      assert(dual_equality_regularization_vec);

      dual_equality_regularization_vec->add_constant(-dual_equality_regularization);
      kkt->diagonal_add_constant_from(locnx, locmy, -dual_equality_regularization);
   }

   if (locmz > 0 && !eliminate_c) {
      assert(dual_inequality_diagonal_regularized == nullptr);

      const auto& dual_inequality_regularization_vec = dynamic_cast<DistributedVector<double>&>(*this->dual_inequality_regularization_diagonal).first;
      assert(dual_inequality_regularization_vec);

      dual_inequality_regularization_vec->add_constant(-dual_inequality_regularization);
      kkt->diagonal_add_constant_from(locnx + locmy, locmz, -dual_inequality_regularization);
   }

   if (locmyl > 0) {
      const auto& dual_equality_regularization_link_cons = dynamic_cast<DistributedVector<double>&>(*this->dual_equality_regularization_diagonal).last;
      const int offset = eliminate_c ? locnx + locmy : locnx + locmy + locmz;
      assert(dual_equality_regularization_link_cons);

      dual_equality_regularization_link_cons->add_constant(-dual_equality_regularization);
      kkt->diagonal_add_constant_from(offset, locmyl, -dual_equality_regularization);
   }

   if (locmzl > 0) {
      const auto& dual_inequality_regularization_link_cons = dynamic_cast<DistributedVector<double>&>(*this->dual_inequality_regularization_diagonal).last;
      const int offset = eliminate_c ? locnx + locmy + locmyl : locnx + locmy + locmz + locmyl;

      assert(dual_inequality_regularization_link_cons);

      dual_inequality_regularization_link_cons->add_constant(-dual_inequality_regularization);
      kkt->diagonal_add_constant_from(offset, locmzl, -dual_inequality_regularization);
   }
}

void sLinsysRootAug::put_dual_inequalites_diagonal() {
   DistributedRootLinearSystem::put_dual_inequalites_diagonal();

   if (locmz == 0)
      return;

   if (eliminate_c) {
      if (!dual_inequality_diagonal_regularized) {
         dual_inequality_diagonal_regularized.reset(dynamic_cast<DenseVector<double>*>(zDiag->clone_full()));
      }
      else {
         dual_inequality_diagonal_regularized->copyFrom(*zDiag);
      }
   }
}

void sLinsysRootAug::DsolveHierarchyBorder(DenseMatrix& rhs_mat_transp, int n_cols) {
   /* b holds all rhs in transposed form - C part from schur complement is already missing in b */
   const int my_rank = PIPS_MPIgetRank(mpiComm);

   const auto[m, n] = rhs_mat_transp.n_rows_columns();
#ifndef NDEBUG
   assert(locmyl >= 0 && locmzl >= 0);

   assert(n_cols <= m);
   assert(locnx + locmy + locmz + locmyl + locmzl == n);
#endif

   /*
    * for every right hand side one of the processes now does the SC solve operation and puts it at the corresponding
    * position in b
    * Every process has to do n_rhs / n_procs right hand sides while the first few might have to solve with one additional one
    */
   const int size = PIPS_MPIgetSize(mpiComm);
   const int n_blockrhs = static_cast<int>(n_cols / size);
   const int leftover = n_cols % size;

   const int n_rhs = (my_rank < leftover) ? n_blockrhs + 1 : n_blockrhs;
   const int rhs_start =
      my_rank < leftover ? (n_blockrhs + 1) * my_rank : (n_blockrhs + 1) * leftover + (my_rank - leftover) * n_blockrhs;

   assert(rhs_start <= n_cols);
   assert(rhs_start + n_rhs <= n_cols);

   /* Apparently, some OpenMP versions cannot capture the auto[m, n] but instead need a conversion. */
   const int n_int = n;
   // set rhs contributed by other procs to zero
#pragma omp parallel for schedule(dynamic, 1)
   for (int rhs_i = 0; rhs_i < n_cols; ++rhs_i) {
      if (rhs_start <= rhs_i && rhs_i < rhs_start + n_rhs)
         continue;
      DenseVector<double> b(rhs_mat_transp[rhs_i], n_int, true);
      b.setToZero();
   }

   if (eliminate_c)
      solveReducedBlocked(rhs_mat_transp, rhs_start, n_rhs);
   else
      solveBlocked(rhs_mat_transp, rhs_start, n_rhs);

   if (iAmDistrib) {
      // TODO only allreduce relevant part
      // TODO is allreduce even worth it here? Every proc could also compute all its rhs - add if n_rhs big
      submatrix_allreduce_full(rhs_mat_transp, 0, 0, m, n, mpiComm);
   }
}

void sLinsysRootAug::addBlTKiInvBrToRes(AbstractMatrix& result, BorderLinsys& Bl, BorderLinsys& Br,
   std::vector<BorderMod>& Br_mod_border, bool sym_res,
   bool sparse_res) {
   assert(!is_hierarchy_root);

   if (Bl.isEmpty() || (Br.isEmpty() && Br_mod_border.empty()))
      return;

   const int m_result = result.n_rows();

   assert(m_result > 0);
   assert(blocksize_hierarchical > 0);

   // buffer b0 for blockwise computation of Br0 - SUM_i  Bi_{inner}^T Ki^{-1} ( Bri - sum_j Bmodij Xij ), stored in transposed form (for quick access of cols in solve)
   // dense since we have no clue about any structure in the system and Xij are dense
   const int n_buffer = locnx + locmy + locmz + locmyl + locmzl;
   const int m_buffer = allocateAndZeroBlockedComputationsBuffer(m_result, n_buffer);

   const int n_chunks = std::ceil(static_cast<double>(m_result) / m_buffer);

   assert(n_chunks > 0);
   if (!sc_compute_blockwise_hierarchical) {
      assert(n_chunks == 1);
      assert(m_buffer == m_result);
   }

  for (int i = 0; i < n_chunks; ++i) {
      const int begin_chunk = i * m_buffer;
      const int end_chunk = std::min(m_result, (i + 1) * m_buffer);

      assert(end_chunk - begin_chunk <= m_buffer);
      addBlTKiInvBrToResBlockwise(result, Bl, Br, Br_mod_border, sym_res, sparse_res, *buffer_blocked_hierarchical,
         begin_chunk, end_chunk);
   }
}

//TODO: determine start and end of the two-links (exclusively on first and last process);
//TODO: probably separate method for two-links?

/* if Bl^T is a two link border this needs to be done for at most the first and the last child of this communicator (all the other children are guaranteed 0) */
/* compute res += [ Bl^T Ki^-1 (Br - sum_j Bmodj Xj) ]^T = (Br^T - SUM_j Xj^T Bmodj^T) Ki^-1 Bl */
void sLinsysRootAug::addBlTKiInvBrToResBlockwise(AbstractMatrix& result, BorderLinsys& Bl, BorderLinsys& Br,
   std::vector<BorderMod>& Br_mod_border,
   bool sym_res, bool sparse_res, DenseMatrix& buffer_b0, int begin_cols, int end_cols) {
   /* only called on sLinsysRootBordered and sLinsysRootAugHierInner */
   buffer_b0.putZeros();

   /* buffer_b0 is in transposed for so that we can access its cols (or rows in the storage) quickly in Dsolve */
   assert(!is_hierarchy_root);
   assert(0 <= begin_cols && begin_cols <= end_cols);
   assert(buffer_b0.n_columns() == kkt->size() || buffer_b0.n_columns() == kkt->size() + locmz);
   assert(buffer_b0.n_rows() >= end_cols - begin_cols);

   if (Bl.is_twolink_border) {
      assert(!Bl.has_RAC && !Bl.use_local_RAC);
   }

   if (Br.is_twolink_border) {
      assert(!Br.has_RAC && !Br.use_local_RAC);
   }

   /* compute Schur Complement right hand sides SUM_i Bi_{inner} Ki^-1 ( Bri - sum_j Bmodij Xij )
    * (keep in mind that in Bi_{this} and the SC we projected C0 Omega0 out) */
   // buffer_b0 = - [ SUM_i Bi_{inner}^T Ki^{-1} (Bri - SUM_j Bmodij Xij) ]^T = SUM_i (Bri^T - SUM_j Xij^T Bmodij^T) Ki^{-1} Bi_{inner}
   LsolveHierarchyBorder(buffer_b0, Br, Br_mod_border, begin_cols, end_cols);

   // buffer_b0 = (Br0 - sum_j Bmod0J X0j ) - buffer_b0 = Br0 - sum_j Bmod0J X0j - SUM_i Bi_{inner}^T Ki^{-1} ( Bri - sum_j Bmodij Xij )}
   finalizeZ0Hierarchical(buffer_b0, Br, Br_mod_border, begin_cols, end_cols);

   // solve with Schur Complement for B0_{outer} - SUM_i Bi_{inner}^T Ki^{-1} ( Bri - sum_j Bmodij Xij ) (stored in transposed form!)
   // buffer_b0 = SC_{inner}^-1 buffer_b0 = X0
   DsolveHierarchyBorder(buffer_b0, end_cols - begin_cols);

   // compute result += -SUM_i Bli^T Ki^{-1} ( ( Bri - sum_j Bmodij Xij )  - Bi_{inner} X0 ) += -SUM_i Bli^T Xi
   LtsolveHierarchyBorder(result, buffer_b0, Bl, Br, Br_mod_border, sym_res, sparse_res, begin_cols, end_cols);

   // compute result += Bl0^T X0
   if (PIPS_MPIgetRank(mpiComm) == 0)
      finalize_inner_schur_complement_contribution(result, buffer_b0, Bl, sym_res, sparse_res, begin_cols, end_cols);
}
