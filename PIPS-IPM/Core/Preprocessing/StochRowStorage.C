/*
 * StochRowStorage.C
 *
 *  Created on: 12.12.2019
 *      Author: Nils-Christian Kempke
 */

#include "StochRowStorage.h"
#include "DistributedMatrixUtilities.h"

StochRowStorage::StochRowStorage(const DistributedMatrix& system_matrix)
    : row_storage{dynamic_cast<DistributedMatrix*>(system_matrix.cloneEmptyRows(true).release())} {
}

int StochRowStorage::storeRow(const ROW_INDEX& row, const DistributedMatrix& matrix_row) {
   const int stored_row_index = row_storage->append_row(matrix_row, row.node(), row.index(), row.is_linking_row());
   return stored_row_index;
}

/* TODO : it would probably be nice to have something like a DistributedVector<double>View that one can create at this point and then use like a
 * normal StochVec.. */
/** y = beta * y + alpha * stored */
/** if y_linking is defined the result of beta * y + alpha * stored for linking variables will be put there */
void StochRowStorage::axpyAtRow(double beta, DistributedVector<double>* y, DenseVector<double>* y_linking, double alpha, const ROW_INDEX& row) const {
   assert(y);
   if (!PIPSisEQ(beta, 1.0)) {
      y->scale(beta);
      if (y_linking)
         y_linking->scale(beta);
   }

   row_storage->axpyWithRowAt(alpha, y, y_linking, row.node(), row.index(), row.is_linking_row());
}

void StochRowStorage::axpyAtRowPosNeg(double beta, DistributedVector<double>* y_pos, DenseVector<double>* y_link_pos,
      DistributedVector<double>* y_neg, DenseVector<double>* y_link_neg, double alpha, const ROW_INDEX& row) const {
   assert((y_link_pos && y_link_neg) || (!y_link_pos && !y_link_neg));

   if (!PIPSisEQ(beta, 1.0)) {
      y_pos->scale(beta);
      y_neg->scale(beta);

      if (y_link_pos) {
         y_link_pos->scale(beta);
         y_link_neg->scale(beta);
      }
   }

   row_storage->axpyWithRowAtPosNeg(alpha, y_pos, y_link_pos, y_neg, y_link_neg, row.node(), row.index(), row.is_linking_row());
}

double StochRowStorage::multRowTimesVec(const ROW_INDEX& row, const DistributedVector<double>& vec) const {
   double res{0.0};

   if (row.is_linking_row()) {
      assert(PIPS_MPIisValueEqual(row.node()));

      if (PIPS_MPIgetRank() == 0)
         res = row_storage->localRowTimesVec(vec, row.node(), row.index(), row.is_linking_row());
      else
         res = multLinkingRowTimesVecWithoutBl0(row.index(), vec);
      /* this might get very expensive if there is many redundant linking rows */
      PIPS_MPIgetSumInPlace(res);
   }
   else
      res = row_storage->localRowTimesVec(vec, row.node(), row.index(), row.is_linking_row());

   return res;
}

double StochRowStorage::multLinkingRowTimesVecWithoutBl0(int row, const DistributedVector<double>& vec) const {
   const double res_full = row_storage->localRowTimesVec(vec, -1, row, true);
   const double res_bl0 =
         dynamic_cast<const SparseMatrix&>(*row_storage->Blmat).localRowTimesVec(dynamic_cast<const DenseVector<double>&>(*vec.first), row);

   return res_full - res_bl0;
}

double StochRowStorage::getRowCoefficientAtColumn(const ROW_INDEX& row, const COL_INDEX& col) const {

   const auto& block = BLOCK_INDEX::get_block_index_from_row_col(row, col);
   const SparseStorageDynamic& mat = getSparseGenMatrixFromStochMat(*row_storage, block.node(), block.block_type())->getStorageDynamic();

   const int64_t row_start = mat.getRowPtr(row.index()).start;
   const int64_t row_end = mat.getRowPtr(row.index()).end;

   for (int64_t i = row_start; i < row_end; ++i) {
      if (mat.get_idx(i) == col.index())
         return mat.get_coef(i);
   }
   return 0.0;
}

/** For the row a and each non-zero entry i, compute the maximum of the conditional ratio
 *   ratio_i = {vec_pos_i / |a_i|    a_i > 0
 *             {vec_neg_i / |a_i|    a_i < 0
 *
 * If this is a linking row, all processes need to call this function at the same time. */
double StochRowStorage::max_row_ratio(
      const ROW_INDEX& row, const DistributedVector<double>& vec_pos, const DistributedVector<double>& vec_neg) const {
   assert(!row.is_empty());
   /* Linking row computations required MPI communication and need to be done a the same time. */
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.node()));

   double ratio = row_storage->max_row_ratio(row.node(), row.index(), row.is_linking_row(), vec_pos, vec_neg);

   if (row.is_linking_row())
      PIPS_MPIgetMaxInPlace(ratio);

   assert(ratio >= 0.0);
   return ratio;
}

/** Appends n empty columns to the back of a certain node. Only [Ai Bli Ci Dli] supported for now. */
void StochRowStorage::append_empty_columns(int node, int n_columns) {
   assert(node > -1);

   if (n_columns == 0)
      return;

   /* Append n_columns to the node. */
   row_storage->append_empty_columns(node, n_columns);
}

/** Removes n_columns from the back of the storage. Only [Ai Bli Ci Dli] supported for now.
 *
 * This does not actually clear the columns, rather, from now on, all rows passed to this storage are assumed to be shorter and cannot have entries
 * with deleted indices. This is the reverse operation for append_empty_columns during presolve, when running through the reverse postsolve stack.
 */
void StochRowStorage::delete_columns_from_back(int node, int n_columns) {
   assert(node > -1);

   if (n_columns == 0)
      return;

   row_storage->remove_columns_from_back(node, n_columns);
}