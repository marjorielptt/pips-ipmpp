/*
 * StochRowStorage.C
 *
 *  Created on: 12.12.2019
 *      Author: Nils-Christian Kempke
 */

#include "StochRowStorage.h"
#include "DistributedMatrixUtilities.h"

StochRowStorage::StochRowStorage(const DistributedMatrix& system_matrix) : row_storage{
      dynamic_cast<DistributedMatrix*>(system_matrix.cloneEmptyRows(true).release()) } {
}


int StochRowStorage::storeRow(const ROW_INDEX& row, const DistributedMatrix& matrix_row) {
   const int stored_row_index = row_storage->appendRow(matrix_row, row.node(), row.index(), row.is_linking_row());
   return stored_row_index;
}

/* TODO : it would probably be nice to have something like a DistributedVector<double>View that one can create at this point and then use like a normal StochVec.. */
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

void
StochRowStorage::axpyAtRowPosNeg(double beta, DistributedVector<double>* y_pos, DenseVector<double>* y_link_pos, DistributedVector<double>* y_neg,
   DenseVector<double>* y_link_neg, double alpha, const ROW_INDEX& row) const {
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
   double res{ 0.0 };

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
   const double res_bl0 = dynamic_cast<const SparseMatrix&>(*row_storage->Blmat).localRowTimesVec(
      dynamic_cast<const DenseVector<double>&>(*vec.first), row);

   return res_full - res_bl0;
}

double StochRowStorage::getRowCoefficientAtColumn(const ROW_INDEX& row, const COL_INDEX& col) const {

   const auto& block = BLOCK_INDEX::get_block_index_from_row_col(row, col);
   const SparseStorageDynamic& mat = getSparseGenMatrixFromStochMat(*row_storage, block.node(), block.block_type())->getStorageDynamic();

   const int row_start = mat.getRowPtr(row.index()).start;
   const int row_end = mat.getRowPtr(row.index()).end;

   for (int i = row_start; i < row_end; ++i) {
      if (mat.getJcolM(i) == col.index())
         return mat.getMat(i);
   }
   return 0.0;
}

double StochRowStorage::get_forcing_row_dual(const ROW_INDEX& row, const DistributedVector<double>& duals_lower_bound, const DenseVector<double>* duals_lower_chgs, const DistributedVector<double>& duals_upper_bound, const DenseVector<double>* duals_upper_chgs, bool towards_max_activity) const
{
   assert(!row.is_empty());
   double res{0.0};

   if (row.is_linking_row())
   {
      assert(PIPS_MPIisValueEqual(row.node()));

      res = row_storage->get_forcing_row_dual(row.node(), row.index(), row.is_linking_row(), duals_lower_bound, duals_lower_chgs, duals_upper_bound, duals_upper_chgs, towards_max_activity);

      if (towards_max_activity)
         PIPS_MPIgetMaxInPlace(res);
      else
         PIPS_MPIgetMinInPlace(res);
   }
   else
      res = row_storage->get_forcing_row_dual(row.node(), row.index(), row.is_linking_row(), duals_lower_bound, duals_lower_chgs, duals_upper_bound, duals_upper_chgs, towards_max_activity);

   return res;
}
