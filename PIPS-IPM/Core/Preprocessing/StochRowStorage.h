/*
 * StochRowStorage.h
 *
 *  Created on: 12.12.2019
 *      Author: Nils-Christian Kempke
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHROWSTORAGE_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHROWSTORAGE_H_

#include "DistributedMatrix.h"
#include "DistributedVector.h"
#include "DistributedMatrixIndex.hpp"

#include <memory>

class StochRowStorage {
public:
   StochRowStorage(const DistributedMatrix& system_matrix);
   ~StochRowStorage() = default;

   int storeRow(const ROW_INDEX& row, const DistributedMatrix& matrix_row);

   /** y = beta * y + alpha * stored row */
   void axpyAtRow(double beta, DistributedVector<double>* y, DenseVector<double>* y_linking, double alpha, const ROW_INDEX& row) const;
   void axpyAtRowPosNeg(double beta, DistributedVector<double>* y_pos, DenseVector<double>* y_link_pos, DistributedVector<double>* y_neg,
         DenseVector<double>* y_link_neg, double alpha, const ROW_INDEX& row) const;

   double multRowTimesVec(const ROW_INDEX& row, const DistributedVector<double>& vec) const;
   double getRowCoefficientAtColumn(const ROW_INDEX& row, const COL_INDEX& col) const;

   /** For the row a and each non-zero entry i, compute the maximum of the conditional ratio
    *   ratio_i = {vec_pos_i / |a_i|    a_i > 0
    *             {vec_neg_i / |a_i|    a_i < 0
    *
    * If this is a linking row, all processes need to call this function at the same time. */
   double max_row_ratio_by_sign(const ROW_INDEX& row, const DistributedVector<double>& vec_pos, const DistributedVector<double>& vec_neg) const;
   // todo : deleteRowFromStorage
private:

   double multLinkingRowTimesVecWithoutBl0(int row, const DistributedVector<double>& vec) const;
   std::unique_ptr<DistributedMatrix> row_storage{};

};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHROWSTORAGE_H_ */
