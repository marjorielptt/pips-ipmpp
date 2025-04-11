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

   /** Returns the coefficient at (row, col); returns 0.0 if there is none. */
   double get_coefficient(const ROW_INDEX& row, const COL_INDEX& col) const;

   /** Computes the row dual change needed for a forcing row to compensate all dual changes of its forced variables.
    *
    * This is given as max_i{d_i / abs(a_i)} where a_i is a row coefficient and d_i the dual of the changed variable bound.
    *
    * Which dual should be used is determined by the forcing direction 'towards_max_activity', e.g., whether the row was fixing all variables at the rows
    * maximum or minimum activity, as well as the column's row coefficient.
    *
    * If forcing towards its maximum activity, the ratio of dual/coefficient is positive, towards the negative activity, the ratio is negative.
    */
   double get_forcing_row_dual(const ROW_INDEX& row, const DistributedVector<double>& duals_lower_bound, const DenseVector<double>* duals_lower_chgs, const DistributedVector<double>& duals_upper_bound, const DenseVector<double>* duals_upper_chgs, bool towards_max_activity) const;

   // todo : deleteRowFromStorage
private:

   double multLinkingRowTimesVecWithoutBl0(int row, const DistributedVector<double>& vec) const;
   std::unique_ptr<DistributedMatrix> row_storage{};

};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHROWSTORAGE_H_ */
