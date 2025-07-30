/*
 * StochColumnStorage.h
 *
 *  Created on: 12.12.2019
 *      Author: Nils-Christian Kempke
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHCOLUMNSTORAGE_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHCOLUMNSTORAGE_H_

#include "DistributedMatrix.h"
#include "DistributedVector.h"
#include "DistributedMatrixIndex.hpp"

#include <memory>

class StochColumnStorage {
public:
   StochColumnStorage(const DistributedMatrix& matrix_eq_part, const DistributedMatrix& matrix_ineq_part);
   ~StochColumnStorage() = default;

   int storeCol(const COL_INDEX& col, const DistributedMatrix& matrix_eq_part, const DistributedMatrix& matrix_ineq_part);

   /** y = beta * first + alpha * stored - either of the vectors can be nullptr and will then not be considered */
   /** there is the option of specifying a special vector to store the linking row results in - if no vector is given the corresponding link vector
    * will be ignored */
   void axpyAtCol(double beta, DistributedVector<double>* eq_vec, DistributedVector<double>* ineq_vec, DenseVector<double>* eq_link,
         DenseVector<double>* ineq_link, double alpha, const COL_INDEX& col) const;

   [[nodiscard]] double multColTimesVec(
         const COL_INDEX& col, const DistributedVector<double>& vec_eq, const DistributedVector<double>& vec_ineq) const;

   /** Appends n empty rows to the back of a certain node. Only [B/D0] and [A/Ci B/Di] supported for now. */
   void append_empty_rows(SystemType system, int node, int n_rows);

   /** Removes n_rows from the back of the storage. Only [B/D0] and [A/Ci B/Di] supported for now.
    *
    * This does not actually clear the rows, rather, from now on, all columns passed to this storage are assumed to be shorter and cannot have entries
    * with deleted indices. This is the reverse operation for append_empty_rows during presolve, when iterating through the reverse postsolve stack.
    */
   void remove_rows_from_back(SystemType system, int node, int n_rows);

private:
   // todo : assert that transposed is initalized
   /// all columns get stored as rows
   /// for a linking column the additional block B0 is stored in the additional associated SparseGenMatrix
   std::unique_ptr<SparseMatrix> B0_eq{};
   std::unique_ptr<DistributedMatrix> stored_cols_eq{};

   std::unique_ptr<SparseMatrix> B0_ineq{};
   std::unique_ptr<DistributedMatrix> stored_cols_ineq{};

   const unsigned int nChildren;

   int storeLinkingCol(int col, const DistributedMatrix& matrix_eq_part, const DistributedMatrix& matrix_ineq_part);
   int storeLocalCol(const COL_INDEX& col, const DistributedMatrix& matrix_eq_part, const DistributedMatrix& matrix_ineq_part);

   [[nodiscard]] double multiplyLocalColTimesVec(
         const COL_INDEX& col, const DistributedVector<double>& vec_eq, const DistributedVector<double>& vec_ineq) const;
   [[nodiscard]] double multiplyLinkingColTimesVec(int col, const DistributedVector<double>& vec_eq, const DistributedVector<double>& vec_ineq) const;
   [[nodiscard]] double multiplyLinkingColTimesVecWithoutRootNode(
         int col, const DistributedVector<double>& vec_eq, const DistributedVector<double>& vec_ineq) const;

   void createStorageMatrix(SystemType system_type, const DistributedMatrix& sys_matrix);

   /* calculate first + alpha * stored for system */
   void axpyAtCol(DistributedVector<double>& vec, DenseVector<double>* vec_link, double alpha, const COL_INDEX& col, SystemType system_type) const;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHCOLUMNSTORAGE_H_ */
