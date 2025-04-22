/*
 * StochPresolverParallelColumns.C
 *
 *  Created on: 02.05.2018
 *      Author: bzfuslus
 */

//#define PIPS_DEBUG
#include <cstdint>
#include <memory>

#include "StochPresolverParallelColumns.h"
#include "PIPSIPMppOptions.h"
#include "DistributedVectorUtilities.h"

StochPresolverParallelColumns::StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb) : StochPresolverBase(presolve_data,
      origProb), limit_tol_compare_entries(pipsipmpp_options::get_double_parameter("PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES")) {
}

StochPresolverParallelColumns::~StochPresolverParallelColumns() {
}

/// presolve assumes that all rows are in their correct blocks -> linking rows are not pure local/linking rows with one singleton column cannot be local up to that singleton column
/// linking variables not in A0/C0 cannot be completely in the linking vars block etc.
bool StochPresolverParallelColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   /// TODO: consider moving this initialisation into the insertion method. Then we can set the size of the hash map.
   col_hashtable col_support_hashtable;
   std::vector<int> col_index;
   std::vector<collib::colData> col_data;
   size_t start = 0;

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << "\n";
      std::cout << "--- Before parallel column presolving:" << "\n";
   }
   countRowsCols();
#endif

   presolve_data.startParallelColumnPresolve();

   /// first hash support of all columns then per hashbucket hash coeffs to find (nearly) parallel columns
   int n_removed_run = 0;

   /// we need to investigate the block and linking row matrices. These are the (B, Bl) and (D, Dl) matrix pairs. We
   /// don't consider the linking columns in this test.
   /// TODO: extend the test to include linking columns
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /// copy and normalize B_i, Bl_i, D_i, Dl_i and the objective coefficients
         setNormalizedPointers(node);

         col_support_hashtable.clear();
         col_data.clear();
         col_index.clear();

         // Per row, add row to the set 'col_support_hashtable':
         assert(norm_BmatTrans);
         assert(norm_BlmatTrans);
         assert(norm_DmatTrans);
         assert(norm_DlmatTrans);
         assert(normNnzColChild);

         insertColumnsIntoHashtable(col_support_hashtable, col_data, col_index, norm_BmatTrans.get(),
            norm_BlmatTrans.get(), norm_DmatTrans.get(), norm_DlmatTrans.get(), normNnzColChild.get(),
            currNnzColChild, norm_gChild.get());
         assert(static_cast<int>(col_data.size()) <= nA);

         // sorting the row indices w.r.t. the support id and the index hashes
         std::sort(col_index.begin(), col_index.end(), [&](int a, int b) {
            return col_data[a].supportid < col_data[b].supportid ||
               (col_data[a].supportid == col_data[b].supportid && a < b);
         });

         start = 0;
         while (start < col_index.size())
         {
            size_t end = getBucketEnd(col_index, col_data, start);
            assert(end <= col_index.size());

            // we are only interested in buckets with at least 2 elements
            if (end - start >= 2)
            {
               // Compare the rows in the bucket
               compareColumnsInBucket(start, end, col_index, col_data, n_removed_run, node);
            }

            start = end;
         }
      }
   }

   // TODO: some not necessary?
   presolve_data.allreduceLinkingVarBounds();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();

   // TODO: add detection for linking constraints

   PIPS_MPIgetSumInPlace(n_removed_run, MPI_COMM_WORLD);

   n_cols_removed += n_removed_run;
   if (my_rank == 0 && verbosity > 1)
      std::cout << "\tRemoved columns during parallel columns detection: " << n_cols_removed << "\n";
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "ParCol:\t removed " << n_cols_removed << " columns\n";

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After parallel column presolving:\n";
   countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
#endif

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   if (n_removed_run != 0)
      return true;
   else
      return false;
}

/** If it is no dummy child, sets normalized pointers:
 * For the matrix blocks A, B, C and D and their transposed matrices and for the lhs/rhs.
 * Sets the pointers to currNnzRow, currNnzRowC, currNnzColChild, currRedColParent.
 * Sets mA and nA correctly.
 */
// TODO : does not set Bl mat - needed when considering linking rows
void StochPresolverParallelColumns::setNormalizedPointersMatrices(int node) {
   assert(-1 <= node && node < nChildren);

   const auto& matrixA = dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().equality_jacobian));
   const auto& matrixC = dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian));

   if (node == -1) {
      assert(false);
   }
   else {
      if (!presolve_data.nodeIsDummy(node)) {
         /* EQUALITY_SYSTEM */
         norm_Bmat = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Bmat).getStorageDynamic());
         norm_BmatTrans = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Bmat).getStorageDynamicTransposed());

         norm_Blmat = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Blmat).getStorageDynamic());
         norm_BlmatTrans = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Blmat).getStorageDynamicTransposed());

         /* INEQUALITY_SYSTEM */
         norm_Dmat = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Bmat).getStorageDynamic());
         norm_DmatTrans = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Bmat).getStorageDynamicTransposed());

         norm_Dlmat = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Blmat).getStorageDynamic());
         norm_DlmatTrans = std::make_unique<SparseStorageDynamic>(
               dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Blmat).getStorageDynamicTransposed());
      }
      else {
         norm_Bmat.reset();
         norm_BmatTrans.reset();
         norm_Blmat.reset();
         norm_BlmatTrans.reset();
         norm_Dmat.reset();
         norm_DmatTrans.reset();
         norm_Dlmat.reset();
         norm_DlmatTrans.reset();
      }

   }
}


void StochPresolverParallelColumns::setNormalizedPointersObjective(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   if (node == -1)
      norm_gParent.reset(dynamic_cast<DenseVector<double>*>(getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, node).clone_full()));
   else
      norm_gChild.reset(dynamic_cast<DenseVector<double>*>(getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, node).clone_full()));
}

// TODO : does not yet set any pointers for linking constraints of the other system - necessary when trying to process parallel linking constraints
/* sets an extended set of pointers for the current node*/
void StochPresolverParallelColumns::updateExtendedPointersForCurrentNode(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   updatePointersForCurrentNode(node, SystemType::EQUALITY_SYSTEM);

   if (node == -1) {
      /// we skip the root node, since this would include all linking column blocks
      assert(false);
   }
   else {

      /* INEQUALITY_SYSTEM */
      currDmat = dynamic_cast<SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian)).children[node]->Bmat).getStorageDynamicPtr();
      currDmatTrans = dynamic_cast<SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian)).children[node]->Bmat).getStorageDynamicTransposedPtr();

      currDlmat = dynamic_cast<SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian)).children[node]->Blmat).getStorageDynamicPtr();
      currDlmatTrans = dynamic_cast<SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian)).children[node]->Blmat).getStorageDynamicTransposedPtr();

      currNnzRowC = dynamic_cast<const DenseVector<int>*>(presolve_data.get_nnzRowC().first.get());
   }

}

void StochPresolverParallelColumns::setNormalizedNormFactors(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   norm_factor.reset(dynamic_cast<DenseVector<double>*>(getSimpleVecFromRowStochVec(
            *presolve_data.getPresProb().objective_gradient, node, false).clone()));
   norm_factor->setToZero();
}

void StochPresolverParallelColumns::setNormalizedSingletonFlags(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   singletonCoeffsColParent.reset(dynamic_cast<DenseVector<double>*>(getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, -1).clone()));
   singletonCoeffsColParent->setToZero();

   if (node == -1)
      singletonCoeffsColChild.reset();
   else {
      singletonCoeffsColChild.reset(dynamic_cast<DenseVector<double>*>(getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, node).clone()));
      singletonCoeffsColChild->setToZero();
   }
}

void StochPresolverParallelColumns::setNormalizedReductionPointers(int node) {
   assert(-1 <= node && node < nChildren);

   normNnzColParent.reset(dynamic_cast<DenseVector<int>*>(
         getSimpleVecFromColStochVec(presolve_data.get_nnzCol(), -1).clone_full()));

   if (node == -1)
   {
      normNnzColChild.reset();
      normNnzRowC.reset();
   }
   else
   {
      normNnzColChild.reset(dynamic_cast<DenseVector<int>*>(
            getSimpleVecFromColStochVec(presolve_data.get_nnzCol(), node).clone_full()));
      normNnzRowC.reset(dynamic_cast<DenseVector<int>*>(getSimpleVecFromRowStochVec(presolve_data.get_nnzRowC(), node, false).clone_full()));
   }
}

void StochPresolverParallelColumns::setNormalizedPointers(int node) {
   assert(!presolve_data.nodeIsDummy(node));
   assert(-1 <= node && node < nChildren);

   updateExtendedPointersForCurrentNode(node);

   /* set normalized matrix pointers for B and Bl (not A) */
   setNormalizedPointersMatrices(node);

   /* sets normalized pointers for the objective coefficients */
   setNormalizedPointersObjective(node);

   /* set up pointers for normalization factors */
   setNormalizedNormFactors(node);

   /* set up singleton flag pointers */
   setNormalizedSingletonFlags(node);

   /* set reduction pointers columns and rows */
   setNormalizedReductionPointers(node);

   assert(norm_Bmat);
   /* set mA, nA
    * TODO: this could be Bmat->n_rows() + Blmat->nrows(). Need to check this.
    */
   mA = norm_Bmat->n_rows();
   nA = norm_Bmat->n_columns();

   /* remove singleton columns before normalization */
   removeSingletonRows();

   /* we are working with the transpose of the matrices, so we only need to restore the order of the transpose. */
   norm_BmatTrans->restoreOrder();
   norm_BlmatTrans->restoreOrder();

   norm_DmatTrans->restoreOrder();
   norm_DlmatTrans->restoreOrder();

   /* normalization of all rows */
   if (!presolve_data.nodeIsDummy(node)) {
      assert(norm_BmatTrans);
      assert(norm_BlmatTrans);
      assert(norm_DmatTrans);
      assert(norm_DlmatTrans);
      assert(node != -1);
      assert(norm_gChild);
      normalizeTransBlocksRowwise(norm_BmatTrans.get(), norm_BlmatTrans.get(), norm_DmatTrans.get(),
         norm_DlmatTrans.get(), norm_gChild.get(), norm_factor.get());
   }

   /* asserts */
   assert(norm_Bmat || norm_Dmat);

   if (node != -1) {
      assert(norm_Bmat->n_columns() == norm_Blmat->n_columns());
      assert(norm_Dmat->n_columns() == norm_Dlmat->n_columns());
   }
}

/** removes the rows in the inequality system that are singletons. These rows correspond to bounds on the column, so
 * they can be ignored when searching for parallel columns.
 */
void StochPresolverParallelColumns::removeSingletonRows() {
   if (normNnzColChild == nullptr)
      return;

   assert(normNnzRowC);
   DenseVector<int>& nnzs_dmat = *normNnzRowC;

   /* Dmat */
   for (int row = 0; row < nnzs_dmat.length(); row++) {
      if (nnzs_dmat[row] == 1) {
         if (norm_Dmat && (norm_Dmat->getRowPtr(row).start + 1 == norm_Dmat->getRowPtr(row).end)) {
            removeEntry(row, *norm_Dmat, *norm_DmatTrans, nnzs_dmat, *normNnzColChild);
         }
      }
   }
}

/** Removes a singleton entry in column col in matrix and matrix_trans and adapts
 * the nnz vectors nnzRow and nnzColChild accordingly. Sets the entries in
 * rowContainsSingletonVar to the corresponding column index in which the singleton entry occurs.
 */
void StochPresolverParallelColumns::removeEntry(int row, SparseStorageDynamic& matrix,
      SparseStorageDynamic& matrixTrans, DenseVector<int>& nnzRow, DenseVector<int>& nnzCol) {
   assert(0 <= row && row < matrix.n_rows());
   assert(matrix.getRowPtr(row).start + 1 == matrix.getRowPtr(row).end);
   assert(nnzRow.length() == matrix.n_rows());
   assert(matrix.n_columns() == nnzCol.length());
   assert(nnzCol.length() == matrixTrans.n_rows());
   assert(PIPSisEQ(nnzRow[row], 1.0));

   // getting the column index in the singleton row
   const int col = matrix.getJcolM(matrix.getRowPtr(row).start);
   assert(col < nnzCol.length());

   // finding the row in the column of the transposed matrix. We need to find the row so that the entry can be removed
   // from the transposed matrix. We know the entry in the original matrix, because we are removing a row.
   assert(0 <= col && col < matrix.n_columns());
   int i = -1;
   int end = matrixTrans.getRowPtr(col).end;
   int start = matrixTrans.getRowPtr(col).start;

   // iterate through the column until the index of the singleton row is found.
   for (i = start; i < end; i++) {
      if (matrixTrans.getJcolM(i) == row)
         break;
   }
   assert(matrixTrans.getJcolM(i) == row);

   // removing the entry from the matrix and the transposed matrix
   matrix.removeEntryAtIndex(row, matrix.getRowPtr(row).start);
   matrixTrans.removeEntryAtIndex(col, i);

   nnzRow[row]--;
   nnzCol[col]--;
   assert(nnzRow[row] == 0);
}


// TODO : there seems to be no numerical threshold for the normalization below .. this should be fixed - rows with fairly different coefficients could be regarded equal
/// cupp can be either the rhs for the equality system or upper bounds for inequalities
/** Normalizes the columns of the matrices by normalizing the rows of the transposed blocks. */
void StochPresolverParallelColumns::normalizeTransBlocksRowwise(SparseStorageDynamic* b_mat,
   SparseStorageDynamic* bl_mat, SparseStorageDynamic* d_mat, SparseStorageDynamic* dl_mat,
   DenseVector<double>* grad, DenseVector<double>* factor) const {
   assert(b_mat);
   assert(bl_mat);
   assert(d_mat);
   assert(dl_mat);
   assert(grad);
   assert(b_mat->n_rows() == grad->length());
   assert(d_mat->n_rows() == grad->length());
   assert(bl_mat->n_rows() == b_mat->n_rows());
   assert(dl_mat->n_rows() == d_mat->n_rows());
   assert(b_mat->n_rows() == d_mat->n_rows());
   assert(factor->length() == grad->length());

   const int n_rows = b_mat->n_rows();

   /// for every row find the max value and normalize by that
   for (int row = 0; row < n_rows; row++) {
      double absmax = 0.0;
      bool first_col_found = false;
      bool negate_row = false;

      const int row_B_start = b_mat->getRowPtr(row).start;
      const int row_B_end = b_mat->getRowPtr(row).end;
      if (row_B_start < row_B_end) {
         assert(!PIPSisZero(b_mat->getMat(row_B_start)));
         first_col_found = true;
         // the columns of the problem are first processed through the B matrix, then the Bl matrix. So the negation of
         // the row depends on the first element of the B matrix.
         if (b_mat->getMat(row_B_start) < 0)
            negate_row = true;

         for (int k = row_B_start; k < row_B_end; k++) {
            if (absmax < std::fabs(b_mat->getMat(k)))
               absmax = std::fabs(b_mat->getMat(k));
         }
      }

      const int row_Bl_start = bl_mat->getRowPtr(row).start;
      const int row_Bl_end = bl_mat->getRowPtr(row).end;
      if (row_Bl_start < row_Bl_end) {
         assert(!PIPSisZero(bl_mat->getMat(row_Bl_start)));
         for (int k = row_Bl_start; k < row_Bl_end; k++) {
            if (absmax < std::fabs(bl_mat->getMat(k)))
               absmax = std::fabs(bl_mat->getMat(k));
         }
      }

      const int row_D_start = d_mat->getRowPtr(row).start;
      const int row_D_end = d_mat->getRowPtr(row).end;
      if (row_D_start < row_D_end) {
         assert(!PIPSisZero(d_mat->getMat(row_D_start)));
         if (!first_col_found && d_mat->getMat(row_D_start) < 0)
            negate_row = true;
         first_col_found = true;

         for (int k = row_D_start; k < row_D_end; k++) {
            if (absmax < std::fabs(d_mat->getMat(k)))
               absmax = std::fabs(d_mat->getMat(k));
         }
      }

      const int row_Dl_start = dl_mat->getRowPtr(row).start;
      const int row_Dl_end = dl_mat->getRowPtr(row).end;
      if (row_Dl_start < row_Dl_end) {
         assert(!PIPSisZero(dl_mat->getMat(row_Dl_start)));
         for (int k = row_Dl_start; k < row_Dl_end; k++) {
            if (absmax < std::fabs(dl_mat->getMat(k)))
               absmax = std::fabs(dl_mat->getMat(k));
         }
      }

      // if the scaling factor is 0, then we don't need to do anything.
      if (PIPSisZero(absmax)) {
            (*factor)[row] = absmax;

         continue;
      }

      // normalize the row by dividing all entries by abs_max and possibly by -1 if negate_row.
      if (negate_row)
         absmax = absmax * -1.0;

      for (int k = row_B_start; k < row_B_end; k++)
         b_mat->setMat(k, b_mat->getMat(k) / absmax);

      for (int k = row_Bl_start; k < row_Bl_end; k++)
         bl_mat->setMat(k, bl_mat->getMat(k) / absmax);

      for (int k = row_D_start; k < row_D_end; k++)
         d_mat->setMat(k, d_mat->getMat(k) / absmax);

      for (int k = row_Dl_start; k < row_Dl_end; k++)
         dl_mat->setMat(k, dl_mat->getMat(k) / absmax);

      // updating the objective coefficient
      (*grad)[row] /= absmax;

      // storing the scaling factor for this row
      (*factor)[row] = absmax;
   }
}

/** Inserts all non-empty rows into the given unordered set 'rows'.
 * Ablock and Bblock are supposed to be the two matrix blocks of a child.
 * If at root, Bblock should be nullptr.
 */
/** Inserts all non-empty columns into the given unordered set.
 *
 *  Since we are interested in the columns, we are working with the transpose of the matrices. Also, we only consider
 *  the B and Bl matrices, since these correspond to the block and linking column matrices.
 *
 *  In this method, we still use 'row' in the variable names, since the matrices are processed as their transpose. As
 *  such, a row corresponds to a column in the original problem.
 */
void StochPresolverParallelColumns::insertColumnsIntoHashtable(col_hashtable& cols,
      std::vector<collib::colData>& col_data, std::vector<int>& col_index,
      const SparseStorageDynamic* b_matTrans, const SparseStorageDynamic* bl_matTrans,
      const SparseStorageDynamic* d_matTrans, const SparseStorageDynamic* dl_matTrans,
      const DenseVector<int>* nnz_col_norm, const DenseVector<int>* nnz_col_orig,
      const DenseVector<double>* norm_grad) {
   assert(b_matTrans);
   assert(bl_matTrans);
   assert(d_matTrans);
   assert(dl_matTrans);
   assert(bl_matTrans->n_rows() == b_matTrans->n_rows());
   assert(dl_matTrans->n_rows() == d_matTrans->n_rows());
   assert(b_matTrans->n_rows() == d_matTrans->n_rows());

   for (int row = 0; row < b_matTrans->n_rows(); row++) {
      // ignore rows containing more than one singleton entry: // TODO: why? // TODO: this should not be an issue in my opinion
#if 0 // TODO: disabling this check in testing. Need to work out how to test for singleton columns.
      if (system_type == SystemType::EQUALITY_SYSTEM && (*rowContainsSingletonVariableA)[row] == -2)
         continue;
      if (system_type == SystemType::INEQUALITY_SYSTEM && (*rowContainsSingletonVariableC)[row] == -2)
         continue;
#endif

      // calculate colId including possible offset (for Inequality rows):
      /* skip empty columns */
      if ((*nnz_col_norm)[row] == 0)
         continue;
      /* skip singleton rows */
      if ((*nnz_col_orig)[row] == 1)
         continue;

      // calculate rowlength of b_matTrans and bl_matTrans
      const int row_B_start = b_matTrans->getRowPtr(row).start;
      const int row_B_length = b_matTrans->getRowPtr(row).end - row_B_start;
      const int row_Bl_start = bl_matTrans->getRowPtr(row).start;
      const int row_Bl_length = bl_matTrans->getRowPtr(row).end - row_Bl_start;
      const int row_D_start = d_matTrans->getRowPtr(row).start;
      const int row_D_length = d_matTrans->getRowPtr(row).end - row_D_start;
      const int row_Dl_start = dl_matTrans->getRowPtr(row).start;
      const int row_Dl_length = dl_matTrans->getRowPtr(row).end - row_Dl_start;

      /* skip empty */
      assert(row_B_length + row_Bl_length + row_D_length + row_Dl_length != 0);

      // colIndices and normalized entries are set as pointers to the original data.
      // create and insert the new element:
      col_data.emplace_back(row, mA, (*norm_grad)[row], row_B_length, b_matTrans->getJcolM() + row_B_start,
            b_matTrans->getMat() + row_B_start, row_Bl_length, bl_matTrans->getJcolM() + row_Bl_start,
            bl_matTrans->getMat() + row_Bl_start, row_D_length, d_matTrans->getJcolM() + row_D_start,
            d_matTrans->getMat() + row_D_start, row_Dl_length, dl_matTrans->getJcolM() + row_Dl_start,
            dl_matTrans->getMat() + row_Dl_start);

      // computing the hash for the row and storing the support id
      auto res = cols.emplace(col_data.back(), row);

      // if the hash exists, then we update the support id of the row
      if (!res.second)
         col_data.back().supportid = res.first->second;

      // storing the row index to help with sorting
      col_index.push_back((int)(col_data.size()) - 1);
   }
}


/* given a start index, determines the end index of the bucket.
 * The bucket requires the support id and coefficient hash values to be the same.
 */
size_t StochPresolverParallelColumns::getBucketEnd(const std::vector<int>& col_index,
   const std::vector<collib::colData>& col_data, size_t start)
{
   assert(start >= 0 && start < col_data.size());
   int startrow = col_index[start];

   size_t end = start + 1;
   while (end < col_index.size())
   {
      int endrow = col_index[end];
      if (col_data[startrow].supportid != col_data[endrow].supportid)
         break;

      end++;
   }

   return end;
}

/*
 * Per bucket in col_coefficients_hashtable, compare the containing columns and check if they are parallel.
 * If so, consider the different possible cases. If a row can be removed, the action is applied
 * to the original matrices (not the normalized copies).
 * @param it represents the child number (or -1 for parent blocks)
 */
void StochPresolverParallelColumns::compareColumnsInBucket(size_t start, size_t end, const std::vector<int>& col_index,
      const std::vector<collib::colData>& col_data, int& nColElims, int node)
{
   assert(start >= 0);
   assert(start < end);
   assert(end <= col_data.size());

   if (col_data.size() == 0)
      return;

   // computing the coefficient hashes for the columns in the bucket.
   std::vector<size_t> coeff_hashes;
   for (size_t i = start; i < end; i++)
      coeff_hashes.push_back(col_data[col_index[i]].coeff_hash_value());

   for (size_t i = start; i < end; i++) {
      const int coeffidxi = i - start;
      const int c1 = col_index[i];
      assert((size_t)c1 >= 0 && (size_t)c1 < col_data.size());
      const int col1_id = col_data[c1].id;
      const COL_INDEX col1(node, col1_id);

      /* if col1 has been removed in the meanwhile do not continue with it */
      if (presolve_data.was_removed(col1))
         continue;

      // either pairwise comparison OR lexicographical sorting and then compare only neighbors.
      // Here: pairwise comparison: // TODO : make order lexicographical
      // TODO: lexicographical ordering will only be necessary for large buckets. Need to determine a limit for applying
      // lexicographical ordering.
      for (size_t j = i + 1; j < end; j++) {
         const int coeffidxj = j - start;
         /* if at some point col1 was removed we have to get a new col1 */
         if (presolve_data.was_removed(col1))
            break;

         const int c2 = col_index[j];
         assert((size_t)c2 >= 0 && (size_t)c2 < col_data.size());

         // we only compare the rows that have the same coefficient hash
         // TODO: consider sorting the bucket indices based on the coefficient hashes, then breaking here when the
         // coefficient hash differs
         if (coeff_hashes[coeffidxi] != coeff_hashes[coeffidxj])
            continue;

         const int col2_id = col_data[c2].id;
         const COL_INDEX col2(node, col2_id);
         assert(col2_id != col1_id);

         /* if col2 has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(col2))
            continue;

         bool removed = false;
         /* When two parallel rows are found, check if they are both =, both <=, or = and <= */
         if (checkColumnsAreParallel(col_data[c1], col_data[c2])) {
            /* there are two cases for parallel columns:
             * 1. the objective coefficients are scaled the same as the constraint coefficients
             * 2. the objective coefficients have a different scale.
             *
             * In the case of 1. the columns are merged into one, with the variable bounds updated accordingly. In the
             * case of 2. it is possible to fix one of the columns based on their dual solutions.
             */
            if (PIPSisEQ(col_data[c1].cost_coeff, col_data[c2].cost_coeff))
               removed = twoParallelColumns(col1, col2);
            else
               removed = twoNearlyParallelColumns(col1, col2, col_data[c1], col_data[c2]);
         }

         if (removed)
            ++nColElims;
      }
   }
}

/**
 * Compare two rowWithEntries rows if the normalized coefficients are the same, at the same
 * columns indices. If yes, return true. Else, return false.
 */
bool StochPresolverParallelColumns::checkColumnsAreParallel(const collib::colData& col1, const collib::colData& col2) const {
   assert(col1.id >= 0 && col2.id >= 0);
   if (col1.id == col2.id)
      return false;

   // ensuring that the lengths are equal. The hashing should have already verified this.
   assert(col1.lengthB == col2.lengthB && col1.lengthBl == col2.lengthBl
      && col1.lengthD == col2.lengthD && col1.lengthDl == col2.lengthDl);

   // ensuring that the indices of the cols are identical. This should need to be checked, since the hashing should
   // already verify this.
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesB), static_cast<const void*>(col2.rowIndicesB),
         col1.lengthB * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesBl), static_cast<const void*>(col2.rowIndicesBl),
         col1.lengthBl * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesD), static_cast<const void*>(col2.rowIndicesD),
         col1.lengthD * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesDl), static_cast<const void*>(col2.rowIndicesDl),
         col1.lengthDl * sizeof(int)));

   // checking whether the entries are the same.
   // TODO: consider running the loop with the smallest length first.
   for (int i = 0; i < col1.lengthB; i++) {
      if (!PIPSisEQ(col1.entriesB[i], col2.entriesB[i], limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < col1.lengthBl; i++) {
      if (!PIPSisEQ(col1.entriesBl[i], col2.entriesBl[i], limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < col1.lengthD; i++) {
      if (!PIPSisEQ(col1.entriesD[i], col2.entriesD[i], limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < col1.lengthDl; i++) {
      if (!PIPSisEQ(col1.entriesDl[i], col2.entriesDl[i], limit_tol_compare_entries))
         return false;
   }
   return true;
}

bool StochPresolverParallelColumns::twoParallelColumns(const COL_INDEX& col1, const COL_INDEX& col2) const {
   assert(!col1.is_empty());
   assert(!col2.is_empty());
   assert(col1.is_node_valid(nChildren));
   assert(col2.is_node_valid(nChildren));
   assert(col1.index() < nA && col2.index() < nA);

   const double factor = (*norm_factor)[col1.index()]/(*norm_factor)[col2.index()];

   /* one of the cols can be discarded */
   presolve_data.removeRedundantDuplicateColumn(col1, col2, factor);
   return true;
}

bool StochPresolverParallelColumns::twoNearlyParallelColumns(const COL_INDEX& col1, const COL_INDEX& col2,
   const collib::colData& col_data1, const collib::colData& col_data2) const {
   assert(!col1.is_empty());
   assert(!col2.is_empty());
   assert(col1.is_node_valid(nChildren));
   assert(col2.is_node_valid(nChildren));
   assert(col1.index() < nA && col2.index() < nA);
   assert(col_data1.hash_value() == col_data2.hash_value());
   assert(col_data1.coeff_hash_value() == col_data2.coeff_hash_value());

   double lower1 = (*currxlowChild)[col_data1.id];
   double upper1 = (*currxuppChild)[col_data1.id];
   double lower2 = (*currxlowChild)[col_data2.id];
   double upper2 = (*currxuppChild)[col_data2.id];

   /* it is necessary to work with the original cost coefficients. The cost coefficients stored in the col_data are the
    * normalised cost coefficients. The normalisation sets the first column entry to 1.0. As such, the normalised cost
    * coefficient could be negated if the first column entry is negative.
    */
   double cost_coeff1 = col_data1.cost_coeff*(*norm_factor)[col1.index()];
   double cost_coeff2 = col_data2.cost_coeff*(*norm_factor)[col2.index()];

   const double factor = (*norm_factor)[col1.index()]/(*norm_factor)[col2.index()];
   const double cost_diff = cost_coeff1 - factor*cost_coeff2;

   bool fixed = false;
   bool unbounded = false;
   /* the cases considered here follow Table 3 from Andersen and Andersen (1995). As in the paper, we assume that we are
    * working with a minimisation problem
    */
   if (upper2 == INF_POS) {
      if (factor > 0 && cost_diff > 0)
      {
         /* if the lower bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (lower1 == INF_NEG) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its upper bound */
            presolve_data.fixColumn(col1, lower1, true);
            fixed = true;
         }
      }
      else if (factor < 0 && cost_diff < 0)
      {
         /* if the upper bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (upper1 == INF_POS) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its upper bound */
            presolve_data.fixColumn(col1, upper1, true);
            fixed = true;
         }
      }
   }
   else if (lower2 == INF_NEG)
   {
      if (factor > 0 && cost_diff < 0) {
         /* if the upper bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (upper1 == INF_POS) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its upper bound */
            presolve_data.fixColumn(col1, upper1, true);
            fixed = true;
         }
      }
      else if (factor < 0 && cost_diff > 0) {
         /* if the lower bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (lower1 == INF_NEG) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its upper bound */
            presolve_data.fixColumn(col1, lower1, true);
            fixed = true;
         }
      }
   }

   if (unbounded) {
      PIPS_MPIabortInfeasible("Dual infeasibility identified in duplicate columns",
         "StochPresolverParallelColumns.C", "twoNearlyParallelColumns");
   }
   return fixed;
}
