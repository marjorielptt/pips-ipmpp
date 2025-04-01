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

   n_rows_removed += n_removed_run;
   if (my_rank == 0 && verbosity > 1)
      std::cout << "\tRemoved rows during parallel row detection: " << n_rows_removed << "\n";
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "ParRow:\t removed " << n_rows_removed << " rows\n";

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After parallel row presolving:\n";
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

   rowContainsSingletonVariableA = std::make_unique<DenseVector<int>>(getSimpleVecFromRowStochVec(presolve_data.get_nnzRowA(), node, false).length());
   rowContainsSingletonVariableA->setToConstant(-1);
   rowContainsSingletonVariableC = std::make_unique<DenseVector<int>>(getSimpleVecFromRowStochVec(presolve_data.get_nnzRowC(), node, false).length());
   rowContainsSingletonVariableC->setToConstant(-1);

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
   }
   else
   {
      normNnzColChild.reset(dynamic_cast<DenseVector<int>*>(
            getSimpleVecFromColStochVec(presolve_data.get_nnzCol(), node).clone_full()));  
   }
}

void StochPresolverParallelColumns::setNormalizedPointers(int node) {
   assert(!presolve_data.nodeIsDummy(node));
   assert(-1 <= node && node < nChildren);

   updateExtendedPointersForCurrentNode(node);

   /* set normalized matrix pointers for B and Bl (not A) */
   setNormalizedPointersMatrices(node);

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
   //removeSingletonVars();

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

void StochPresolverParallelColumns::removeSingletonVars() {
#if 0
   assert(normNnzColChild || normNnzColParent);
   const bool at_root_node = (normNnzColChild == nullptr);

   DenseVector<int>& nnzs_bmat = (at_root_node) ? *normNnzColParent : *normNnzColChild;

   /* Bmat */
   for (int col = 0; col < nnzs_bmat.length(); col++) {
      if (nnzs_bmat[col] == 1) {
         // check if the singleton column is part of the current b_mat/d_mat
         // else, the singleton entry is in one of the other B_i or D_i blocks
         if (norm_BmatTrans && (norm_BmatTrans->getRowPtr(col).start + 1 == norm_BmatTrans->getRowPtr(col).end)) {
            removeEntry(col, *rowContainsSingletonVariableA, *norm_Bmat, *norm_BmatTrans, *normNnzRowA, nnzs_bmat, at_root_node);
         }
         else if (norm_DmatTrans && (norm_DmatTrans->getRowPtr(col).start + 1 == norm_DmatTrans->getRowPtr(col).end)) {
            removeEntry(col, *rowContainsSingletonVariableC, *norm_Dmat, *norm_DmatTrans, *normNnzRowC, nnzs_bmat, at_root_node);
         }
      }
   }
#endif
}

/** Removes a singleton entry in column col in matrix and matrix_trans and adapts
 * the nnz vectors nnzRow and nnzColChild accordingly. Sets the entries in
 * rowContainsSingletonVar to the corresponding column index in which the singleton entry occurs.
 */
void StochPresolverParallelColumns::removeEntry(int col, DenseVector<int>& rowContainsSingletonVar, SparseStorageDynamic& matrix,
      SparseStorageDynamic& matrixTrans, DenseVector<int>& nnzRow, DenseVector<int>& nnzCol, bool parent) {
#if 0
   assert(0 <= col && col < matrixTrans.n_rows());
   assert(matrixTrans.getRowPtr(col).start + 1 == matrixTrans.getRowPtr(col).end);
   assert(nnzRow.length() == matrix.n_rows());
   assert(matrix.n_columns() == nnzCol.length());
   assert(nnzCol.length() == matrixTrans.n_rows());
   assert(PIPSisEQ(nnzCol[col], 1.0));

   // get indices of the singleton entry int mat_trans
   const int row = matrixTrans.getJcolM(matrixTrans.getRowPtr(col).start);

   assert(row < nnzRow.length());

   // check if there are no more than one singleton entry in this row
   // if so the row is neither parallel nor nearly parallel to any other row
   if (0 <= rowContainsSingletonVar[row]) {
      rowContainsSingletonVar[row] = -2.0;
      return;
   }

   // store the col in rowContainsSingletonVar
   // (possibly add offset to col so that Amat and Bmat are distinct)
   if (parent)
      rowContainsSingletonVar[row] = col;
   else
      rowContainsSingletonVar[row] = col + nA;

   // find row in matrix
   assert(0 <= row && row < matrix.n_rows());
   int i = -1;
   int end = matrix.getRowPtr(row).end;
   int start = matrix.getRowPtr(row).start;

   for (i = start; i < end; i++) {
      if (matrix.getJcolM(i) == col)
         break;
   }
   assert(matrix.getJcolM(i) == col);
   const double val = matrix.getMat(i);

   matrix.removeEntryAtIndex(row, i);
   matrixTrans.removeEntryAtIndex(col, matrixTrans.getRowPtr(col).start);

   nnzRow[row]--;
   nnzCol[col] = 0.0;

   if (parent)
      (*singletonCoeffsColParent)[col] = val;
   else
      (*singletonCoeffsColChild)[col] = val;
#endif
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

      // colIndices and normalized entries are set as p\ointers to the original data.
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
      const std::vector<collib::colData>& col_data, int& nRowElims, int node)
{
#if 0
   assert(start >= 0);
   assert(start < end);
   assert(end <= col_data.size());

   if (col_data.size() == 0)
      return;

   // computing the coefficient hashes for the rows in the bucket.
   std::vector<size_t> coeff_hashes;
   for (size_t i = start; i < end; i++)
      coeff_hashes.push_back(col_data[col_index[i]].coeff_hash_value());

   for (size_t i = start; i < end; i++) {
      const int coeffidxi = i - start;
      const int c1 = col_index[i];
      assert((size_t)c1 >= 0 && (size_t)c1 < col_data.size());
      const int col1_id = col_data[c1].id;
      const COL_INDEX col1((col1_id < nA) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM, node, (col1_id < nA) ? col1_id : col1_id - nA, false);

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
         const COL_INDEX col2((col2_id < nA) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM, node, (col2_id < nA) ? col2_id : col2_id - nA, false);
         assert(col2_id != col1_id);

         /* if col2 has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(col2))
            continue;

         bool removed = false;
         /* When two parallel rows are found, check if they are both =, both <=, or = and <= */
         if (checkRowsAreParallel(col_data[c1], col_data[c2])) {
            if (col1.is_equality() && col2.is_equality()) {
               /* check if one constraint contains a singleton variable */
               if (rowContainsSingletonVariable(col1) || rowContainsSingletonVariable(col2))
                  removed = twoNearlyParallelEqualityRows(col1, col2);
               else
                  removed = twoParallelEqualityRows(col1, col2);
            }
            else if (col1.is_inequality() && col2.is_inequality()) {
               if (rowContainsSingletonVariable(col1) && rowContainsSingletonVariable(col2))
                  removed = twoNearlyParallelInequalityRows(col1, col2);
               else if (!rowContainsSingletonVariable(col1) && !rowContainsSingletonVariable(col2))
                  removed = twoParallelInequalityRows(col1, col2);
            }
            else {
               assert((col1.is_equality() && col2.is_inequality()) || (col1.is_inequality() && col2.is_equality()));

               const COL_INDEX& row_ineq = col1.is_inequality() ? col1 : col2;
               const COL_INDEX& row_eq = col1.is_equality() ? col1 : col2;

               if (!rowContainsSingletonVariable(row_eq) && !rowContainsSingletonVariable(row_ineq))
                  removed = parallelEqualityAndInequalityRow(row_eq, row_ineq);
               else if (rowContainsSingletonVariable(row_eq) && !rowContainsSingletonVariable(row_ineq))
                  removed = nearlyParallelEqualityAndInequalityRow(row_eq, row_ineq);
            }
         }

         if (removed)
            ++nRowElims;
      }
   }
#endif
}

/**
 * Compare two rowWithEntries rows if the normalized coefficients are the same, at the same
 * columns indices. If yes, return true. Else, return false.
 */
#if 0
bool StochPresolverParallelColumns::checkRowsAreParallel(const collib::colData& row1, const collib::colData& row2) const {
   assert(row1.id >= 0 && row2.id >= 0);
   if (row1.id == row2.id)
      return false;

   // ensuring that the lengths are equal. The hashing should have already verified this.
   assert(row1.lengthA == row2.lengthA && row1.lengthB == row2.lengthB);

   // ensuring that the indices of the rows are identical. This should need to be checked, since the hashing should
   // already verify this.
   assert(!memcmp(static_cast<const void*>(row1.colIndicesA), static_cast<const void*>(row2.colIndicesA),
         row1.lengthA * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(row1.colIndicesB), static_cast<const void*>(row2.colIndicesB),
         row1.lengthB * sizeof(int)));

   // checking whether the entries are the same.
   // TODO: consider running the loop with the smallest length first.
   for (int i = 0; i < row1.lengthA; i++) {
      if (!PIPSisEQ(row1.entriesA[i], row2.entriesA[i], limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < row1.lengthB; i++) {
      if (!PIPSisEQ(row1.entriesB[i], row2.entriesB[i], limit_tol_compare_entries))
         return false;
   }
   return true;
}

bool StochPresolverParallelColumns::twoParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const {
   assert(!row1.is_empty());
   assert(row1.is_equality());
   assert(!row2.is_empty());
   assert(row2.is_equality());
   assert(row1.is_node_valid(nChildren));
   assert(row2.is_node_valid(nChildren));
   assert(row1.index() < mA && row2.index() < mA);

   if (!PIPSisEQ((*norm_b)[row1.index()], (*norm_b)[row2.index()]))
      PIPS_MPIabortInfeasible("Found parallel equality rows with non-compatible right hand sides", "StochPresolverParallelColumns.C",
            "compareRowsInCoeffHashTable");

   /* one of the rows can be discarded */
   presolve_data.removeRedundantParallelRow(row2, row1);
   return true;
}

bool StochPresolverParallelColumns::twoNearlyParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_equality() && row2.is_equality());

   /* make sure that row2 contains the singleton variable, otherwise switch row1 and row2 */
   const ROW_INDEX& row_singleton = rowContainsSingletonVariable(row2) ? row2 : row1;
   const ROW_INDEX& row_other = rowContainsSingletonVariable(row2) ? row1 : row2;

   assert(rowContainsSingletonVariable(row_singleton));

   /* get the singleton columns (if existent) */
   const COL_INDEX col_singleton = getRowSingletonVariable(row_singleton);
   const COL_INDEX col_other = getRowSingletonVariable(row_other);

   assert(!col_singleton.is_empty());

   const double a_col_singleton = getSingletonCoefficient(col_singleton);
   const double a_col_other = getSingletonCoefficient(col_other);

   /* we swapped the rows so this would hold */
   assert(!PIPSisZero(a_col_singleton));

   /* we now can substitute the singleton column col2 out of the problem with x2 = t x1 + d where
    *    t = a_col1 / (s * a_col2)
    *    d = (b_row2 - b_row1/s)/a_col2
    */

   /* calculate t and d */
   const double s = (*norm_factorB)[row_other.index()] / (*norm_factorB)[row_singleton.index()];
   const double t = a_col_other / (a_col_singleton * s);
   const double d =
         ((*norm_b)[row_singleton.index()] - (*norm_b)[row_other.index()]) * (*norm_factorB)[row_singleton.index()] / a_col_singleton;

   double ixlow_col_singleton = col_singleton.is_linking_col() ? (*currIxlowParent)[col_singleton.index()]
                                                             : (*currIxlowChild)[col_singleton.index()];
   double ixupp_col_singleton = col_singleton.is_linking_col() ? (*currIxuppParent)[col_singleton.index()]
                                                             : (*currIxuppChild)[col_singleton.index()];
   double xlow_col_singleton = col_singleton.is_linking_col() ? (*currxlowParent)[col_singleton.index()]
                                                            : (*currxlowChild)[col_singleton.index()];
   double xupp_col_singleton = col_singleton.is_linking_col() ? (*currxuppParent)[col_singleton.index()]
                                                            : (*currxuppChild)[col_singleton.index()];

   /* effectively tighten bounds of variable col2 */
   double xlow_new = INF_NEG;
   double xupp_new = INF_POS;

   /* no col_other singleton */
   if (!rowContainsSingletonVariable(row_other))
      assert(PIPSisZero(t));
   else {
      /* tighten the bounds of singleton variable x_1 (if existent) */

      /* calculate new bounds depending on the sign of t */
      if (PIPSisLT(t, 0)) {
         std::swap(ixlow_col_singleton, ixupp_col_singleton);
         std::swap(xlow_col_singleton, xupp_col_singleton);
      }

      if (!PIPSisZero(ixlow_col_singleton))
         xlow_new = (xlow_col_singleton - d) / t;
      if (!PIPSisZero(ixupp_col_singleton))
         xupp_new = (xupp_col_singleton - d) / t;

      const double ixlow_col_other = col_other.is_linking_col() ? (*currIxlowParent)[col_other.index()] : (*currIxlowChild)[col_other.index()];
      const double ixupp_col_other = col_other.is_linking_col() ? (*currIxuppParent)[col_other.index()] : (*currIxuppChild)[col_other.index()];
      const double xlow_col_other = col_other.is_linking_col() ? (*currxlowParent)[col_other.index()] : (*currxlowChild)[col_other.index()];
      const double xupp_col_other = col_other.is_linking_col() ? (*currxuppParent)[col_other.index()] : (*currxuppChild)[col_other.index()];

      if (!PIPSisZero(ixlow_col_other))
         xlow_new = std::max(xlow_new, xlow_col_other);
      if (!PIPSisZero(ixupp_col_other))
         xupp_new = std::min(xupp_new, xupp_col_other);
   }

   /* tighten bounds of x1 */
   presolve_data.tightenBoundsNearlyParallelRows(row_other, row_singleton, col_other, col_singleton, xlow_new, xupp_new, t, d, s);

   /* now variable substitution is possible */
   presolve_data.substituteVariableNearlyParallelRows(row_other, row_singleton, col_other, col_singleton, t, d, s);

   /* now row2 is redundant and can be discarded */
   presolve_data.removeRedundantParallelRow(row_singleton, row_other);

   return true;
}

bool StochPresolverParallelColumns::twoParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());

   /* tighten bounds in original and normalized system */
   tightenOriginalBoundsOfRow1(row1, row2);

   /* delete row2 in the original system */
   presolve_data.removeRedundantParallelRow(row2, row1);

   return true;
}

/**
 * Tightens the original lower and upper bounds of the first row, given the lower
 * and upper bounds of the second row. The normalized bounds are compared and the
 * normalizing factor of row1 is used to determine which bound can be tightened to
 * which value. The normalized bounds of row1 are also updated.
 * Assumes that both rows are inequality constraints.
 */
void StochPresolverParallelColumns::tightenOriginalBoundsOfRow1(const ROW_INDEX& row1, const ROW_INDEX& row2) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());

   assert(currCmat);
   const int row1_index = row1.index();
   const int row2_index = row2.index();

   assert(row1_index < currCmat->n_rows() && row2_index < currCmat->n_rows());
   assert(norm_factorD && norm_factorD->length() == currCmat->n_rows());

   const double norm_factor_row1 = (*norm_factorD)[row1_index];
   const double norm_factor_row2 = (*norm_factorD)[row2_index];

   const double norm_clow_row2 = PIPSisZero((*norm_iclow)[row2_index]) ? INF_NEG : (*norm_clow)[row2_index];
   const double norm_cupp_row2 = PIPSisZero((*norm_icupp)[row2_index]) ? INF_POS : (*norm_cupp)[row2_index];

   double& norm_clow_row1 = (*norm_clow)[row1_index];
   double& norm_cupp_row1 = (*norm_cupp)[row1_index];
   double& iclow_row1 = (*norm_iclow)[row1_index];
   double& icupp_row1 = (*norm_icupp)[row1_index];

   /* test for infeasibility */
   if ((!PIPSisZero(iclow_row1) && PIPSisLT(norm_cupp_row2, norm_clow_row1)) ||
       (!PIPSisZero(icupp_row1) && PIPSisLT(norm_cupp_row1, norm_clow_row2))) {
      PIPS_MPIabortInfeasible("Found incompatible row rhs/lhs", "StochPresolverParallelColumns.C", "tightenOriginalBoundsOfRow1");
   }

   double new_lhs = INF_NEG;
   double new_rhs = INF_POS;

   if (PIPSisLT(norm_clow_row1, norm_clow_row2) || (PIPSisZero(iclow_row1) && norm_clow_row2 != INF_NEG)) {
      assert(norm_clow_row2 != INF_NEG);
      norm_clow_row1 = norm_clow_row2;
      iclow_row1 = 1.0;

      (PIPSisLT(0.0, norm_factor_row1)) ? new_lhs = norm_factor_row1 * norm_clow_row2 : new_rhs = norm_factor_row1 * norm_clow_row2;
   }

   if (PIPSisLT(norm_cupp_row2, norm_cupp_row1) || (PIPSisZero(icupp_row1) && norm_cupp_row2 != INF_POS)) {
      assert(norm_cupp_row2 != INF_POS);
      norm_cupp_row1 = norm_cupp_row2;
      icupp_row1 = 1.0;

      (PIPSisLT(0.0, norm_factor_row1)) ? new_rhs = norm_factor_row1 * norm_cupp_row2 : new_lhs = norm_factor_row1 * norm_cupp_row2;
   }

   assert(PIPSisLE(new_lhs, new_rhs));
   assert(!PIPSisZero(norm_factor_row1 / norm_factor_row2));

   /* if we have new info for the first row update its bounds */
   if (new_lhs != INF_NEG || new_rhs != INF_POS)
      presolve_data.tightenRowBoundsParallelRow(row1, row2, new_lhs, new_rhs, norm_factor_row1 / norm_factor_row2);
}

/** Returns the matrix coefficient of the singleton variable with index singleColIdx.
 * This index is possibly offset by nA, if it is in a B- or D-block.
 * If singleColIdx == -1, then 0.0 is returned.
 */
double StochPresolverParallelColumns::getSingletonCoefficient(const COL_INDEX& col) const {
   if (col.is_empty())
      return 0.0;

   if (!col.is_linking_col()) {
      assert(singletonCoeffsColChild);
      assert(col.index() < singletonCoeffsColChild->length());
   }
   else {
      assert(singletonCoeffsColParent);
      assert(col.index() < singletonCoeffsColParent->length());
   }

   return col.is_linking_col() ? (*singletonCoeffsColParent)[col.index()] : (*singletonCoeffsColChild)[col.index()];
}

COL_INDEX StochPresolverParallelColumns::getRowSingletonVariable(const ROW_INDEX& row) const {
   assert(!row.is_empty());
   const int col_index = row.index();

   if (row.is_equality()) {
      assert(rowContainsSingletonVariableA);
      assert(col_index < rowContainsSingletonVariableA->length());
      const int col_index = (*rowContainsSingletonVariableA)[col_index];

      if (col_index == -1)
         return COL_INDEX::EMPTY_COL();

      if (col_index < nA)
         return COL_INDEX(-1, col_index);
      else
         return COL_INDEX(row.node(), col_index - nA);
   }
   else {
      assert(rowContainsSingletonVariableC);
      assert(col_index < rowContainsSingletonVariableC->length());
      const int col_index = (*rowContainsSingletonVariableC)[col_index];

      if (col_index == -1)
         return COL_INDEX::EMPTY_COL();

      if (col_index < nA)
         return COL_INDEX(-1, col_index);
      else
         return COL_INDEX(row.node(), col_index - nA);
   }
}

bool StochPresolverParallelColumns::rowContainsSingletonVariable(const ROW_INDEX& row) const {
   assert(!row.is_empty());

   const int col_index = row.index();

   if (row.is_equality()) {
      assert(rowContainsSingletonVariableA);
      assert(col_index < rowContainsSingletonVariableA->length());
      return (*rowContainsSingletonVariableA)[col_index] != -1;
   }
   else {
      assert(rowContainsSingletonVariableC);
      assert(col_index < rowContainsSingletonVariableC->length());
      return (*rowContainsSingletonVariableC)[col_index] != -1;
   }
}

bool StochPresolverParallelColumns::parallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq) const {
   /* check for infeasibility */
   if (!PIPSisZero((*norm_iclow)[row_ineq.index()]) && PIPSisLT((*norm_b)[row_eq.index()], (*norm_clow)[row_ineq.index()]))
      PIPS_MPIabortInfeasible("Found parallel inequality and equality rows where rhs/lhs do not match", "StochPresolverParallelColumns.C",
            "compareRowsInCoeffHashTable");
   if (!PIPSisZero((*norm_icupp)[row_ineq.index()]) && PIPSisLT((*norm_cupp)[row_ineq.index()], (*norm_b)[row_eq.index()]))
      PIPS_MPIabortInfeasible("Found parallel inequality and equality rows where rhs/lhs do not match", "StochPresolverParallelColumns.C",
            "compareRowsInCoeffHashTable");

   /* remove the inequality row from the system */
   presolve_data.removeRedundantParallelRow(row_ineq, row_eq);

   return true;
}


/**
 * Executes the Nearly Parallel Row Case 3: Both constraints are inequalities and both contain
 * a singleton variable entry.
 */
bool StochPresolverParallelColumns::twoNearlyParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());

   assert(norm_factorD);

   assert(rowContainsSingletonVariable(row1));
   assert(rowContainsSingletonVariable(row2));
   const int row1_index = row1.index();
   const int row2_index = row2.index();

   assert(!PIPSisZero((*norm_factorD)[row2_index]));
   /* s > 0 */
   const double s = (*norm_factorD)[row1_index] / (*norm_factorD)[row2_index];

   if (PIPSisLT(s, 0.0))
      return false;

   const COL_INDEX col1 = getRowSingletonVariable(row1);
   const COL_INDEX col2 = getRowSingletonVariable(row2);
   assert(!col1.is_empty());
   assert(!col2.is_empty());

   /* a_col1 != 0.0, a_col2 != 0.0 */
   const double a_col1 = getSingletonCoefficient(col1);
   const double a_col2 = getSingletonCoefficient(col2);

   if (PIPSisZero(a_col1) || PIPSisZero(a_col2))
      return false;

   /* norm_clow_row1 = norm_clow_row2 && norm_clow_row1 = norm_clow_row2 */
   if (!PIPSisEQ((*norm_iclow)[row1_index], (*norm_iclow)[row2_index]) || !PIPSisEQ((*norm_icupp)[row1_index], (*norm_icupp)[row2_index]))
      return false;
   if (!PIPSisZero((*norm_iclow)[row1_index]) && !PIPSisEQ((*norm_clow)[row1_index], (*norm_clow)[row2_index]))
      return false;
   if (!PIPSisZero((*norm_icupp)[row1_index]) && !PIPSisEQ((*norm_cupp)[row1_index], (*norm_cupp)[row2_index]))
      return false;

   const int col1_index = col1.index();
   const int col2_index = col2.index();
   /* c_1 * c_2 >= 0 */
   const double c1 = col1.is_linking_col() ? (*currgParent)[col1_index] : (*currgChild)[col1_index];
   const double c2 = col2.is_linking_col() ? (*currgParent)[col2_index] : (*currgChild)[col2_index];

   if (PIPSisLT(c1 * c2, 0.0))
      return false;

   /* lower and upper bounds matching */
   const double ixlow_col1 = col1.is_linking_col() ? (*currIxlowParent)[col1_index] : (*currIxlowChild)[col1_index];
   const double ixupp_col1 = col1.is_linking_col() ? (*currIxuppParent)[col1_index] : (*currIxuppChild)[col1_index];
   const double ixlow_col2 = col2.is_linking_col() ? (*currIxlowParent)[col2_index] : (*currIxlowChild)[col2_index];
   const double ixupp_col2 = col2.is_linking_col() ? (*currIxuppParent)[col2_index] : (*currIxuppChild)[col2_index];

   const double xlow_col1 = col1.is_linking_col() ? (*currxlowParent)[col1_index] : (*currxlowChild)[col1_index];
   const double xupp_col1 = col1.is_linking_col() ? (*currxuppParent)[col1_index] : (*currxuppChild)[col1_index];
   const double xlow_col2 = col2.is_linking_col() ? (*currxlowParent)[col2_index] : (*currxlowChild)[col2_index];
   const double xupp_col2 = col2.is_linking_col() ? (*currxuppParent)[col2_index] : (*currxuppChild)[col2_index];

   /* a_col1 * xlow_col1 = s * a_col2 * xlow_col2 */
   if (!PIPSisEQ(ixlow_col1, ixlow_col2))
      return false;
   if (!PIPSisZero(ixlow_col1) && !PIPSisEQ(a_col1 * xlow_col1, s * a_col2 * xlow_col2))
      return false;

   /* a_col1 * xupp_col1 = s * a_col2 * xupp_col2 */
   if (!PIPSisEQ(ixupp_col1, ixupp_col2))
      return false;
   if (!PIPSisZero(ixupp_col1) && !PIPSisEQ(a_col1 * xupp_col1, s * a_col2 * xupp_col2))
      return false;

   /* aggregate x_2: adapt objectiveCost(x_1) */
   assert(!PIPSisZero(s * a_col2));
   const double t = a_col1 / (s * a_col2);

   /* variable can be substituted */
   presolve_data.substituteVariableNearlyParallelRows(row1, row2, col1, col2, t, 0.0, s);

   /* row2 is now redundant */
   presolve_data.removeRedundantParallelRow(row2, row1);

   return true;
}

bool StochPresolverParallelColumns::nearlyParallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq) const {
   assert(rowContainsSingletonVariable(row_eq));
   assert(!rowContainsSingletonVariable(row_ineq));

   // TODO - don't do anything if a_col is far too small...
   /* compute the new variable bounds for row_eq */
   const COL_INDEX col = getRowSingletonVariable(row_eq);
   const double a_col = getSingletonCoefficient(col);

   assert(!col.is_empty());
   assert(!PIPSisZero(a_col));

   const int row_eq_index = row_eq.index();
   const int row_ineq_index = row_ineq.index();

   const double s = (*norm_factorB)[row_eq_index] / (*norm_factorD)[row_ineq_index];
   const double faq = s * a_col;

   assert(faq != 0.0);

   double xlow_new = INF_NEG;
   double xupp_new = INF_POS;

   const auto [clow_curr, cupp_curr] = presolve_data.get_bounds(row_ineq);
   const auto [rhs_curr, dummy] = presolve_data.get_bounds(row_eq);
   (void) dummy;

   if (0 < faq) {
      if (clow_curr != INF_NEG)
         xupp_new = (rhs_curr - clow_curr * s) / a_col;
      if (cupp_curr != INF_POS)
         xlow_new = (rhs_curr - cupp_curr * s) / a_col;
   }
   else if (faq < 0) {
      if (cupp_curr != INF_POS)
         xupp_new = (rhs_curr - cupp_curr * s) / a_col;
      if (clow_curr != INF_NEG)
         xlow_new = (rhs_curr - clow_curr * s) / a_col;
   }

   if (clow_curr < xlow_new || xupp_new < cupp_curr)
      presolve_data.tightenBoundsNearlyParallelRows(row_eq, row_ineq, col, COL_INDEX(), xlow_new, xupp_new, INF_POS, INF_POS, s);

   presolve_data.removeRedundantParallelRow(row_ineq, row_eq);

   return true;
}
#endif
