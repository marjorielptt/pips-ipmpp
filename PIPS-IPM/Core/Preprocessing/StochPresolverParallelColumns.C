/**
 * @file StochPresolverParallelColumns.C
 * @author Stephen J. Maher
 * @brief presolve method to detect and remove duplicate columns
 *
 * This presolve method is based on the duplicate columns presolving from Andersen and Andersen (1995). The presolve
 * routine only considers the block variables, and not the linking variables. This is to limit the communication across
 * the processes.
 *
 * In Andersen and Andersen (1995), there are two cases for parallel columns
 *    1. the objective coefficients are scaled the same as the constraint coefficients
 *    2. the objective coefficients have a different scale.
 *
 * In the case of 1. the columns are merged into one, with the variable bounds updated accordingly. In the
 * case of 2. it is possible to fix one of the columns based on their dual solutions.
 *
 * TODO: extend the presolve to detect parallel columns in the linking variables.
 */

// #define PIPS_DEBUG
#include <cstdint>
#include <memory>

#include "PresolveData.h"
#include "StochPresolverParallelColumns.h"
#include "PIPSIPMppOptions.h"
#include "DistributedVectorUtilities.h"

StochPresolverParallelColumns::StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb),
      limit_tol_compare_entries(pipsipmpp_options::get_double_parameter("PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES")) {
}

StochPresolverParallelColumns::~StochPresolverParallelColumns() {
}

/** The presolve routine assumes that all columns are in their respective blocks. We are only considering the B and D
 * matrices in this presolve routine, as we are not detecting parallel columns in the linking variables.
 * TODO: extend the presolve to consider the linking variables
 */
bool StochPresolverParallelColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   /* TODO: consider moving this initialisation into the insertion method. Then we can set the size of the hash map. */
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

   /* TODO: review whether the linking vars sync event is needed. This might be needed when the presolve routine is
    * extended to handle linking variables.
    */
#if 0
   presolve_data.getPostsolver().putLinkingVarsSyncEvent();
#endif

   /* first hash support of all columns then per hashbucket hash coeffs to find (nearly) parallel columns */
   int n_removed_run = 0;

   /* we need to investigate the block and linking row matrices. These are the (B, Bl) and (D, Dl) matrix pairs. We
    * don't consider the linking columns in this test.
    * TODO: extend the test to include linking columns
    */
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* copy and normalize B_i, Bl_i, D_i, Dl_i and the objective coefficients */
         set_normalized_pointers(node);

         col_support_hashtable.clear();
         col_data.clear();
         col_index.clear();

         assert(BmatTrans);
         assert(BlmatTrans);
         assert(DmatTrans);
         assert(DlmatTrans);
         assert(normNnzColChild);

         /* inserting all columns in to the support hash table */
         insert_columns_into_hashtable(col_support_hashtable, col_data, col_index, BmatTrans.get(), BlmatTrans.get(), DmatTrans.get(),
               DlmatTrans.get(), normNnzColChild.get(), currNnzColChild, norm_gChild.get(), norm_factor.get());
         assert(static_cast<int>(col_data.size()) <= nA);

         /* sorting the column indices w.r.t. the support id and the index hashes */
         std::sort(col_index.begin(), col_index.end(), [&](int a, int b) {
            return col_data[a].supportid < col_data[b].supportid || (col_data[a].supportid == col_data[b].supportid && a < b);
         });

         start = 0;
         while (start < col_index.size()) {
            size_t end = get_bucket_end(col_index, col_data, start);
            assert(end <= col_index.size());

            /* we are only interested in buckets with at least 2 elements */
            if (end - start >= 2) {
               /* Compare the columns in the bucket */
               compare_columns_in_bucket(start, end, col_index, col_data, n_removed_run, node);
            }

            start = end;
         }
      }
   }

   /* TODO: some not necessary? */
   presolve_data.allreduceLinkingVarBounds();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();

   /* TODO: add detection for linking constraints */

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
 * For the matrix blocks B and D and their transposed matrices.
 * Sets the pointers to currNnzColChild.
 * Sets mA and nA correctly.
 */
void StochPresolverParallelColumns::set_normalized_pointers_matrices(int node) {
   assert(-1 <= node && node < nChildren);

   const auto& matrixA = dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().equality_jacobian));
   const auto& matrixC = dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian));

   if (node == -1) {
      assert(false);
   }
   else {
      if (!presolve_data.nodeIsDummy(node)) {
         /* EQUALITY_SYSTEM */
         Bmat = std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Bmat).getStorageDynamic());
         BmatTrans =
               std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Bmat).getStorageDynamicTransposed());

         Blmat = std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Blmat).getStorageDynamic());
         BlmatTrans =
               std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixA.children[node]->Blmat).getStorageDynamicTransposed());

         /* INEQUALITY_SYSTEM */
         Dmat = std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Bmat).getStorageDynamic());
         DmatTrans =
               std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Bmat).getStorageDynamicTransposed());

         Dlmat = std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Blmat).getStorageDynamic());
         DlmatTrans =
               std::make_unique<SparseStorageDynamic>(dynamic_cast<SparseMatrix&>(*matrixC.children[node]->Blmat).getStorageDynamicTransposed());
      }
      else {
         Bmat.reset();
         BmatTrans.reset();
         Blmat.reset();
         BlmatTrans.reset();
         Dmat.reset();
         DmatTrans.reset();
         Dlmat.reset();
         DlmatTrans.reset();
      }
   }
}

/** setting the normailized pointers for the objective coefficients. */
void StochPresolverParallelColumns::set_normalized_pointers_objective(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   if (node != -1)
      norm_gChild.reset(
            dynamic_cast<DenseVector<double>*>(getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, node).clone_full()));
}

/** setting the factors used for the normalisation of the columns */
void StochPresolverParallelColumns::set_normalized_norm_factors(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   norm_factor.reset(
         dynamic_cast<DenseVector<double>*>(getSimpleVecFromRowStochVec(*presolve_data.getPresProb().objective_gradient, node, false).clone()));
   norm_factor->setToZero();
}

/** setting the pointers to the current number of non-zeros */
void StochPresolverParallelColumns::set_normalized_reduction_pointers(int node) {
   assert(-1 <= node && node < nChildren);

   normNnzColParent.reset(dynamic_cast<DenseVector<int>*>(getSimpleVecFromColStochVec(presolve_data.get_nnzCol(), -1).clone_full()));

   if (node == -1) {
      normNnzColChild.reset();
   }
   else {
      normNnzColChild.reset(dynamic_cast<DenseVector<int>*>(getSimpleVecFromColStochVec(presolve_data.get_nnzCol(), node).clone_full()));
   }
}

/** setting the normalized pointers for performing the presolve */
void StochPresolverParallelColumns::set_normalized_pointers(int node) {
   assert(!presolve_data.nodeIsDummy(node));
   assert(-1 <= node && node < nChildren);

   updatePointersForCurrentNode(node, SystemType::EQUALITY_SYSTEM);

   /* set normalized matrix pointers for B and Bl (not A) */
   set_normalized_pointers_matrices(node);

   /* sets normalized pointers for the objective coefficients */
   set_normalized_pointers_objective(node);

   /* set up pointers for normalization factors */
   set_normalized_norm_factors(node);

   /* set reduction pointers columns and rows */
   set_normalized_reduction_pointers(node);

   assert(Bmat);
   /* set mA, nA
    * TODO: this could be Bmat->n_rows() + Blmat->nrows(). Need to check this.
    */
   mA = Bmat->n_rows();
   nA = Bmat->n_columns();

   /* we are working with the transpose of the matrices, so we only need to restore the order of the transpose. */
   BmatTrans->restoreOrder();
   BlmatTrans->restoreOrder();

   DmatTrans->restoreOrder();
   DlmatTrans->restoreOrder();

   /* normalization of all rows */
   if (!presolve_data.nodeIsDummy(node)) {
      assert(BmatTrans);
      assert(BlmatTrans);
      assert(DmatTrans);
      assert(DlmatTrans);
      assert(node != -1);
      assert(norm_gChild);
      get_row_normalization_factor(
            BmatTrans.get(), BlmatTrans.get(), DmatTrans.get(), DlmatTrans.get(), norm_factor.get());
   }

   assert(Bmat || Dmat);

   if (node != -1) {
      assert(Bmat->n_columns() == Blmat->n_columns());
      assert(Dmat->n_columns() == Dlmat->n_columns());
   }
}

/** for every row of the transposed matrix (columns in the original matrix), the first element of the row is stored as
 * the normalization factor. The normalization of the row (column) is performed when computing the hash values.
 */
void StochPresolverParallelColumns::get_row_normalization_factor(SparseStorageDynamic* b_mat, SparseStorageDynamic* bl_mat,
      SparseStorageDynamic* d_mat, SparseStorageDynamic* dl_mat, DenseVector<double>* norm_factor) const {
   assert(b_mat);
   assert(bl_mat);
   assert(d_mat);
   assert(dl_mat);
   assert(bl_mat->n_rows() == b_mat->n_rows());
   assert(dl_mat->n_rows() == d_mat->n_rows());
   assert(b_mat->n_rows() == d_mat->n_rows());

   const int n_rows = b_mat->n_rows();

   /* for every row find the first non-zero and store this as the normalization factor. The matrices are not normalized.
    * The column is processed through the B -> Bl -> D -> Dl matrices. The normalization factor comes from the first
    * element of the B matrix.
    */
   for (int row = 0; row < n_rows; row++) {
      double first_nonzero = 0.0;
      bool first_col_found = false;

      const int row_B_start = b_mat->getRowPtr(row).start;
      const int row_B_end = b_mat->getRowPtr(row).end;
      if (row_B_start < row_B_end) {
         assert(!PIPSisZero(b_mat->getMat(row_B_start)));
         first_col_found = true;
         first_nonzero = b_mat->getMat(row_B_start);
      }

      const int row_Bl_start = bl_mat->getRowPtr(row).start;
      const int row_Bl_end = bl_mat->getRowPtr(row).end;
      if (!first_col_found && row_Bl_start < row_Bl_end) {
         assert(!PIPSisZero(bl_mat->getMat(row_Bl_start)));
         first_col_found = true;
         first_nonzero = bl_mat->getMat(row_Bl_start);
      }

      const int row_D_start = d_mat->getRowPtr(row).start;
      const int row_D_end = d_mat->getRowPtr(row).end;
      if (!first_col_found && row_D_start < row_D_end) {
         assert(!PIPSisZero(d_mat->getMat(row_D_start)));
         first_col_found = true;
         first_nonzero = d_mat->getMat(row_D_start);
      }

      const int row_Dl_start = dl_mat->getRowPtr(row).start;
      const int row_Dl_end = dl_mat->getRowPtr(row).end;
      if (!first_col_found && row_Dl_start < row_Dl_end) {
         assert(!PIPSisZero(dl_mat->getMat(row_Dl_start)));
         first_nonzero = dl_mat->getMat(row_Dl_start);
      }

      /* storing the scaling factor for this row */
      (*norm_factor)[row] = first_nonzero;
   }
}

/** Inserts all non-empty columns into the given unordered set.
 *
 *  Since we are interested in the columns, we are working with the transpose of the matrices. Also, we only consider
 *  the B, Bl, D and Dl matrices, since these correspond to the block and linking column matrices for the equality and
 *  inequality systems.
 *
 *  In this method, we still use 'row' in the variable names, since the matrices are processed as their transpose. As
 *  such, a row corresponds to a column in the original problem.
 */
void StochPresolverParallelColumns::insert_columns_into_hashtable(col_hashtable& cols, std::vector<collib::colData>& col_data,
      std::vector<int>& col_index, const SparseStorageDynamic* b_matTrans, const SparseStorageDynamic* bl_matTrans,
      const SparseStorageDynamic* d_matTrans, const SparseStorageDynamic* dl_matTrans, const DenseVector<int>* nnz_col_norm,
      const DenseVector<int>* nnz_col_orig, const DenseVector<double>* grad, const DenseVector<double>* factor) {
   assert(b_matTrans);
   assert(bl_matTrans);
   assert(d_matTrans);
   assert(dl_matTrans);
   assert(bl_matTrans->n_rows() == b_matTrans->n_rows());
   assert(dl_matTrans->n_rows() == d_matTrans->n_rows());
   assert(b_matTrans->n_rows() == d_matTrans->n_rows());

   for (int row = 0; row < b_matTrans->n_rows(); row++) {
      /* ignore rows containing more than one singleton entry
       * TODO: why?
       * TODO: this should not be an issue in my opinion
       */
#if 0 /* TODO: disabling this check in testing. Need to work out how to test for singleton columns. */
      if (system_type == SystemType::EQUALITY_SYSTEM && (*rowContainsSingletonVariableA)[row] == -2)
         continue;
      if (system_type == SystemType::INEQUALITY_SYSTEM && (*rowContainsSingletonVariableC)[row] == -2)
         continue;
#endif

      /* skip empty columns */
      if ((*nnz_col_norm)[row] == 0)
         continue;
      /* skip singleton rows */
      if ((*nnz_col_orig)[row] == 1)
         continue;

      /* calculate rowlength of b_matTrans and bl_matTrans */
      const int row_B_start = b_matTrans->getRowPtr(row).start;
      const int row_B_length = b_matTrans->getRowPtr(row).end - row_B_start;
      const int row_Bl_start = bl_matTrans->getRowPtr(row).start;
      const int row_Bl_length = bl_matTrans->getRowPtr(row).end - row_Bl_start;
      const int row_D_start = d_matTrans->getRowPtr(row).start;
      const int row_D_length = d_matTrans->getRowPtr(row).end - row_D_start;
      const int row_Dl_start = dl_matTrans->getRowPtr(row).start;
      const int row_Dl_length = dl_matTrans->getRowPtr(row).end - row_Dl_start;

      /* asserting that the row (column) is non-empty. Maybe skip instead */
      assert(row_B_length + row_Bl_length + row_D_length + row_Dl_length != 0);

      /* colIndices and normalized entries are set as pointers to the original data.
       * create and insert the new element:
       */
      col_data.emplace_back(row, mA, (*factor)[row], (*grad)[row], row_B_length, b_matTrans->getJcolM() + row_B_start, b_matTrans->getMat() + row_B_start,
            row_Bl_length, bl_matTrans->getJcolM() + row_Bl_start, bl_matTrans->getMat() + row_Bl_start, row_D_length,
            d_matTrans->getJcolM() + row_D_start, d_matTrans->getMat() + row_D_start, row_Dl_length, dl_matTrans->getJcolM() + row_Dl_start,
            dl_matTrans->getMat() + row_Dl_start);

      /* computing the hash for the row and storing the support id */
      auto res = cols.emplace(col_data.back(), row);

      /* if the hash exists, then we update the support id of the row */
      if (!res.second)
         col_data.back().supportid = res.first->second;

      /* storing the row index to help with sorting */
      col_index.push_back((int)(col_data.size()) - 1);
   }
}

/** given a start index, determines the end index of the bucket.
 *  The bucket requires the support id and coefficient hash values to be the same.
 */
size_t StochPresolverParallelColumns::get_bucket_end(const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, size_t start) {
   assert(start >= 0 && start < col_data.size());
   int startrow = col_index[start];

   size_t end = start + 1;
   while (end < col_index.size()) {
      int endrow = col_index[end];
      if (col_data[startrow].supportid != col_data[endrow].supportid)
         break;

      end++;
   }

   return end;
}

/** Per bucket in col_coefficients_hashtable, compare the containing columns and check if they are parallel.
 *  If so, consider the different possible cases. If a row can be removed, the action is applied
 *  to the original matrices (not the normalized copies).
 */
void StochPresolverParallelColumns::compare_columns_in_bucket(
      size_t start, size_t end, const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, int& nColElims, int node) {
   assert(start >= 0);
   assert(start < end);
   assert(end <= col_data.size());

   if (col_data.size() == 0)
      return;

   /* computing the coefficient hashes for the columns in the bucket. */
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

      /* pairwise comparision between all columns in the bucket. */
      for (size_t j = i + 1; j < end; j++) {
         const int coeffidxj = j - start;
         /* if at some point col1 was removed we have to get a new col1 */
         if (presolve_data.was_removed(col1))
            break;

         const int c2 = col_index[j];
         assert((size_t)c2 >= 0 && (size_t)c2 < col_data.size());

         /* we only compare the rows that have the same coefficient hash */
         if (coeff_hashes[coeffidxi] != coeff_hashes[coeffidxj])
            continue;

         const int col2_id = col_data[c2].id;
         const COL_INDEX col2(node, col2_id);
         assert(col2_id != col1_id);

         /* if col2 has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(col2))
            continue;

         bool removed = false;
         /* first checking whether the two columns are parallel. If they are parallel, we determine whether the
          * objective coefficients are in the same ratio as the non-zeros, or different
          * there are two cases for parallel columns:
          * 1. the objective coefficients are scaled the same as the constraint coefficients
          * 2. the objective coefficients have a different scale.
          *
          * In the case of 1. the columns are merged into one, with the variable bounds updated accordingly. In the
          * case of 2. it is possible to fix one of the columns based on their dual solutions.
          */
         if (check_columns_are_parallel(col_data[c1], col_data[c2])) {
            if (PIPSisEQ(col_data[c1].cost_coeff/col_data[c1].factor,
                  col_data[c2].cost_coeff/col_data[c2].factor))
               removed = two_parallel_columns(col1, col2);
            else
               removed = two_nearly_parallel_columns(col1, col2, col_data[c1], col_data[c2]);
         }

         if (removed)
            ++nColElims;
      }
   }
}

/** Compare two columns if the normalized coefficients are the same, at the same columns indices. */
bool StochPresolverParallelColumns::check_columns_are_parallel(const collib::colData& col1, const collib::colData& col2) const {
   assert(col1.id >= 0 && col2.id >= 0);
   if (col1.id == col2.id)
      return false;

   /* ensuring that the lengths are equal. The hashing should have already verified this. */
   assert(col1.lengthB == col2.lengthB && col1.lengthBl == col2.lengthBl && col1.lengthD == col2.lengthD && col1.lengthDl == col2.lengthDl);

   /* ensuring that the indices of the cols are identical. This should need to be checked, since the hashing should
    * already verify this.
    */
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesB), static_cast<const void*>(col2.rowIndicesB), col1.lengthB * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesBl), static_cast<const void*>(col2.rowIndicesBl), col1.lengthBl * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesD), static_cast<const void*>(col2.rowIndicesD), col1.lengthD * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(col1.rowIndicesDl), static_cast<const void*>(col2.rowIndicesDl), col1.lengthDl * sizeof(int)));

   /* checking whether the entries are the same.
    * TODO: consider running the loop with the smallest length first.
    */
   for (int i = 0; i < col1.lengthB; i++) {
      if (!PIPSisEQ(col1.entriesB[i]/col1.factor, col2.entriesB[i]/col2.factor, limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < col1.lengthBl; i++) {
      if (!PIPSisEQ(col1.entriesBl[i]/col1.factor, col2.entriesBl[i]/col2.factor, limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < col1.lengthD; i++) {
      if (!PIPSisEQ(col1.entriesD[i]/col1.factor, col2.entriesD[i]/col2.factor, limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < col1.lengthDl; i++) {
      if (!PIPSisEQ(col1.entriesDl[i]/col1.factor, col2.entriesDl[i]/col2.factor, limit_tol_compare_entries))
         return false;
   }
   return true;
}

/** two columns are identified as parallel. One of the columns will be discarded. */
bool StochPresolverParallelColumns::two_parallel_columns(const COL_INDEX& col1, const COL_INDEX& col2) {
   assert(!col1.is_empty());
   assert(!col2.is_empty());
   assert(col1.is_node_valid(nChildren));
   assert(col2.is_node_valid(nChildren));
   assert(col1.index() < nA && col2.index() < nA);

   const double factor = (*norm_factor)[col1.index()] / (*norm_factor)[col2.index()];

   /* one of the cols can be discarded */
   remove_redundant_parallel_column(col1, col2, factor);

   return true;
}

/** two columns are parallel in their constraints coefficients, but the objective coefficients have a different ratio.
 * In this case, one of the columns may be fixed based on the dual solutions
 */
bool StochPresolverParallelColumns::two_nearly_parallel_columns(
      const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2) const {
   assert(!col1.is_empty());
   assert(!col2.is_empty());
   assert(col1.is_node_valid(nChildren));
   assert(col2.is_node_valid(nChildren));
   assert(col1.index() < nA && col2.index() < nA);
   assert(col_data1.hash_value() == col_data2.hash_value());
   assert(col_data1.coeff_hash_value() == col_data2.coeff_hash_value());

   const auto& matrixA = dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().equality_jacobian));
   const auto& matrixC = dynamic_cast<const DistributedMatrix&>(*(presolve_data.getPresProb().inequality_jacobian));

   double lower1 = (*currxlowChild)[col_data1.id];
   double upper1 = (*currxuppChild)[col_data1.id];
   double lower2 = (*currxlowChild)[col_data2.id];
   double upper2 = (*currxuppChild)[col_data2.id];

   /* it is necessary to work with the original cost coefficients. The cost coefficients stored in the col_data are the
    * normalised cost coefficients. The normalisation sets the first column entry to 1.0. As such, the normalised cost
    * coefficient could be negated if the first column entry is negative.
    */
   double cost_coeff1 = col_data1.cost_coeff;
   double cost_coeff2 = col_data2.cost_coeff;

   const double factor = (*norm_factor)[col1.index()] / (*norm_factor)[col2.index()];
   const double cost_diff = cost_coeff1 - factor * cost_coeff2;

   bool fixed = false;
   double fixed_value = lower1;
   bool unbounded = false;
   bool is_infeasible = false;
   /* the cases considered here follow Table 3 from Andersen and Andersen (1995). As in the paper, we assume that we are
    * working with a minimisation problem
    */
   if (upper2 == INF_POS) {
      if (factor > 0 && cost_diff > 0) {
         /* if the lower bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (lower1 == INF_NEG) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its lower bound */
            fixed = true;
            fixed_value = lower1;
         }
      }
      else if (factor < 0 && cost_diff < 0) {
         /* if the upper bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (upper1 == INF_POS) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its upper bound */
            fixed = true;
            fixed_value = upper1;
         }
      }
   }
   else if (lower2 == INF_NEG) {
      if (factor > 0 && cost_diff < 0) {
         /* if the upper bound for column 1 is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (upper1 == INF_POS) {
            unbounded = true;
         }
         else {
            /* fixing column 1 to its upper bound */
            fixed = true;
            fixed_value = upper1;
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
            /* fixing column 1 to its lower bound */
            fixed = true;
            fixed_value = lower1;
         }
      }
   }

   /* fixing the value of the column and removing it from the problem */
   if (fixed) {
      presolve_data.getPostsolver().notify_fixed_column(col1, lower1, upper1, fixed_value, cost_coeff1, matrixA, matrixC);
      presolve_data.fix_column(col1, fixed_value, is_infeasible);
   }

   if (unbounded || is_infeasible) {
      PIPS_MPIabortInfeasible("Dual infeasibility identified in parallel columns", "StochPresolverParallelColumns.C", "two_nearly_parallel_columns");
   }

   return fixed;
}

/** given a pair of parallel columns, one of the columns is removed and the remaining is the aggregation of the two
 * columns. Column j is remove and column k becomes the aggregated column
 *
 * NOTE: this method can only be used when the objective coefficients are in the same ratio as the column coefficients.
 */
void StochPresolverParallelColumns::remove_redundant_parallel_column(const COL_INDEX& colj, const COL_INDEX& colk, const double factor) {
   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(!presolve_data.was_removed(colj));
   assert(!presolve_data.was_removed(colk));
   assert(!PIPSisZero(factor));

   const auto [xlowj, xuppj] = presolve_data.get_bounds(colj);
   const auto [xlowk, xuppk] = presolve_data.get_bounds(colk);
   /* only handing the case where the objectives are parallel */
#ifndef NDEBUG
   const double costcoefj = presolve_data.get_column_objective(colj);
   const double costcoefk = presolve_data.get_column_objective(colk);
   assert(PIPSisZero(costcoefj - costcoefk * factor));
#endif

   /* TODO: need to determine whether it is required that 0.0 is within the bounds. We don't store the basis status,
    * so I don't think it matters. However, we should investigate whether this would cause an issue.
    */

   /* updating the bounds for the remaining column. The remaining column is a combination of the two parallel
    * columns
    */
   double xlow_new = INF_NEG;
   double xupp_new = INF_POS;
   if (factor > 0) {
      if (xlowj > INF_NEG && xlowk > INF_NEG)
         xlow_new = xlowk + factor * xlowj;

      if (xuppj < INF_POS && xuppk < INF_POS)
         xupp_new = xuppk + factor * xuppj;
   }
   else {
      if (xuppj < INF_POS && xlowk > INF_NEG)
         xlow_new = xlowk + factor * xuppj;

      if (xlowj > INF_NEG && xuppk < INF_POS)
         xupp_new = xuppk + factor * xlowj;
   }

   bool updated;
   bool loc_infeasible = false;
   bool is_infeasible = false;

   /* updating the lower bound */
   presolve_data.update_bound(colk, xlow_new, BoundChangeType::LOWER, false, updated, loc_infeasible);
   is_infeasible = loc_infeasible;

   /* updating the upper bound */
   presolve_data.update_bound(colk, xupp_new, BoundChangeType::UPPER, false, updated, loc_infeasible);
   is_infeasible = is_infeasible || loc_infeasible;
   assert(!is_infeasible);

   // updating the objective coefficient of the remaining column
#ifndef NDEBUG
   // TODO : assert that columns are actually parallel...
#endif
   presolve_data.getPostsolver().notifyParallelColumn(colj, colk, xlowj, xuppj, xlowk, xuppk, xlow_new, xupp_new, factor);
   assert(presolve_data.was_removed(colj));

   if (presolve_data.isTrackedColumn(colj))
      std::cout << "TRACKING_col: removal of tracked col " << colj << " as parallel and redundant to col " << colk << "\n";

   if (presolve_data.isTrackedColumn(colk))
      std::cout << "TRACKING_col: removal of col " << colj << " as parallel and redundant to tracked col " << colk << "\n";

   /* removing the column from the problem. The variable is fixed to zero, because its value is aggregated into the new
    * variable k.
    */
   presolve_data.fix_column(colj, 0.0, is_infeasible);
   assert(!is_infeasible);
}
