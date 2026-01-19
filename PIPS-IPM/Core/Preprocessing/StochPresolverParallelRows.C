// #define PIPS_DEBUG
#include "StochPresolverDef.h"
#include "SystemType.hpp"
#include "pips_debug_message.h"

#include <cstdint>
#include <memory>
#include <string>
#include <numeric>
#include <unordered_map>

#include "StochPresolverParallelRows.h"
#include "PIPSIPMppOptions.h"
#include "DistributedVectorUtilities.h"
#include "custom_mpi_types.h"

StochPresolverParallelRows::StochPresolverParallelRows(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb, "ParallelRows"),
      limit_tol_compare_entries(pipsipmpp_options::get_double_parameter("PRESOLVE_PARALLEL_ROWS_TOL_COMPARE_ENTRIES")) {
}

/** @brief Main presolve routine that orchestrates parallel row detection.
 *
 * Processes linking rows to identify and eliminate parallel rows across all blocks.
 * Block rows and parent block rows can be processed separately if needed.
 *
 * @param[out] infeasible Set to true if infeasibility is detected during presolve
 * @param[out] unbounded Set to true if unboundedness is detected
 */
void StochPresolverParallelRows::run(bool& infeasible, bool& unbounded) {

   startParallelRowPresolve();

   /* setting the number of linking rows because these are used throughout */
   num_linking_rows_eq = presolve_data.n_linking_rows(SystemType::EQUALITY_SYSTEM);
   num_linking_rows_ineq = presolve_data.n_linking_rows(SystemType::INEQUALITY_SYSTEM);

   /* investigate the block and linking row matrices to identify parallel rows. This doesn't include the linking
    * rows, since these are processed separately. Also, there are no linking rows that will be parallel to the
    * block rows. If they are, these should be moved in the permutation presolver.
    */
   preprocess_parallel_block_rows(infeasible, unbounded);

   synchronizeAndCheckInfeasibility(infeasible);
   if (!infeasible) {
      preprocess_parent_block_parallel_rows(infeasible);

      synchronizeAndCheckInfeasibility(infeasible);
   }

   /* investigating the linking rows matrices to identify parallel rows */
   preprocess_parallel_linking_rows(infeasible, unbounded);

   synchronizeAndCheckInfeasibility(infeasible);
}

void StochPresolverParallelRows::startParallelRowPresolve() {
   presolve_data.postsolver->putLinkingVarsSyncEvent();
}

void StochPresolverParallelRows::synchronizeAndCheckInfeasibility(bool& infeasible) {
   // TODO: some not necessary?
   presolve_data.allreduceLinkingVarBounds();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();

   /* checking whether infeasibility has been detected */
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);
}

/** @brief Identifies and processes parallel rows within non-linking, non-root block rows.
 *
 * Processes rows in child node blocks (A_i, B_i, C_i, D_i matrices) to find parallel
 * and nearly parallel rows within each block. Uses hashing to efficiently identify
 * rows with identical support and normalized coefficients.
 *
 * @param[out] infeasible Set to true if infeasibility is detected
 * @param[out] unbounded Set to true if unboundedness is detected
 */
void StochPresolverParallelRows::preprocess_parallel_block_rows(bool& infeasible, bool& unbounded) {
   /// TODO: consider moving this initialisation into the insertion method. Then we can set the size of the hash map.
   row_hashtable row_support_hashtable;
   std::vector<int> row_index;
   std::vector<rowlib::rowData> row_data;
   size_t start = 0;

   /// first hash support of all rows then per hashbucket hash coeffs to find (nearly) parallel rows
   /// non-linking non-root part of matrices
   /// since we assume that all linking rows actually are pure linking rows we need not consider them here
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /// copy and normalize A_i, B_i, C_i, D_i and b_i, clow_i, cupp_i
         set_matrix_pointers(node);

         row_support_hashtable.clear();
         row_data.clear();
         row_index.clear();

         // Per row, add row to the set 'row_support_hashtable':
         assert(Amat);
         assert(Bmat);
         assert(currNnzRow);

         insert_rows_into_hashtable(
               row_support_hashtable, row_data, row_index, Amat, Bmat, SystemType::EQUALITY_SYSTEM, currNnzRow, num_linking_cols, node);
         assert(static_cast<int>(row_data.size()) <= num_rows_eq);

         assert(Cmat);
         assert(Dmat);
         assert(currNnzRowC);
         insert_rows_into_hashtable(
               row_support_hashtable, row_data, row_index, Cmat, Dmat, SystemType::INEQUALITY_SYSTEM, currNnzRowC, num_linking_cols, node);

         assert(static_cast<int>(row_data.size()) <= num_rows_eq + Cmat->n_rows());

         // sorting the row indices w.r.t. the support id and the index hashes
         std::sort(row_index.begin(), row_index.end(), [&](int a, int b) {
            return row_data[a].supportid < row_data[b].supportid || (row_data[a].supportid == row_data[b].supportid && a < b);
         });

         start = 0;
         while (start < row_index.size()) {
            size_t end = get_bucket_end(row_index, row_data, start);
            assert(end <= row_index.size());

            // we are only interested in buckets with at least 2 elements
            if (end - start >= 2) {
               // Compare the rows in the bucket
               compare_rows_in_bucket(start, end, row_index, row_data, node, infeasible);
            }

            start = end;
         }

         row_data.clear();
      }
   }
}

/** @brief Identifies and processes parallel rows within root block rows.
 *
 * Processes rows in the root/parent block (B_0, D_0 matrices) to find parallel
 * and nearly parallel rows. Uses hashing to efficiently identify rows with
 * identical support and normalized coefficients.
 *
 * @param[out] infeasible Set to true if infeasibility is detected
 */
void StochPresolverParallelRows::preprocess_parent_block_parallel_rows(bool& infeasible) {
   row_hashtable row_support_hashtable;
   std::vector<int> row_index;
   std::vector<rowlib::rowData> row_data;
   size_t start = 0;

   // for the A_0 and C_0 blocks:
   set_matrix_pointers(-1);
   assert(Bmat);
   assert(Dmat);

   // First Hashing: Fill 'row_support_hashtable':
   insert_rows_into_hashtable(
         row_support_hashtable, row_data, row_index, nullptr, Bmat, SystemType::EQUALITY_SYSTEM, currNnzRow, num_linking_cols, -1);
   assert(static_cast<int>(row_support_hashtable.size()) <= num_rows_eq);

   insert_rows_into_hashtable(
         row_support_hashtable, row_data, row_index, nullptr, Dmat, SystemType::INEQUALITY_SYSTEM, currNnzRowC, num_linking_cols, -1);
   assert(static_cast<int>(row_support_hashtable.size()) <= num_rows_eq + Dmat->n_rows());

   // sorting the row indices w.r.t. the support id and the index hashes
   std::sort(row_index.begin(), row_index.end(),
         [&](int a, int b) { return row_data[a].supportid < row_data[b].supportid || (row_data[a].supportid == row_data[b].supportid && a < b); });

   start = 0;
   while (start < row_index.size()) {
      size_t end = get_bucket_end(row_index, row_data, start);
      assert(end <= row_index.size());

      // we are only interested in buckets with at least 2 elements
      if (end - start >= 2) {
         // Compare the rows in the bucket
         compare_rows_in_bucket(start, end, row_index, row_data, -1, infeasible);
      }

      start = end;
   }
}

/** @brief Identifies and processes globally parallel linking rows across all blocks.
 *
 * Processes linking rows (Bl_0, Bl_1, ..., Bl_n) using distributed hash computation
 * and MPI reductions to identify rows that are parallel across all blocks globally.
 * Handles singleton variables and performs appropriate reductions when parallel rows are found.
 *
 * @param[out] infeasible Set to true if infeasibility is detected
 * @param[out] unbounded Set to true if unboundedness is detected
 */
void StochPresolverParallelRows::preprocess_parallel_linking_rows(bool& infeasible, bool& unbounded) {
   const int num_linking_rows_total = num_linking_rows_eq + num_linking_rows_ineq;

   if (num_linking_rows_total == 0)
      return;

   /* a convenience variable to store the number of matrices that contain linking rows. This is Bl0, then Bl1 ... BlN-1 */
   int num_matrices = nChildren + 1;

   /* storage for row data per matrix. First num_linking_rows_eq entries are equality rows, then inequality rows */
   std::vector<std::vector<rowlib::rowData>> row_data(num_matrices);

   /* storage of the factors for each of the linking rows. The factors store both the matrix index (n) and the factor value (d) */
   std::vector<MpiIntDouble> factors(num_linking_rows_total, {num_matrices + 1, 0.0});

   /* storing the number of columns in each block as an offset to ensure that we have unique column indices for each
    * block. The offsets are the same for Bln and Dln blocks, so we only need to store them once.
    */
   std::vector<int> offsets(num_matrices, -1);

   /* stores singleton information: count (sum) */
   std::vector<int> singleton_count(num_linking_rows_total, 0);

   /* stores the length and offset for each row in each node. */
   collect_linking_rows_data_and_offset(row_data, factors, offsets, singleton_count, num_matrices);

   /* the offset must be a partial sum of all preceding offsets. This is so that the stored indices are correct w.r.t to
    * the matrix that they belong to.
    */
   std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

   /* setting the offset for node -1 to 0 (this is the final element of the offsets vector). Setting the offset to 0
    * means that the singleton index doesn't need to be updated prior to computing the hash value.
    */
   offsets.back() = 0;

   /* identifies the rows with identical support by computing global hashes for the linking rows. First, the local hashes are computed. Then an
    * XOR reduction is performed on the local hashes to compute a global hash. The global hashes are inserted into a hash table for identify the
    * rows with identical support.
    *
    * The support_id vector stores a mapping from index i to the row index that has the same support. The
    * construction of this vector is that if i has the same support as j, then support_id[i] = j. It holds that j < i.
    * The row_index is a vector to help with sorting and indexing the row_data array. The row_index is sorted w.r.t to
    * the support_id, so that the indices with the same support are collected together.
    */
   std::vector<int> support_id;
   std::vector<int> row_index;

   support_id.reserve(num_linking_rows_total);
   row_index.reserve(num_linking_rows_total);

   identify_identical_support_rows(row_data, row_index, support_id, offsets, singleton_count, num_matrices);

   /* sorting the row indices w.r.t. the support id */
   std::sort(row_index.begin(), row_index.end(),
         [&](int a, int b) { return support_id[a] < support_id[b] || (support_id[a] == support_id[b] && a < b); });

   int total_pairs = 0;
   std::vector<std::pair<size_t, size_t>> buckets;

   /* storing the buckets for the linking rows with the same support id */
   get_linking_row_buckets(row_index, support_id, buckets, total_pairs);

   /* if we don't find any rows with the same support id, then we exit. */
   if (total_pairs == 0)
      return;

   /* given the set of rows with the same support hash, we need to identify whether these rows are globally
    * parallel. This involves checking if the rows are locally parallel in each block. If so, then the pair is marked
    * as parallel in the row_pair_parallel_flags vector. The row_pair_parallel_flags vector is reduced using a logical and operation. If the
    * pair is marked as locally parallel on all processes, then it globally parallel and a reduction can be performed.
    */
   std::vector<unsigned int> row_pair_parallel_flags(total_pairs, 1);

   find_globally_parallel_linking_rows(row_data, row_index, support_id, factors, buckets, row_pair_parallel_flags);

   /* reducing the row_pair_parallel_flags to identify the rows that are parallel in all blocks */
   PIPS_MPIlogicAndArrayInPlace(row_pair_parallel_flags);

   /* removing all of the rows identified as parallel and stored in the row_pair_parallel_flags array. */
   perform_globally_parallel_linking_rows_reduction(
         row_data[num_matrices - 1], row_index, buckets, row_pair_parallel_flags, offsets, infeasible, unbounded);
}

// TODO : does not yet set any pointers for linking constraints of the other system - necessary when trying to process parallel linking constraints
/* sets an extended set of pointers for the current node */
void StochPresolverParallelRows::update_extended_pointers_for_current_node(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   updatePointersForCurrentNode(node, SystemType::EQUALITY_SYSTEM);

   BLOCK_INDEX A_block(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
   BLOCK_INDEX B_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   BLOCK_INDEX Bl_block(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node);
   BLOCK_INDEX C_block(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node);
   BLOCK_INDEX D_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node);
   BLOCK_INDEX Dl_block(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node);

   if (node == -1) {
      /* EQUALITY_SYSTEM */
      Amat = nullptr;
      AmatTrans = nullptr;

      Bmat = presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicPtr();
      BmatTrans = presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicTransposedPtr();

      Blmat = presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicPtr();
      BlmatTrans = presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicTransposedPtr();

      /* INEQUALITY_SYSTEM */
      Cmat = nullptr;
      CmatTrans = nullptr;

      Dmat = presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicPtr();
      DmatTrans = presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicTransposedPtr();

      Dlmat = presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicPtr();
      DlmatTrans = presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicTransposedPtr();
   }
   else {
      /* EQUALITY_SYSTEM */
      Amat = presolve_data.getSparseGenMatrix(A_block)->getStorageDynamicPtr();
      AmatTrans = presolve_data.getSparseGenMatrix(A_block)->getStorageDynamicTransposedPtr();

      Bmat = presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicPtr();
      BmatTrans = presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicTransposedPtr();

      Blmat = presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicPtr();
      BlmatTrans = presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicTransposedPtr();

      /* INEQUALITY_SYSTEM */
      Cmat = presolve_data.getSparseGenMatrix(C_block)->getStorageDynamicPtr();
      CmatTrans = presolve_data.getSparseGenMatrix(C_block)->getStorageDynamicTransposedPtr();

      Dmat = presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicPtr();
      DmatTrans = presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicTransposedPtr();

      Dlmat = presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicPtr();
      DlmatTrans = presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicTransposedPtr();
   }

   currNnzRowC = &getSimpleVecFromRowStochVec(presolve_data.get_nnzRowC(), node, false);
   if (presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM))
      currNnzRowCLink = &getSimpleVecFromRowStochVec(presolve_data.get_nnzRowC(), node, true);
   else
      currNnzRowCLink = nullptr;
}

void StochPresolverParallelRows::set_singleton_flags(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));
   /* we store the maximum of block rows or linking rows because we only need to store a single value, and the blocks
    * and linking are being handled separately.
    *
    * TODO: it would be possible to pass in parameters to initialisation methods to state whether the linking rows are
    * of interest. However, this has not been done for now.
    */
   const int n_rows_eq = std::max(num_rows_eq, num_linking_rows_eq);
   const int n_rows_ineq = std::max(num_rows_ineq, num_linking_rows_ineq);

   /* the singleton coefficients are stored per equality/inequality systems. Since we only store only one singleton, we
    * don't need to distinguish between whether the singleton belongs to the A/C or B/D blocks.
    */
   if (singletonCoeffsRowA.size() < (unsigned int)n_rows_eq)
      singletonCoeffsRowA.resize(n_rows_eq);
   std::fill(singletonCoeffsRowA.begin(), singletonCoeffsRowA.begin() + n_rows_eq, 0.0);

   if (singletonCoeffsRowC.size() < (unsigned int)n_rows_ineq)
      singletonCoeffsRowC.resize(n_rows_ineq);
   std::fill(singletonCoeffsRowC.begin(), singletonCoeffsRowC.begin() + n_rows_ineq, 0.0);

   if (rowContainsSingletonVariableA.size() < (unsigned int)n_rows_eq)
      rowContainsSingletonVariableA.resize(n_rows_eq);
   std::fill(rowContainsSingletonVariableA.begin(), rowContainsSingletonVariableA.begin() + n_rows_eq, SingletonStatusNone);

   if (rowContainsSingletonVariableC.size() < (unsigned int)n_rows_ineq)
      rowContainsSingletonVariableC.resize(n_rows_ineq);
   std::fill(rowContainsSingletonVariableC.begin(), rowContainsSingletonVariableC.begin() + n_rows_ineq, SingletonStatusNone);
}

void StochPresolverParallelRows::set_matrix_pointers(int node, bool linking) {
   assert(!presolve_data.nodeIsDummy(node));
   assert(-1 <= node && node < nChildren);

   update_extended_pointers_for_current_node(node);

   assert(Bmat);
   /* setting the number of rows and columns */
   num_rows_eq = Bmat->n_rows();
   num_rows_ineq = Dmat->n_rows();
   num_linking_cols = (Amat) ? Amat->n_columns() : Bmat->n_columns();
   num_block_cols_eq = Bmat->n_columns();
   num_block_cols_ineq = Dmat->n_columns();

   /* set up singleton flag pointers */
   set_singleton_flags(node);

   /* finds singleton columns and stores them for handling in the parallel rows */
   if (!linking)
      find_singleton_vars();
   else
      find_singleton_vars_linking(node);

   /* the transposed matrices are only used for finding the singleton vars and for their removal - they don't need order restoration */
   if (Amat)
      Amat->sort();
   Bmat->sort();

   if (Cmat)
      Cmat->sort();
   Dmat->sort();

   /* asserts */
   assert(Bmat || Dmat);

   if (node != -1 && Amat && Cmat) {
      assert(Amat->n_columns() == Cmat->n_columns());
      assert(Bmat->n_columns() == Dmat->n_columns());
      assert(Amat->n_rows() == Bmat->n_rows());
      assert(Cmat->n_rows() == Dmat->n_rows());
   }
}

void StochPresolverParallelRows::find_singleton_vars() {
   assert(currNnzColChild || currNnzColParent);
   const bool at_root_node = (currNnzColChild == nullptr);

   const DenseVector<int>& nnzs_bmat = (at_root_node) ? *currNnzColParent : *currNnzColChild;

   /* Bmat */
   for (int col = 0; col < nnzs_bmat.length(); col++) {
      if (nnzs_bmat[col] == 1) {
         assert(BmatTrans);
         assert(DmatTrans);
         // check if the singleton column is part of the current b_mat/d_mat
         // else, the singleton entry is in one of the other B_i or D_i blocks
         if (BmatTrans->getRowPtr(col).start + 1 == BmatTrans->getRowPtr(col).end) {
            store_singleton_entry(SystemType::EQUALITY_SYSTEM, col, *BmatTrans, num_linking_cols);
         }
         else if (DmatTrans->getRowPtr(col).start + 1 == DmatTrans->getRowPtr(col).end) {
            store_singleton_entry(SystemType::INEQUALITY_SYSTEM, col, *DmatTrans, num_linking_cols);
         }
      }
   }

   // for the child block Bmat and Dmat:
   // if there is an a_mat == we are not in the root node
   if (!at_root_node) {
      for (int col = 0; col < currNnzColParent->length(); col++) {
         if ((*currNnzColParent)[col] == 1) {
            // check if the singleton column is part of the current a_mat/c_mat
            // else, the singleton entry is in one of the other A_i or C_i blocks
            if (AmatTrans && (AmatTrans->getRowPtr(col).start + 1 == AmatTrans->getRowPtr(col).end)) {
               store_singleton_entry(SystemType::EQUALITY_SYSTEM, col, *AmatTrans, 0);
            }
            else if (CmatTrans && (CmatTrans->getRowPtr(col).start + 1 == CmatTrans->getRowPtr(col).end)) {
               store_singleton_entry(SystemType::INEQUALITY_SYSTEM, col, *CmatTrans, 0);
            }
         }
      }
   }
}

/* finds the singleton variables in the linking rows */
void StochPresolverParallelRows::find_singleton_vars_linking(const int node) {
   assert(currNnzColChild || currNnzColParent);
   const DenseVector<int>& nnzs_blmat = (currNnzColChild == nullptr) ? *currNnzColParent : *currNnzColChild;

   /* Blmat or Dlmat */
   for (int col = 0; col < nnzs_blmat.length(); col++) {
      if (nnzs_blmat[col] == 1) {
         assert(BlmatTrans);
         assert(DlmatTrans);
         if (BlmatTrans->getRowPtr(col).start + 1 == BlmatTrans->getRowPtr(col).end) {
            store_singleton_entry(SystemType::EQUALITY_SYSTEM, col, *BlmatTrans, 0, node);
         }
         else if (DlmatTrans->getRowPtr(col).start + 1 == DlmatTrans->getRowPtr(col).end) {
            store_singleton_entry(SystemType::INEQUALITY_SYSTEM, col, *DlmatTrans, 0, node);
         }
      }
   }
}

/** Removes a singleton entry in column col in matrix and matrix_trans and adapts
 * the nnz vectors nnzRow and nnzColChild accordingly. Sets the entries in
 * rowContainsSingletonVar to the corresponding column index in which the singleton entry occurs.
 */
void StochPresolverParallelRows::store_singleton_entry(
      SystemType system_type, int col, SparseStorageDynamic& matrixTrans, const int offset, const int node) {
   assert(0 <= col && col < matrixTrans.n_rows());
   assert(matrixTrans.getRowPtr(col).start + 1 == matrixTrans.getRowPtr(col).end);

   // get indices of the singleton entry int mat_trans
   const int idx = matrixTrans.getRowPtr(col).start;
   const int row = matrixTrans.get_idx(idx);
   const double val = matrixTrans.get_coef(idx); // TODO check that this actually works

   int& rowContainsSingletonVar =
         system_type == SystemType::EQUALITY_SYSTEM ? rowContainsSingletonVariableA[row] : rowContainsSingletonVariableC[row];
   double& singletonCoeffsRow = system_type == SystemType::EQUALITY_SYSTEM ? singletonCoeffsRowA[row] : singletonCoeffsRowC[row];

   // if the node is set, and it is not -1, then the singleton var is set to SingletonStatusMultiple. This is because
   // the singletons must be in node -1 when preprocessing linking rows.
   if (node >= 0) {
      rowContainsSingletonVar = SingletonStatusMultiple;
      return;
   }

   // check if there are no more than one singleton entry in this row
   // if so the row is neither parallel nor nearly parallel to any other row
   if (0 <= rowContainsSingletonVar) {
      rowContainsSingletonVar = SingletonStatusMultiple;
      return;
   }

   rowContainsSingletonVar = col + offset;
   singletonCoeffsRow = val;
}

/** Inserts all non-empty rows into the given unordered set 'rows'.
 * Ablock and Bblock are supposed to be the two matrix blocks of a child.
 * If at root, Bblock should be nullptr.
 */
void StochPresolverParallelRows::insert_rows_into_hashtable(row_hashtable& rows, std::vector<rowlib::rowData>& row_data, std::vector<int>& row_index,
      const SparseStorageDynamic* a_mat, const SparseStorageDynamic* b_mat, SystemType system_type, const DenseVector<int>* nnz_row_orig,
      const int& offset, const int node) {
   assert(b_mat);
   if (a_mat)
      assert(a_mat->n_rows() == b_mat->n_rows());
   if (system_type == SystemType::EQUALITY_SYSTEM && (b_mat != nullptr && a_mat == nullptr))
      assert(num_rows_eq == b_mat->n_rows());
   if (system_type == SystemType::EQUALITY_SYSTEM && a_mat != nullptr)
      assert(num_rows_eq == a_mat->n_rows());

   for (int row = 0; row < b_mat->n_rows(); row++) {
      /* ignore rows with more than one singleton. We can handle rows with one singleton in the nearly parallel rows
       * case. However, for rows with more than one singleton, then it is not possible for those rows to be parallel
       * with any other row.
       */
      int singleton_col = system_type == SystemType::EQUALITY_SYSTEM ? rowContainsSingletonVariableA[row] : rowContainsSingletonVariableC[row];
      if (singleton_col == SingletonStatusMultiple)
         continue;

      double singleton_coeff = system_type == SystemType::EQUALITY_SYSTEM ? singletonCoeffsRowA[row] : singletonCoeffsRowC[row];

      // calculate rowId including possible offset (for Inequality rows):
      int rowId = row;
      /* skip empty rows */
      if ((*nnz_row_orig)[rowId] == 0)
         continue;
      /* skip singleton rows */
      if ((*nnz_row_orig)[rowId] == 1)
         continue;
      if (system_type == SystemType::INEQUALITY_SYSTEM)
         rowId += num_rows_eq;

      // calculate rowlength of a_mat and b_mat
      const int64_t row_B_start = b_mat->getRowPtr(row).start;
      const int64_t row_B_length = b_mat->getRowPtr(row).end - row_B_start;

      if (a_mat) {
         const int64_t row_A_start = a_mat->getRowPtr(row).start;
         const int64_t row_A_length = a_mat->getRowPtr(row).end - row_A_start;

         assert(row_B_length + row_A_length != 0);

         // colIndices and normalized entries are set as pointers to the original data.
         // create and insert the new element:
         row_data.emplace_back(rowId, false, singleton_col, singleton_coeff, (singleton_col < num_linking_cols ? -1 : node), offset,
               b_mat->n_columns(), row_A_length, a_mat->get_idx() + row_A_start, a_mat->get_coef() + row_A_start, row_B_length,
               b_mat->get_idx() + row_B_start, b_mat->get_coef() + row_B_start);
      }
      else {
         assert(row_B_length != 0);

         /* TODO: I don't think that an offset is needed here. */
         row_data.emplace_back(rowId, false, singleton_col, singleton_coeff, node, offset, b_mat->n_columns(), row_B_length,
               b_mat->get_idx() + row_B_start, b_mat->get_coef() + row_B_start);
      }

      // computing the hash for the row and storing the support id
      auto res = rows.emplace(row_data.back(), rowId);

      // if the hash exists, then we update the support id of the row
      if (!res.second)
         row_data.back().supportid = res.first->second;

      // storing the row index to help with sorting
      row_index.push_back((int)(row_data.size()) - 1);
   }
}

/** Helper function to process linking rows for a given system type */
void StochPresolverParallelRows::process_linking_rows_for_system(const SparseStorageDynamic* mat, const DenseVector<int>* nnz_row_orig,
      const SystemType system_type, const int node, const int num_matrices, const std::vector<int>& rowContainsSingletonVar,
      const std::vector<double>& singletonCoeffsRow, std::vector<rowlib::rowData>& row_data, std::vector<MpiIntDouble>& factors,
      std::vector<int>& singleton_count) {
   const int n_rows = mat->n_rows();

   for (int row = 0; row < n_rows; row++) {
      /* row index for linking row arrays (singleton_count, factors) - singleton info is stored in rowData */
      int row_id = row + (system_type == SystemType::INEQUALITY_SYSTEM ? num_linking_rows_eq : 0);
      /* empty rows get added to the array, but with no data */
      if ((*nnz_row_orig)[row] == 0) {
         row_data.emplace_back(row_id, true, SingletonStatusNone, 0.0, SingletonStatusNone, 0, mat->n_columns(), 0, nullptr, nullptr);
         continue;
      }

      /* computing the length of the row in the matrices. */
      const int64_t row_start = mat->getRowPtr(row).start;
      const int64_t row_length = mat->getRowPtr(row).end - row_start;

      /* check for singleton columns in this row using the pre-computed singleton information */
      int singleton_col = rowContainsSingletonVar[row];
      double singleton_coeff = (singleton_col >= 0) ? singletonCoeffsRow[row] : 0.0;

      if (singleton_col >= 0) {
         /* row contains a singleton column */
         singleton_count[row_id]++;
      }
      else if (singleton_col == SingletonStatusMultiple) {
         /* row contains multiple singleton columns, we add 2 to the count, because 2 or more singletons means that the
          * row is not nearly parallel and we can discard the row.
          */
         singleton_count[row_id] += 2;
         singleton_col = SingletonStatusMultiple;
      }

      /* getting the first coefficient for the block as the factor */
      double factor = 0.0;
      if (row_length > 0) {
         if (mat->get_idx(row_start) != singleton_col)
            factor = mat->get_coef()[row_start];
         else if (row_length > 1)
            factor = mat->get_coef()[row_start + 1];
      }

      /* updating the factors so that the smallest node number with a non-zero factor is kept for each row. This
       * operation is the same as the custom operation performed for the MpiIntDouble type
       */
      if (!PIPSisZero(factor) && node < factors[row_id].n) {
         factors[row_id].n = node;
         factors[row_id].d = factor;
      }

      /* storing the row data with singleton information. The operations are performed in this order so that the hash values are computed with the
       * appropriate support index offsets.
       *
       * NOTE: For linking rows, the offset is initially set to 0. Once all rows and blocks have been collected, then
       * offset is updated.
       *
       * When storing the singleton column index, we subtract off the num_linking_cols, since this used as an offset to differentiate between the
       * linking and block columns. In the linking row case, the offset for the singleton column will be added once all blocks have been processed.
       */
      row_data.emplace_back(row_id, true, (singleton_col > num_linking_cols ? singleton_col - num_linking_cols : singleton_col), singleton_coeff,
            node == num_matrices - 1 ? -1 : node, 0, mat->n_columns(), row_length, mat->get_idx() + row_start, mat->get_coef() + row_start);
   }
}

/** for a given node, stores the local linking row data, the first coefficient for the block for the normalisation
 * factor and the number of columns in each block for the index offsets.
 */
void StochPresolverParallelRows::get_linking_rows_data_and_node_offset(std::vector<rowlib::rowData>& row_data, std::vector<MpiIntDouble>& factors,
      int& offset, const SparseStorageDynamic* bl_mat, const SparseStorageDynamic* dl_mat, const int node, const int num_matrices,
      std::vector<int>& singleton_count) {
   assert(bl_mat);
   assert(dl_mat);
   assert(bl_mat->n_rows() == num_linking_rows_eq);
   assert(dl_mat->n_rows() == num_linking_rows_ineq);

   /* process equality linking rows */
   if (presolve_data.hasLinking(SystemType::EQUALITY_SYSTEM)) {
      assert(currNnzRowLink);
      process_linking_rows_for_system(bl_mat, currNnzRowLink, SystemType::EQUALITY_SYSTEM, node, num_matrices, rowContainsSingletonVariableA,
            singletonCoeffsRowA, row_data, factors, singleton_count);
   }

   /* process inequality linking rows */
   if (presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM)) {
      assert(currNnzRowCLink);
      process_linking_rows_for_system(dl_mat, currNnzRowCLink, SystemType::INEQUALITY_SYSTEM, node, num_matrices, rowContainsSingletonVariableC,
            singletonCoeffsRowC, row_data, factors, singleton_count);
   }

   /* storing the number of columns in the matrices, which correspond to the column indices in the original matrix.
    * The offsets for Bl and Dl blocks are the same for a given node.
    */
   assert(bl_mat->n_columns() == dl_mat->n_columns());
   offset = bl_mat->n_columns();
}

/** stores the data, first coefficient and offset for each row per block. The Bl and Dl blocks are treated separately,
 * since an offset of the full Bl blocks must be applied to the Dl indices.
 */
void StochPresolverParallelRows::collect_linking_rows_data_and_offset(std::vector<std::vector<rowlib::rowData>>& row_data,
      std::vector<MpiIntDouble>& factors, std::vector<int>& offsets, std::vector<int>& singleton_count, int num_matrices) {
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* sets pointers to the matrices that are relevant for the presolve */
         set_matrix_pointers(node, true);

         assert(Blmat);
         assert(Dlmat);
         assert_if_then(presolve_data.hasLinking(SystemType::EQUALITY_SYSTEM), currNnzRowLink);
         assert_if_then(presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM), currNnzRowCLink);

         get_linking_rows_data_and_node_offset(row_data[node], factors, offsets[node], Blmat, Dlmat, node, num_matrices, singleton_count);
      }
   }

   /* Reducing singleton information: sum for count.
    * This must happen before the row data is collected for node -1 to avoid double counting
    */
   PIPS_MPIsumArrayInPlace(singleton_count);

   /* collecting the data from node -1 (root block). */
   set_matrix_pointers(-1, true);

   assert(Blmat);
   assert(Dlmat);
   assert(currNnzRow);
   assert(currNnzRowC);

   get_linking_rows_data_and_node_offset(
         row_data[num_matrices - 1], factors, offsets[num_matrices - 1], Blmat, Dlmat, num_matrices - 1, num_matrices, singleton_count);

   /* This max operation could happen before the node -1 collection, since all processes should collect the same
    * information. However, it is put here so that the node -1 collection is included. */
   PIPS_MPImaxArrayInPlace(offsets);

   /* initialising the custom MPI type. This will commit the type for MPI to use and create the custom operation */
   MpiType<MpiIntDouble>::init();

   PIPS_MPIcustomTypeOpInPlace(factors);

   /* freeing the custom MPI type */
   MpiType<MpiIntDouble>::free();

#ifndef NDEBUG
   for (size_t i = 0; i < offsets.size(); i++) {
      assert(offsets[i] != -1);
   }
#endif
}

/** computes the row support hashes for the local node and stores them in vectors.
 */
void StochPresolverParallelRows::compute_local_row_hashes_node(
      std::vector<rowlib::rowData>& row_data, std::vector<MpiHash128>& row_hashes, const std::vector<int>& singleton_count, const int& offset) {
   const int num_linking_rows_total = num_linking_rows_eq + presolve_data.n_linking_rows(SystemType::INEQUALITY_SYSTEM);

   assert(row_hashes.size() == (size_t)num_linking_rows_total);

   for (int row = 0; row < (int)row_data.size(); row++) {
      if (singleton_count[row] > 1)
         continue;

      int row_id = row_data[row].id;

      /* updating the offset for the row - both equality and inequality rows use the same offset since Bln and Dln have the same number of columns */
      row_data[row].offset_nA = offset;

      HashUtils hash(row_hashes[row_id].h_sum);
      auto row_hash_value = row_data[row].hash_value();
      hash.combine(row_hash_value);
      row_hashes[row_id].h_sum = hash.getHash();
      row_hashes[row_id].h_xor ^= row_hash_value;
   }
}

/** collects the row support hashes from each node, then performs a reduction to compute a global support hash from all nodes. The global hashes
 * are then compared to identify the rows with the same support. Also collects and reduces singleton information.
 */
void StochPresolverParallelRows::identify_identical_support_rows(std::vector<std::vector<rowlib::rowData>>& row_data, std::vector<int>& row_index,
      std::vector<int>& support_id, const std::vector<int>& offsets, const std::vector<int>& singleton_count, const int& num_matrices) {
   const int num_linking_rows_total = num_linking_rows_eq + presolve_data.n_linking_rows(SystemType::INEQUALITY_SYSTEM);

   /* we initialise the row_hashes with 0, since 0 XOR x = x */
   std::vector<MpiHash128> row_hashes(num_linking_rows_total, {0, 0});

   /* Now compute local row hashes from all nodes. We still need to check if the node is dummy, because this
    * process will only hold the data for the nodes assigned to it.
    */
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         compute_local_row_hashes_node(row_data[node], row_hashes, singleton_count, offsets[node]);
      }
   }

   /* initialising the custom MPI type. This will commit the type for MPI to use and create the custom operation */
   MpiType<MpiHash128>::init();

   PIPS_MPIcustomTypeOpInPlace(row_hashes);

   /* freeing the custom MPI type */
   MpiType<MpiHash128>::free();

   /* computing the local row hashes for node -1. This has to occur after the reduction, because the hash is computed
    * on all nodes. When computing the XOR, the operation x XOR x = 0, which would not be a valid solution. Because the
    * XOR reduction has already been performed, the local hashes from node -1 update the row_hashes with an XOR
    * operation.
    */
   compute_local_row_hashes_node(row_data[num_matrices - 1], row_hashes, singleton_count, offsets[num_matrices - 1]);

   /* at this point, we have a global hash vector on all nodes. We need to create vectors for the support_id, based on
    * the global hashes. These vectors will be the same on all processes.
    */
   std::unordered_map<size_t, int> support_hash_table;
   support_hash_table.reserve(num_linking_rows_total);

   for (int row = 0; row < (int)row_hashes.size(); row++) {
      uint64_t finalised_row_hash = MpiType<MpiHash128>::finalise(row_hashes[row]);

      assert_if_then(presolve_data.get_nnz(ROW_INDEX((row < num_linking_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM, -1,
                           get_linking_row_index(row), true)) == 0,
            finalised_row_hash == 0);

      /* if the row is empty or there are multiple singletons, then the row can't be parallel to another. However, we keep these rows in the list, so
       * that we can easily map between the row_index vector and the row_data vectors.
       */
      if (finalised_row_hash == 0 || singleton_count[row] > 1)
         support_id.push_back(SingletonStatusMultiple);
      else {
         auto res = support_hash_table.emplace(finalised_row_hash, row);
         support_id.push_back(row);

         /* if a hash already exists, then we update the supportid for the row */
         if (!res.second)
            support_id.back() = res.first->second;
      }

      row_index.push_back(support_id.size() - 1);
   }

   assert(row_index.size() == (unsigned int)num_linking_rows_total);
   assert(support_id.size() == (unsigned int)num_linking_rows_total);
}

/** finds all start and end for the buckets of linking rows with the same support hashes. The total number of
 * possible parallel row pairs is stored in total_pairs
 */
void StochPresolverParallelRows::get_linking_row_buckets(
      const std::vector<int>& row_index, const std::vector<int>& support_id, std::vector<std::pair<size_t, size_t>>& buckets, int& total_pairs) {
   size_t start = 0;
   size_t end = 0;

   while (start < row_index.size()) {
      /* rows that have multiple singletons must be skipped. */
      if (support_id[row_index[start]] == SingletonStatusMultiple) {
         start++;
         continue;
      }

      end = get_bucket_end(row_index, support_id, start);
      size_t bucket_size = end - start;
      assert(end <= row_index.size());

      /* we are only interested in buckets with at least 2 elements */
      if (bucket_size >= 2) {
         buckets.emplace_back(start, end);
         total_pairs += (bucket_size * (bucket_size - 1)) / 2;
      }

      start = end;
   }
}

/** finds the pair of rows that are parallel in all blocks. A pair of linking rows is globally parallel if the
 * rows are locally parallel in all blocks.
 */
void StochPresolverParallelRows::find_globally_parallel_linking_rows(std::vector<std::vector<rowlib::rowData>>& row_data,
      const std::vector<int>& row_index, const std::vector<int>& support_id, const std::vector<MpiIntDouble>& factors,
      const std::vector<std::pair<size_t, size_t>>& buckets, std::vector<unsigned int>& row_pair_parallel_flags) {
   const int num_matrices = nChildren + 1;
   for (int node = 0; node < num_matrices; ++node) {
      if (node >= nChildren || !presolve_data.nodeIsDummy(node)) {
         int pairs_idx = 0;

         for (const auto& bucket : buckets) {
            size_t start = bucket.first;
            size_t end = bucket.second;
            bool infeasible = false;

            /* updating the factors for the rows - need to find the row data by id */
            for (size_t i = start; i < end; i++) {
               /* row_index[i] is an index into support_id, get the linking row index */
               const int row_idx = row_index[i];
               assert(row_idx >= 0 && row_idx < (int)row_data[node].size());
               row_data[node][row_idx].factor = factors[row_idx].d;
            }

            /* Compare the rows in the bucket. If the check returns infeasible, this is ignored. This is
             * because a local block could identify this, but it is not valid because the row is not actually
             * parallel globally.
             */
            compare_rows_in_bucket(start, end, row_index, row_data[node], -1, infeasible, &row_pair_parallel_flags, &pairs_idx);
         }
      }
   }
}

/** performs a presolve reduction on the pairs of rows that are marked as globally parallel. This will either be a
 * parallel or nearly parallel row reduction. No further checking of whether the rows are parallel is performed.
 */
void StochPresolverParallelRows::perform_globally_parallel_linking_rows_reduction(std::vector<rowlib::rowData>& row_data,
      const std::vector<int>& row_index, const std::vector<std::pair<size_t, size_t>>& buckets,
      const std::vector<unsigned int>& row_pair_parallel_flags, const std::vector<int>& offsets, bool& infeasible, bool& unbounded) {
   size_t pairs_idx = 0;

   for (const auto& bucket : buckets) {
      for (size_t i = bucket.first; i < bucket.second; i++) {
         const int rj = row_index[i];
         const int rowj_id = row_data[rj].id;
         /* rowj_id is already the linking row index. Determine system type based on linking row index. */
         const ROW_INDEX rowj((rowj_id < num_linking_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM, -1,
               get_linking_row_index(rowj_id), true);
         const rowlib::rowData& rowj_data = row_data[rj];

         /* if rowj has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(rowj)) {
            pairs_idx += (bucket.second - (i + 1));
            continue;
         }

         for (size_t j = i + 1; j < bucket.second; j++) {
            /* if at some point rowj was removed we have to get a new rowj */
            if (presolve_data.was_removed(rowj)) {
               pairs_idx += (bucket.second - j);
               break;
            }

            const int rk = row_index[j];
            const int rowk_id = row_data[rk].id;
            /* rowk_id is already the linking row index. Determine system type based on linking row index. */
            const ROW_INDEX rowk((rowk_id < num_linking_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM, -1,
                  get_linking_row_index(rowk_id), true);
            const rowlib::rowData& rowk_data = row_data[rk];

            if (!row_pair_parallel_flags[pairs_idx]) {
               pairs_idx++;
               continue;
            }

            /* if rowk has been removed in the meanwhile do not continue with it */
            if (presolve_data.was_removed(rowk)) {
               pairs_idx++;
               continue;
            }

            /* removing the offset from the singleton column index. */
            const int singletonj_offset = rowj_data.singletonnode == -1 ? offsets.back() : offsets[rowj_data.singletonnode];
            const int singletonk_offset = rowk_data.singletonnode == -1 ? offsets.back() : offsets[rowk_data.singletonnode];
            row_data[rj].singletoncol -= singletonj_offset;
            row_data[rk].singletoncol -= singletonk_offset;
            if (rowj.is_equality() && rowk.is_equality()) {
               if (row_contains_singleton_col(rowj_data) || row_contains_singleton_col(rowk_data))
                  two_nearly_parallel_equality_rows(rowj, rowk, rowj_data, rowk_data, infeasible);
               else
                  two_parallel_equality_rows(rowj, rowk, rowj_data, rowk_data, infeasible);
            }
            else if (rowj.is_inequality() && rowk.is_inequality()) {
               if (row_contains_singleton_col(rowj_data) && row_contains_singleton_col(rowk_data))
                  two_nearly_parallel_inequality_rows(rowj, rowk, rowj_data, rowk_data);
               else if (!row_contains_singleton_col(rowj_data) && !row_contains_singleton_col(rowk_data))
                  two_parallel_inequality_rows(rowj, rowk, rowj_data, rowk_data, infeasible);
            }
            else {
               assert((rowj.is_equality() && rowk.is_inequality()) || (rowj.is_inequality() && rowk.is_equality()));

               const ROW_INDEX& row_ineq = rowj.is_inequality() ? rowj : rowk;
               const ROW_INDEX& row_eq = rowj.is_equality() ? rowj : rowk;
               const rowlib::rowData& row_ineq_data = rowj.is_inequality() ? row_data[rj] : row_data[rk];
               const rowlib::rowData& row_eq_data = rowj.is_equality() ? row_data[rj] : row_data[rk];

               if (!row_contains_singleton_col(row_eq_data) && !row_contains_singleton_col(row_ineq_data))
                  parallel_equality_and_inequality_row(row_eq, row_ineq, row_eq_data, row_ineq_data, infeasible);
               else if (row_contains_singleton_col(row_eq_data) && !row_contains_singleton_col(row_ineq_data))
                  nearly_parallel_equality_and_inequality_row(row_eq, row_ineq, row_eq_data, row_ineq_data, infeasible);
            }
            /* adding on the offset so that other comparisons are still valid */
            row_data[rj].singletoncol += singletonj_offset;
            row_data[rk].singletoncol += singletonk_offset;

            /* if the problem is identified as infeasible, then no further processing is necessary */
            if (infeasible)
               return;

            pairs_idx++;
         }
      }
   }
}

/* given a start index, determines the end index of the bucket.
 * The bucket requires the support id and coefficient hash values to be the same.
 */
size_t StochPresolverParallelRows::get_bucket_end(const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data, size_t start) {
   assert(start >= 0 && start < row_data.size());
   int startrow = row_index[start];

   size_t end = start + 1;
   while (end < row_index.size()) {
      int endrow = row_index[end];
      if (row_data[startrow].supportid != row_data[endrow].supportid)
         break;

      end++;
   }

   return end;
}

size_t StochPresolverParallelRows::get_bucket_end(const std::vector<int>& row_index, const std::vector<int>& support_id, size_t start) {
   assert(start >= 0 && start < row_index.size());
   int startrow = row_index[start];

   size_t end = start + 1;
   while (end < row_index.size()) {
      int endrow = row_index[end];
      if (support_id[startrow] != support_id[endrow])
         break;

      end++;
   }

   return end;
}

/*
 * Per bucket in row_coefficients_hashtable, compare the containing rows and check if they are parallel.
 * If so, consider the different possible cases. If a row can be removed, the action is applied
 * to the original matrices (not the normalized copies).
 * @param start Start index of the bucket
 * @param end End index of the bucket (exclusive)
 * @param row_index Vector of row indices
 * @param row_data Vector of row data
 * @param node Node number (or -1 for parent blocks)
 * @param infeasible Reference to infeasibility flag
 * @param row_pair_parallel_flags Optional pointer to flags array for parallel pairs (nullptr if not checking only)
 * @param pairs_idx Optional pointer to pairs index counter (nullptr if not checking only)
 */
void StochPresolverParallelRows::compare_rows_in_bucket(size_t start, size_t end, const std::vector<int>& row_index,
      const std::vector<rowlib::rowData>& row_data, int node, bool& infeasible, std::vector<unsigned int>* row_pair_parallel_flags, int* pairs_idx) {
   assert(start >= 0);
   assert(start < end);
   assert(end <= row_data.size());

   if (row_data.size() == 0)
      return;

   const bool check_only = (row_pair_parallel_flags != nullptr);

   // Local pairs_idx if not provided
   int local_pairs_idx = 0;
   int& pairs_idx_ref = (pairs_idx != nullptr) ? *pairs_idx : local_pairs_idx;

   // computing the coefficient hashes for the rows in the bucket.
   std::vector<size_t> coeff_hashes(end - start, 0);

   auto set_flags_false = [&](size_t start_idx, size_t step) {
      if (check_only) {
         for (size_t idx = start_idx; idx < start_idx + step; idx++)
            (*row_pair_parallel_flags)[idx] = 0;
      }
   };

   bool removed = false;
   for (size_t i = start; i < end && !infeasible; i++) {
      const int coeffidxi = i - start;
      const int r1 = row_index[i];
      assert((size_t)r1 >= 0 && (size_t)r1 < row_data.size());
      const ROW_INDEX row1(get_row_system_type(row_data[r1]), node, get_row_index(row_data[r1]), row_data[r1].linking);

      /* if row1 has been removed in the meanwhile do not continue with it */
      if (presolve_data.was_removed(row1) || (check_only && removed)) {
         removed = false;

         /* setting all flags for the removed variable to false */
         if (check_only)
            set_flags_false(pairs_idx_ref, (end - (i + 1)));

         /* updating the pairs_idx */
         pairs_idx_ref += (end - (i + 1));
         continue;
      }

      /* computing the coefficient hash value if it hasn't been computed */
      if (coeff_hashes[coeffidxi] == 0)
         coeff_hashes[coeffidxi] = row_data[r1].coeff_hash_value();

      /* pairwise comparison between all rows in the bucket. */
      for (size_t j = i + 1; j < end && !infeasible; j++) {
         const int coeffidxj = j - start;
         /* if at some point row1 was removed we have to get a new row1 */
         if (presolve_data.was_removed(row1) || (check_only && (removed || !(*row_pair_parallel_flags)[pairs_idx_ref]))) {
            removed = false;

            /* setting all flags for the removed variable to false */
            if (check_only)
               set_flags_false(pairs_idx_ref, (end - j));

            /* updating the pairs_idx */
            pairs_idx_ref += (end - j);
            break;
         }

         const int r2 = row_index[j];
         assert((size_t)r2 >= 0 && (size_t)r2 < row_data.size());

         /* computing the coefficient hash value if it hasn't been computed */
         if (coeff_hashes[coeffidxj] == 0)
            coeff_hashes[coeffidxj] = row_data[r2].coeff_hash_value();

         /* we only compare the rows that have the same coefficient hash */
         if (coeff_hashes[coeffidxi] != coeff_hashes[coeffidxj]) {
            /* if the coeff_hashes are not equal, then the pair is not a candidate for removal. */
            if (check_only)
               (*row_pair_parallel_flags)[pairs_idx_ref] = 0;

            pairs_idx_ref++;
            continue;
         }

         const ROW_INDEX row2(get_row_system_type(row_data[r2]), node, get_row_index(row_data[r2]), row_data[r2].linking);
         assert(row_data[r2].id != row_data[r1].id);

         /* if row2 has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(row2) || (check_only && (removed || !(*row_pair_parallel_flags)[pairs_idx_ref]))) {
            removed = false;
            pairs_idx_ref++;
            continue;
         }

         removed = false;
         /* first checking whether the two rows are parallel. */
         if (check_rows_are_parallel(row_data[r1], row_data[r2])) {
            /* if a check is only being performed, then the parallel pairs are stored. */
            if (check_only) {
               (*row_pair_parallel_flags)[pairs_idx_ref] &= 1;
            }
            else {
               PIPSdebugMessage("Rows are parallel!");
               /* When two parallel rows are found, check if they are both =, both <=, or = and <= */
               if (row1.is_equality() && row2.is_equality()) {
                  /* check if one constraint contains a singleton variable */
                  if (row_contains_singleton_col(row_data[r1]) || row_contains_singleton_col(row_data[r2]))
                     two_nearly_parallel_equality_rows(row1, row2, row_data[r1], row_data[r2], infeasible);
                  else
                     two_parallel_equality_rows(row1, row2, row_data[r1], row_data[r2], infeasible);
               }
               else if (row1.is_inequality() && row2.is_inequality()) {
                  if (row_contains_singleton_col(row_data[r1]) && row_contains_singleton_col(row_data[r2]))
                     two_nearly_parallel_inequality_rows(row1, row2, row_data[r1], row_data[r2]);
                  else if (!row_contains_singleton_col(row_data[r1]) && !row_contains_singleton_col(row_data[r2]))
                     two_parallel_inequality_rows(row1, row2, row_data[r1], row_data[r2], infeasible);
               }
               else {
                  assert((row1.is_equality() && row2.is_inequality()) || (row1.is_inequality() && row2.is_equality()));

                  const ROW_INDEX& row_ineq = row1.is_inequality() ? row1 : row2;
                  const ROW_INDEX& row_eq = row1.is_equality() ? row1 : row2;
                  const rowlib::rowData& row_ineq_data = row1.is_inequality() ? row_data[r1] : row_data[r2];
                  const rowlib::rowData& row_eq_data = row1.is_equality() ? row_data[r1] : row_data[r2];

                  if (!row_contains_singleton_col(row_eq_data) && !row_contains_singleton_col(row_ineq_data))
                     parallel_equality_and_inequality_row(row_eq, row_ineq, row_eq_data, row_ineq_data, infeasible);
                  else if (row_contains_singleton_col(row_eq_data) && !row_contains_singleton_col(row_ineq_data))
                     nearly_parallel_equality_and_inequality_row(row_eq, row_ineq, row_eq_data, row_ineq_data, infeasible);
               }
            }

            /* if infeasibility is detected, we don't continue */
            if (infeasible)
               return;
         }
         else if (check_only) {
            (*row_pair_parallel_flags)[pairs_idx_ref] = 0;
         }

         pairs_idx_ref++;
      }
   }
}

/**
 * Compare two rowWithEntries rows if the normalized coefficients are the same, at the same
 * columns indices. If yes, return true. Else, return false.
 */
bool StochPresolverParallelRows::check_rows_are_parallel(const rowlib::rowData& row1, const rowlib::rowData& row2) const {
   assert(row1.id >= 0 && row2.id >= 0);
   if (row1.id == row2.id)
      return false;

   // ensuring that the lengths are equal. The hashing should have already verified this.
   assert(row1.get_length() == row2.get_length());

   // ensuring that the indices of the rows are identical. This should need to be checked, since the hashing should
   // already verify this.
   assert(row1 == row2);

   // checking whether the entries are the same.
   // TODO: consider running the loop with the smallest length first.
   return row1.has_same_coefficients(row2, limit_tol_compare_entries);
}

/** @brief Handles the case where two equality rows are parallel.
 *
 * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$:
 * - If \f$b_q = s \cdot b_r\f$: One row is redundant and can be removed.
 * - Otherwise: The problem is infeasible.
 *
 * @param row1 First equality row
 * @param row2 Second equality row
 * @param row1_data Normalized row data for row1
 * @param row2_data Normalized row data for row2
 * @param[out] infeasible Set to true if infeasibility is detected
 * @return true if reduction was successful, false otherwise
 */
bool StochPresolverParallelRows::two_parallel_equality_rows(
      const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData row2_data, bool& infeasible) const {
   assert(!row1.is_empty());
   assert(row1.is_equality());
   assert(!row2.is_empty());
   assert(row2.is_equality());
   assert(row1.is_node_valid(nChildren));
   assert(row2.is_node_valid(nChildren));
   assert_if_then_else(row1.is_linking_row(), row1.index() < num_linking_rows_eq, row1.index() < num_rows_eq);
   assert_if_then_else(row2.is_linking_row(), row2.index() < num_linking_rows_eq, row2.index() < num_rows_eq);

   PIPSdebugMessage("Found two parallel equality rows: %s and %s", to_string(row1).c_str(), to_string(row2).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row1);
   presolve_data.writeRowLocalToStreamDense(std::cout, row2);
#endif

   const auto [rhs1, dummy1] = presolve_data.get_bounds(row1);
   const auto [rhs2, dummy2] = presolve_data.get_bounds(row2);
   const double s = row1_data.factor / row2_data.factor;

   if (!PIPSisEQ(rhs1, rhs2 * s, limit_tol_compare_entries)) {
      infeasible_message(
            "Found parallel equality rows with non-compatible right hand sides", "StochPresolverParallelRows.C", "two_parallel_equality_rows");
      infeasible = true;
      return false;
   }

   /* one of the rows can be discarded */
   remove_redundant_parallel_row(row2, row1);
   return true;
}

/** @brief Handles the case where two equality rows are nearly parallel (differ by singleton variables).
 *
 * Nearly parallel rows become parallel after accounting for singleton variables. The singleton variables
 * are temporarily removed when computing row support and coefficient hashes. If \f$a_r \neq 0\f$ (where
 * \f$a_r\f$ is the coefficient of the singleton variable in row r), this method performs a substitution
 * for the singleton in r with the singleton in q. The bounds on the singleton in q can be tightened
 * based on the relationship between the rows. After the substitution, the rows are now parallel and
 * can be handled as such, with one row being removed as redundant.
 *
 * @param row1 First equality row
 * @param row2 Second equality row
 * @param row1_data Normalized row data for row1 (contains singleton information)
 * @param row2_data Normalized row data for row2 (contains singleton information)
 * @param[out] infeasible Set to true if infeasibility is detected
 * @return true if reduction was successful, false otherwise
 */
bool StochPresolverParallelRows::two_nearly_parallel_equality_rows(
      const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_equality() && row2.is_equality());

   PIPSdebugMessage("Found two parallel equality rows: %s and %s", to_string(row1).c_str(), to_string(row2).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row1);
   presolve_data.writeRowLocalToStreamDense(std::cout, row2);
#endif

   /* make sure that row2 contains the singleton variable, otherwise switch row1 and row2 */
   const ROW_INDEX& row_singleton = row_contains_singleton_col(row2_data) ? row2 : row1;
   const ROW_INDEX& row_other = row_contains_singleton_col(row2_data) ? row1 : row2;
   const rowlib::rowData& row_singleton_data = row_contains_singleton_col(row2_data) ? row2_data : row1_data;
   const rowlib::rowData& row_other_data = row_contains_singleton_col(row2_data) ? row1_data : row2_data;

   assert(row_contains_singleton_col(row_singleton_data));

   /* get the singleton columns (if existent) */
   const COL_INDEX col_singleton = get_row_singleton_col(row_singleton_data);
   const COL_INDEX col_other = get_row_singleton_col(row_other_data);

   assert(!col_singleton.is_empty());

   const double a_col_singleton = get_row_singleton_coeff(row_singleton_data);
   const double a_col_other = get_row_singleton_coeff(row_other_data);

   const double factor_other = row_other_data.factor;
   const double factor_singleton = row_singleton_data.factor;
   const auto [rhs_other, dummy_other] = presolve_data.get_bounds(row_other);
   const auto [rhs_singleton, dummy_singleton] = presolve_data.get_bounds(row_singleton);

   /* we swapped the rows so this would hold */
   assert(!PIPSisZero(a_col_singleton));

   /* we now can substitute the singleton column col2 out of the problem with x2 = t x1 + d where
    *    t = a_col1 / (s * a_col2)
    *    d = (b_row2 - b_row1/s)/a_col2
    */

   /* calculate t and d */
   const double s = factor_other / factor_singleton;
   const double t = a_col_other / (a_col_singleton * s);
   const double d = (rhs_singleton - rhs_other / s) / a_col_singleton;

   auto [xlow_col_singleton, xupp_col_singleton] = presolve_data.get_bounds(col_singleton);

   /* effectively tighten bounds of variable col2 */
   double xlow_new = INF_NEG;
   double xupp_new = INF_POS;

   /* no col_other singleton */
   if (!row_contains_singleton_col(row_other_data))
      assert(PIPSisZero(t));
   else {
      /* tighten the bounds of singleton variable x_1 (if existent) */

      /* calculate new bounds depending on the sign of t */
      const bool swapped = t < 0.0;
      if (swapped) {
         std::swap(xlow_col_singleton, xupp_col_singleton);
      }

      /* After swap: xlow_col_singleton holds upper bound if swapped, lower bound otherwise */
      /* Check appropriately: if swapped, check against INF_POS (upper bound), otherwise INF_NEG (lower bound) */
      if (swapped ? (xlow_col_singleton != INF_POS) : (xlow_col_singleton != INF_NEG))
         xlow_new = (xlow_col_singleton - d) / t;
      /* After swap: xupp_col_singleton holds lower bound if swapped, upper bound otherwise */
      /* Check appropriately: if swapped, check against INF_NEG (lower bound), otherwise INF_POS (upper bound) */
      if (swapped ? (xupp_col_singleton != INF_NEG) : (xupp_col_singleton != INF_POS))
         xupp_new = (xupp_col_singleton - d) / t;

      const auto [xlow_col_other, xupp_col_other] = presolve_data.get_bounds(col_other);

      if (xlow_col_other != INF_NEG)
         xlow_new = std::max(xlow_new, xlow_col_other);
      if (xupp_col_other != INF_POS)
         xupp_new = std::min(xupp_new, xupp_col_other);
   }

   /* tighten bounds of x1 */
   update_bounds_nearly_parallel_rows(row_other, row_singleton, col_other, col_singleton, xlow_new, xupp_new, t, d, s, infeasible);

   /* now variable substitution is possible */
   substitute_variable_nearly_parallel_rows(row_other, row_singleton, col_other, col_singleton, t, d, s);

   /* now row2 is redundant and can be discarded */
   remove_redundant_parallel_row(row_singleton, row_other);

   return true;
}

/** @brief Handles the case where two inequality rows are parallel.
 *
 * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$:
 * - If \f$s > 0\f$: Discard row r if \f$b_q \leq s \cdot b_r\f$
 * - If \f$s < 0\f$:
 *   * Discard row q if \f$b_q \geq s \cdot b_r\f$
 *   * Merge into ranged row \f$s \cdot b_r \leq A_{q \cdot} x \leq b_q\f$ if \f$b_q > s \cdot b_r\f$
 *   * Merge into equation \f$A_{q \cdot} x = b_q\f$ if \f$b_q = s \cdot b_r\f$
 *   * Infeasible if \f$b_q < s \cdot b_r\f$
 *
 * @param row1 First inequality row
 * @param row2 Second inequality row
 * @param row1_data Normalized row data for row1
 * @param row2_data Normalized row data for row2
 * @param[out] infeasible Set to true if infeasibility is detected
 * @return true if reduction was successful, false otherwise
 */
bool StochPresolverParallelRows::two_parallel_inequality_rows(
      const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());

   PIPSdebugMessage("Found two parallel inequality rows: %s and %s", to_string(row1).c_str(), to_string(row2).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row1);
   presolve_data.writeRowLocalToStreamDense(std::cout, row2);
#endif

   /* tighten bounds in original and normalized system */
   bool equality = false;
   tighten_original_bounds_of_row1(row1, row2, row1_data, row2_data, equality, infeasible);

   /* infeasibility could be detected when tightening bounds. If so, then we abort the row removal. */
   if (infeasible)
      return false;

   PIPSdebugMessage("Tightened %s. Removing %s", to_string(row1).c_str(), to_string(row2).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row1);
#endif

   /* delete row2 in the original system */
   remove_redundant_parallel_row(row2, row1);

   if (equality) {
      const auto [row1_lhs, row1_rhs] = presolve_data.get_bounds(row1);
      double new_bound = (row1_lhs + row1_rhs) / 2;

      auto new_row = presolve_data.append_row_to_system(SystemType::EQUALITY_SYSTEM, row1, new_bound, new_bound, 1.0);

      presolve_data.postsolver->notify_row_transformed_to_equality(row1, new_row, new_bound);
      presolve_data.remove_row(row1);
   }

   return true;
}

/** @brief Tightens the bounds of row1 based on the bounds of row2 when both are parallel inequalities.
 *
 * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$ where both q and r are inequalities, this method tightens the bounds
 * of row1 (q) based on the normalized bounds of row2 (r). The normalizing factor \f$s\f$ determines
 * how the bounds are combined.
 *
 * @param row1 First inequality row (bounds will be tightened)
 * @param row2 Second inequality row (used to tighten row1)
 * @param row1_data Normalized row data for row1
 * @param row2_data Normalized row data for row2
 * @param[out] infeasible Set to true if infeasibility is detected
 */
void StochPresolverParallelRows::tighten_original_bounds_of_row1(const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data,
      const rowlib::rowData& row2_data, bool& equality, bool& infeasible) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());

   assert(Dmat);
#ifndef NDEBUG
   const int row1_index = row1.index();
   const int row2_index = row2.index();
#endif

   assert_if_then_else(row1_data.linking, row1_index < num_linking_rows_ineq, row1_index < num_rows_ineq);
   assert_if_then_else(row2_data.linking, row2_index < num_linking_rows_ineq, row2_index < num_rows_ineq);

   equality = false;

   const double factor1 = row1_data.factor;
   const double factor2 = row2_data.factor;

   const double s = factor1 / factor2;
   assert(!PIPSisZero(s));

   const auto [row1_lhs, row1_rhs] = presolve_data.get_bounds(row1);
   const auto [row2_lhs, row2_rhs] = presolve_data.get_bounds(row2);
   const auto [row1_lhs_ind, row1_rhs_ind] = presolve_data.get_bound_indicators(row1);
   const auto [row2_lhs_ind, row2_rhs_ind] = presolve_data.get_bound_indicators(row2);

   double row2_check_rhs = INF_POS;
   double row2_check_lhs = INF_NEG;

   /* infeasibility check. This checks whether there is a violation between the lhs and rhs for the parallel inequality
    * rows. If s is negative, then we need to swap the rhs and  lhs, because one of the rows is negated when normalised.
    */
   if (s < 0.0) {
      row2_check_rhs = PIPSisZero(row2_lhs_ind) ? INF_POS : row2_lhs * s;
      row2_check_lhs = PIPSisZero(row2_rhs_ind) ? INF_NEG : row2_rhs * s;
   }
   else {
      row2_check_rhs = PIPSisZero(row2_rhs_ind) ? INF_POS : row2_rhs * s;
      row2_check_lhs = PIPSisZero(row2_lhs_ind) ? INF_NEG : row2_lhs * s;
   }

   if ((!PIPSisZero(row1_lhs_ind) && PIPSisLT(row2_check_rhs, row1_lhs, limit_tol_compare_entries)) ||
         (!PIPSisZero(row1_rhs_ind) && PIPSisLT(row1_rhs, row2_check_lhs, limit_tol_compare_entries))) {
      infeasible_message("Found incompatible row rhs/lhs", "StochPresolverParallelRows.C", "tighten_original_bounds_of_row1");
      infeasible = true;
      return;
   }

   double new_lhs = INF_NEG;
   double new_rhs = INF_POS;

   assert_iff(PIPSisZero(row2_lhs_ind), INF_NEG == row2_lhs);
   assert_iff(PIPSisZero(row2_rhs_ind), row2_rhs == INF_POS);

   if (s < 0.0) {
      /* s * row2 = row1; s < 0.0: max(s * rhs2, lhs1) <= row1 <= min(s * lhs2, rhs1) */

      /* Check whether row1's lhs must be updated: rhs2 != INF_POS and lhs1 < s * rhs2. */
      if (row2_rhs != INF_POS && (PIPSisZero(row1_lhs_ind) || PIPSisLT(row1_lhs, s * row2_rhs, limit_tol_compare_entries))) {
         new_lhs = s * row2_rhs;
      }

      /* Check whether row1's rhs must be updated: lhs2 != INF_NEG and s * lhs2 < rhs1 */
      if (row2_lhs != INF_NEG && (PIPSisZero(row1_rhs_ind) || PIPSisLT(s * row2_lhs, row1_rhs, limit_tol_compare_entries))) {
         new_rhs = s * row2_lhs;
      }
   }
   else {
      /* s * row2 = row1; s > 0.0: max(s * lhs2, lhs1) <= row1 <= min(s * rhs2, rhs1) */

      /* Check whether row1's lhs must be updated: lhs2 != INF_NEG and lhs1 < s * lhs2. */
      if (row2_lhs != INF_NEG && (PIPSisZero(row1_lhs_ind) || PIPSisLT(row1_lhs, s * row2_lhs, limit_tol_compare_entries))) {
         new_lhs = s * row2_lhs;
      }

      /* Check whether row1's rhs must be updated: rhs2 != INF_POS and s * rhs2 < rhs1 */
      if (row2_rhs != INF_POS && (PIPSisZero(row1_rhs_ind) || PIPSisLT(s * row2_rhs, row1_rhs, limit_tol_compare_entries))) {
         new_rhs = s * row2_rhs;
      }
   }

   assert(PIPSisLE(new_lhs, new_rhs, limit_tol_compare_entries));
   assert(!PIPSisZero(factor1 / factor2));

   /* if we have new info for the first row update its bounds */
   if (new_lhs != INF_NEG || new_rhs != INF_POS) {
      /* the updated lhs and rhs are max and min, respectively, of the (lhs, new_lhs) and (rhs, new_rhs). The updated
       * bounds are computed to determine if the inequality will become an equality constraint. If the row can be
       * converted to an equality, then this will be performed after the bounds are tightened
       */
      auto update_lhs = std::max(row1_lhs, new_lhs);
      auto update_rhs = std::min(row1_rhs, new_rhs);

      /* ensuring that the lhs and rhs are consistent for the bound tightening */
      if (!PIPSisLE(update_lhs, update_rhs)) {
         if (new_lhs != INF_NEG)
            new_lhs = update_rhs;
         if (new_rhs != INF_POS)
            new_rhs = update_lhs;
      }

      if (PIPSisEQ(update_lhs, update_rhs, limit_tol_compare_entries)) {
         equality = true;
      }

      tighten_row_bounds(row1, row2, new_lhs, new_rhs, factor1 / factor2);
   }
}

/** Returns the matrix coefficient of the singleton variable with index singleColIdx.
 * This index is possibly offset by num_linking_cols, if it is in a B- or D-block.
 * If singleColIdx == -1, then 0.0 is returned.
 */
double StochPresolverParallelRows::get_row_singleton_coeff(const rowlib::rowData& data) const {
   return data.singletoncoeff;
}

COL_INDEX StochPresolverParallelRows::get_row_singleton_col(const rowlib::rowData& data) const {
   const int col_index = data.singletoncol;
   const int col_offset = data.offset_nA;

   COL_INDEX col = COL_INDEX::EMPTY_COL();

   if (col_index != SingletonStatusNone) {
      col = COL_INDEX(data.singletonnode, col_index < col_offset ? col_index : col_index - col_offset);
   }

   return col;
}

bool StochPresolverParallelRows::row_contains_singleton_col(const rowlib::rowData& data) const {
   return data.singletoncol >= 0;
}

/** @brief Handles the case where one equality row and one inequality row are parallel.
 *
 * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$ where q is equality and r is inequality:
 * - If \f$s > 0\f$: Discard inequality if \f$b_q \leq s \cdot b_r\f$, infeasible if \f$b_q > s \cdot b_r\f$
 * - If \f$s < 0\f$: Discard inequality if \f$b_q \geq s \cdot b_r\f$, infeasible if \f$b_q < s \cdot b_r\f$
 *
 * @param row_eq Equality row
 * @param row_ineq Inequality row
 * @param roweq_data Normalized row data for equality row
 * @param rowineq_data Normalized row data for inequality row
 * @param[out] infeasible Set to true if infeasibility is detected
 * @return true if reduction was successful, false otherwise
 */
bool StochPresolverParallelRows::parallel_equality_and_inequality_row(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq,
      const rowlib::rowData& roweq_data, const rowlib::rowData rowineq_data, bool& infeasible) const {

   PIPSdebugMessage("Found parallel equality and inequality rows: %s and %s", to_string(row_eq).c_str(), to_string(row_ineq).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row_eq);
   presolve_data.writeRowLocalToStreamDense(std::cout, row_ineq);
#endif

   const double s = roweq_data.factor / rowineq_data.factor;

   auto [ineq_lhs, ineq_rhs] = presolve_data.get_bounds(row_ineq);
   const auto [eq_rhs, dummy] = presolve_data.get_bounds(row_eq);
   auto [ineq_lhs_ind, ineq_rhs_ind] = presolve_data.get_bound_indicators(row_ineq);

   /* if s is negative, this means that the factors for the two rows are of different signs. As such, it is necessary to
    * swap the left and right hand sides of the inequality so that the comparisons are correct w.r.t to the factors.
    */
   if (s < 0.0) {
      std::swap(ineq_lhs, ineq_rhs);
      std::swap(ineq_lhs_ind, ineq_rhs_ind);
   }

   /* check for infeasibility. If there is a conflict between the equality bound and the inequality bound, this would
    * indicate that the problem is infeasible. It is necessary to multiple the inequality bounds by s to normalise them with the equality bounds.
    */
   if (!PIPSisZero(ineq_lhs_ind) && PIPSisLT(eq_rhs, ineq_lhs * s, limit_tol_compare_entries)) {
      infeasible_message("Found parallel inequality and equality rows where rhs/lhs do not match", "StochPresolverParallelRows.C",
            "parallel_equality_and_inequality_row");
      infeasible = true;
   }
   if (!PIPSisZero(ineq_rhs_ind) && PIPSisLT(ineq_rhs * s, eq_rhs, limit_tol_compare_entries)) {
      infeasible_message("Found parallel inequality and equality rows where rhs/lhs do not match", "StochPresolverParallelRows.C",
            "parallel_equality_and_inequality_row");
      infeasible = true;
   }

   if (infeasible)
      return false;

   /* remove the inequality row from the system */
   remove_redundant_parallel_row(row_ineq, row_eq);

   return true;
}

/** @brief Handles the case where two inequality rows are nearly parallel (both contain singleton variables).
 *
 * Both rows q and r contain singleton variables, where the singleton in row q is \f$x_1\f$ and the singleton
 * in row r is \f$x_2\f$. The singleton variables are temporarily removed when computing row support and
 * coefficient hashes to identify the parallel relationship. This method performs variable aggregation to
 * eliminate one singleton variable and then removes the redundant row.
 *
 * The reduction requires the following conditions to be satisfied:
 * - \f$s > 0\f$ (the scaling factor between the rows)
 * - \f$b_q = s \cdot b_r\f$ (the right-hand sides are proportional)
 * - \f$a_q \cdot l_1 = s \cdot a_r \cdot l_2\f$ (lower bounds on singletons are proportional, where
 *   \f$l_1\f$ is the lower bound on singleton \f$x_1\f$ in row q and \f$l_2\f$ is the lower bound on
 *   singleton \f$x_2\f$ in row r)
 * - \f$a_q \cdot u_1 = s \cdot a_r \cdot u_2\f$ (upper bounds on singletons are proportional, where
 *   \f$u_1\f$ is the upper bound on singleton \f$x_1\f$ in row q and \f$u_2\f$ is the upper bound on
 *   singleton \f$x_2\f$ in row r)
 *
 * If these conditions are met, it is possible to aggregate \f$x_2 = x_1 \cdot (a_q / (s \cdot a_r))\f$
 * and discard row r.
 *
 * @param row1 First inequality row
 * @param row2 Second inequality row
 * @param row1_data Normalized row data for row1 (contains singleton information)
 * @param row2_data Normalized row data for row2 (contains singleton information)
 * @return true if reduction was successful, false otherwise
 */
bool StochPresolverParallelRows::two_nearly_parallel_inequality_rows(
      const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_inequality());
   assert(row2.is_inequality());

   assert(row_contains_singleton_col(row1_data));
   assert(row_contains_singleton_col(row2_data));

   assert(!PIPSisZero(row2_data.factor));

   PIPSdebugMessage("Found two parallel inequality rows: %s and %s", to_string(row1).c_str(), to_string(row2).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row1);
   presolve_data.writeRowLocalToStreamDense(std::cout, row2);
#endif

   /* s > 0 */
   const double factor1 = row1_data.factor;
   const double factor2 = row2_data.factor;
   const double s = factor1 / factor2;

   /* for the nearly parallel inequality row case it is a requirement that the factor is positive */
   if (s < 0.0)
      return false;

   const COL_INDEX col1 = get_row_singleton_col(row1_data);
   const COL_INDEX col2 = get_row_singleton_col(row2_data);
   assert(!col1.is_empty());
   assert(!col2.is_empty());

   /* a_col1 != 0.0, a_col2 != 0.0 */
   const double a_col1 = get_row_singleton_coeff(row1_data);
   const double a_col2 = get_row_singleton_coeff(row2_data);

   if (PIPSisZero(a_col1) || PIPSisZero(a_col2))
      return false;

   /* getting the bounds */
   const auto [row1_lhs, row1_rhs] = presolve_data.get_bounds(row1);
   const auto [row2_lhs, row2_rhs] = presolve_data.get_bounds(row2);
   const auto [row1_lhs_ind, row1_rhs_ind] = presolve_data.get_bound_indicators(row1);
   const auto [row2_lhs_ind, row2_rhs_ind] = presolve_data.get_bound_indicators(row2);

   /* clow_row1 = clow_row2 && clow_row1 = clow_row2 */
   if (!PIPSisEQ(row1_lhs_ind, row2_lhs_ind) || !PIPSisEQ(row1_rhs_ind, row2_rhs_ind))
      return false;
   if (!PIPSisZero(row1_lhs_ind) && !PIPSisEQ(row1_lhs, PIPSisZero(row2_lhs_ind) ? INF_NEG : row2_lhs * s))
      return false;
   if (!PIPSisZero(row1_rhs_ind) && !PIPSisEQ(row1_rhs, PIPSisZero(row2_rhs_ind) ? INF_POS : row2_rhs * s))
      return false;

   /* c_1 * c_2 >= 0 */
   const double c1 = presolve_data.get_objective(col1);
   const double c2 = presolve_data.get_objective(col2);

   if (PIPSisLT(c1 * c2, 0.0))
      return false;

   /* lower and upper bounds matching */
   const auto [col1_lower, col1_upper] = presolve_data.get_bounds(col1);
   const auto [col2_lower, col2_upper] = presolve_data.get_bounds(col2);
   const auto [col1_lower_ind, col1_upper_ind] = presolve_data.get_bound_indicators(col1);
   const auto [col2_lower_ind, col2_upper_ind] = presolve_data.get_bound_indicators(col2);

   /* a_col1 * xlow_col1 = s * a_col2 * xlow_col2 */
   if (!PIPSisEQ(col1_lower_ind, col2_lower_ind))
      return false;
   if (!PIPSisZero(col1_lower_ind) && !PIPSisEQ(a_col1 * col1_lower, PIPSisZero(col2_lower_ind) ? INF_NEG : s * a_col2 * col2_lower))
      return false;

   /* a_col1 * xupp_col1 = s * a_col2 * xupp_col2 */
   if (!PIPSisEQ(col1_upper_ind, col2_upper_ind))
      return false;
   if (!PIPSisZero(col1_upper_ind) && !PIPSisEQ(a_col1 * col1_upper, PIPSisZero(col2_upper_ind) ? INF_POS : s * a_col2 * col2_upper))
      return false;

   /* aggregate x_2: adapt objectiveCost(x_1) */
   assert(!PIPSisZero(s * a_col2));
   const double t = a_col1 / (s * a_col2);

   /* variable can be substituted */
   substitute_variable_nearly_parallel_rows(row1, row2, col1, col2, t, 0.0, s);

   /* row2 is now redundant */
   remove_redundant_parallel_row(row2, row1);

   return true;
}

/** @brief Handles the case where one equality row and one inequality row are nearly parallel.
 *
 * The equality row q contains a singleton variable, and there is a parallel inequality row r.
 * The singleton variable is temporarily removed when computing row support and coefficient hashes
 * to identify the parallel relationship. This method tightens the bounds on the singleton variable
 * in row q based on the inequality constraint in row r. After the bound tightening, the inequality
 * row r is redundant and can be removed.
 *
 * @param row_eq Equality row (contains singleton variable)
 * @param row_ineq Inequality row
 * @param row_data_eq Normalized row data for equality row (contains singleton information)
 * @param row_data_ineq Normalized row data for inequality row
 * @param[out] infeasible Set to true if infeasibility is detected
 * @return true if reduction was successful, false otherwise
 */
bool StochPresolverParallelRows::nearly_parallel_equality_and_inequality_row(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq,
      const rowlib::rowData& row_data_eq, const rowlib::rowData& row_data_ineq, bool& infeasible) const {
   assert(row_contains_singleton_col(row_data_eq));
   assert(!row_contains_singleton_col(row_data_ineq));

   PIPSdebugMessage("Found nearly parallel equality and inequality row: %s and %s", to_string(row_eq).c_str(), to_string(row_ineq).c_str());
#ifdef PIPS_DEBUG
   presolve_data.writeRowLocalToStreamDense(std::cout, row_eq);
   presolve_data.writeRowLocalToStreamDense(std::cout, row_ineq);
#endif

   // TODO - don't do anything if a_col is far too small...
   /* compute the new variable bounds for row_eq */
   const COL_INDEX col = get_row_singleton_col(row_data_eq);
   const double a_col = get_row_singleton_coeff(row_data_eq);

   assert(!col.is_empty());
   assert(!PIPSisZero(a_col));

   const double factor1 = row_data_eq.factor;
   const double factor2 = row_data_ineq.factor;
   const double s = factor1 / factor2;
   const double faq = s * a_col;

   assert(faq != 0.0);

   double col_lower_new = INF_NEG;
   double col_upper_new = INF_POS;

   const auto [row_ineq_lhs, row_ineq_rhs] = presolve_data.get_bounds(row_ineq);
   const auto [row_ineq_lhs_ind, row_ineq_rhs_ind] = presolve_data.get_bound_indicators(row_ineq);
   const auto [col_lower, col_upper] = presolve_data.get_bounds(col);
   const auto [row_eq_rhs, dummy] = presolve_data.get_bounds(row_eq);
   (void)dummy;

   if (0 < faq) {
      if (!PIPSisZero(row_ineq_lhs_ind))
         col_upper_new = (row_eq_rhs - row_ineq_lhs * s) / a_col;
      if (!PIPSisZero(row_ineq_rhs_ind))
         col_lower_new = (row_eq_rhs - row_ineq_rhs * s) / a_col;
   }
   else if (faq < 0) {
      if (!PIPSisZero(row_ineq_rhs_ind))
         col_upper_new = (row_eq_rhs - row_ineq_rhs * s) / a_col;
      if (!PIPSisZero(row_ineq_lhs_ind))
         col_lower_new = (row_eq_rhs - row_ineq_lhs * s) / a_col;
   }

   if (col_lower < col_lower_new || col_upper_new < col_upper)
      update_bounds_nearly_parallel_rows(row_eq, row_ineq, col, COL_INDEX(), col_lower_new, col_upper_new, INF_POS, INF_POS, s, infeasible);

   remove_redundant_parallel_row(row_ineq, row_eq);

   return true;
}

/* a singleton variable is substituted out of the problem and then it's original row can be removed from the problem */
void StochPresolverParallelRows::substitute_variable_nearly_parallel_rows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1,
      const COL_INDEX& col2, double scalar, double translation, double parallelity) const {
   assert(!row1.is_empty() && !row2.is_empty());
   assert_if_then(col1.is_empty(), row1.is_equality());
   assert(!col2.is_empty());
   assert(row1.node() == row2.node());
   assert_if_then(row1.is_inequality(), PIPSisZero(translation));

   // TODO: track row
   const double obj_col1 = !col1.is_empty() ? presolve_data.get_objective(col1) : INF_POS;
   const double obj_col2 = presolve_data.get_objective(col2);

   const auto [lb_col2, ub_col2] = presolve_data.get_bounds(col2);

   const double coeff_col1 = !col1.is_empty() ? presolve_data.getRowCoeff(row1, col1) : 0.0;
   const double coeff_col2 = presolve_data.getRowCoeff(row2, col2);

   presolve_data.getPostsolver().notifyNearlyParallelRowSubstitution(
         row1, row2, col1, col2, scalar, translation, obj_col1, obj_col2, lb_col2, ub_col2, coeff_col1, coeff_col2, parallelity);

   /* adapt the objective vector and the row2 */
   const double val_offset = translation * obj_col2;
   const double change_obj_var1 = scalar * obj_col2;

   bool col1_at_root = col1.is_empty() ? false : (col1.is_linking_col() && row1.node() == -1);
   bool col2_at_root = (col2.is_linking_col() && row1.node() == -1);

   /* add col1 with coefficient scalar * coeff_col2 to row */
   if (!col1.is_empty()) {
      const double coeff_col1_row2 = scalar * coeff_col2;
      presolve_data.addCoeffColToRow(coeff_col1_row2, col1, row2);
   }

   /* remove old entry from matrix */
   const double offset = translation * coeff_col2;

   presolve_data.getSparseGenMatrix(row2, col2)->removeEntryAtRowCol(row2.index(), col2.index());
   presolve_data.reduceNnzCounterRowBy(row2, 1, false);
   presolve_data.reduceNnzCounterColumnBy(col2, 1, col2_at_root);

   /* adjust right hand side / left hand side by -d * coeff_col2 */
   if (row2.is_inequality()) {
      assert(PIPSisZero(offset));
   }
   else
      getSimpleVecFromRowStochVec(*presolve_data.getPresProb().equality_rhs, row2) -= offset;

   if (!col1.is_empty()) {
      presolve_data.change_objective_coefficient(col1, change_obj_var1, col1_at_root);
      presolve_data.change_objective_offset(val_offset, !col1.is_linking_col() || col1_at_root);
   }

   presolve_data.change_objective_coefficient(col2, -presolve_data.get_objective(col2), col2_at_root);
}

/* tighten bounds of singleton column col1 in row implied via singleton column col2 in row2 */
void StochPresolverParallelRows::update_bounds_nearly_parallel_rows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1,
      const COL_INDEX& col2, double lb_new, double ub_new, double scalar, double translation, double parallel_factor, bool& infeasible) const {
   // TODO track row and col.. we can only perform the reduction if both rows are linking or neither are linking

   assert(!row1.is_empty());
   assert(!row2.is_empty());
   /* we can only perform the reduction if both rows are linking or neither are linking */
   assert(row1.is_linking_row() == row2.is_linking_row());
   assert(row1.is_equality());
   assert(!presolve_data.was_removed(row1));
   assert(!presolve_data.was_removed(row2));

   assert_if_then(row2.is_inequality(), !col1.is_empty() && col2.is_empty() && scalar == INF_POS && translation == INF_POS);
   assert_if_then(row2.is_equality(), !col2.is_empty());
   assert(row1.node() == row2.node());
   assert_if_then(!col1.is_empty(), !presolve_data.was_removed(col1));
   assert_if_then(!col2.is_empty(), !presolve_data.was_removed(col2));

   if (lb_new == INF_NEG && ub_new == INF_POS)
      return;

   const auto [lb1, ub1] = !col1.is_empty() ? presolve_data.get_bounds(col1) : std::make_pair(INF_NEG, INF_POS);

   if (lb_new < lb1 && ub1 < ub_new)
      return;

   PIPSdebugMessage("Tightening singleton %s [%g, %g] to [%g, %g] (in %s), implied by %s and singleton %s", to_string(col1).c_str(), lb1, ub1, lb_new,
         ub_new, to_string(row1).c_str(), to_string(row2).c_str(), to_string(col2).c_str());

   const auto [lb2, ub2] = !col2.is_empty() ? presolve_data.get_bounds(col2) : std::make_pair(INF_NEG, INF_POS);

   /* one of the bounds has to be a tightening one */
   assert(PIPSisLE(lb1, lb_new, limit_tol_compare_entries) || PIPSisLE(ub_new, ub1, limit_tol_compare_entries));

   const double coef1 = !col1.is_empty() ? presolve_data.getRowCoeff(row1, col1) : 0.0;
   const double coef2 = !col2.is_empty() ? presolve_data.getRowCoeff(row2, col2) : 0.0;

   assert_if_then(!col2.is_empty(), !PIPSisZero(coef2));

   auto [lhs1, rhs1] = presolve_data.get_bounds(row1);
   auto [lhs2, rhs2] = presolve_data.get_bounds(row2);
   if (row2.is_equality()) {
      lhs1 = 0.0;
      rhs1 = 0.0;
      lhs2 = 0.0;
      rhs2 = 0.0;
   }

   // assert_if_then(!presol_has_row_lhs(row2), lhs2 == INF_NEG);
   // assert_if_then(!presol_has_row_rhs(row2), rhs2 == INF_POS);

   presolve_data.getPostsolver().notifyNearlyParallelRowBoundsTightened(
         row1, row2, col1, col2, lb1, ub1, lb2, ub2, coef1, coef2, scalar, translation, parallel_factor, rhs1, lhs2, rhs2);

   /* adjust bounds and remove inequality row */
   bool is_infeasible = false;
   bool _;
   if (lb_new > lb1) {
      bool is_infeasible_lb;
      /* Changes to linking columns are only synchronized when detected at the root node. All other changes need to be buffered. */
      presolve_data.update_bound(col1, lb_new, BoundChangeType::LOWER, false, _, is_infeasible_lb);
      if (col1.is_linking_col() && row1.node() != -1)
         presolve_data.mark_linking_var_bounds_outdated();
      is_infeasible = is_infeasible || is_infeasible_lb;
   }

   if (ub_new < ub1) {
      bool is_infeasible_ub;
      /* Changes to linking columns are only synchronized when detected at the root node. All other changes need to be buffered. */
      presolve_data.update_bound(col1, ub_new, BoundChangeType::UPPER, false, _, is_infeasible_ub);

      if (col1.is_linking_col() && row1.node() != -1)
         presolve_data.mark_linking_var_bounds_outdated();

      is_infeasible = is_infeasible || is_infeasible_ub;
   }

   if (is_infeasible) {
      infeasible_message("Detected infeasible bound!", "StochPresolverParallelRows.C", "update_bounds_nearly_parallel_rows");
      infeasible = true;
   }
}

/** @brief Removes a redundant row that is parallel to another row.
 *
 * This function removes a row that has been identified as redundant because it is parallel
 * (or nearly parallel) to another row in the system. The row is removed from the presolve
 * data structure, and the postsolver is notified so that the reduction can be reversed
 * during postsolve if needed.
 *
 * The function assumes that rm_row and par_row are parallel rows, where rm_row is redundant
 * and can be safely removed while par_row is kept. Presolve statistics are automatically
 * updated when the row is removed.
 *
 * @param rm_row The redundant row to be removed (must be parallel to par_row)
 * @param par_row The parallel row that is kept in the system
 */
void StochPresolverParallelRows::remove_redundant_parallel_row(const ROW_INDEX& rm_row, const ROW_INDEX& par_row) const {
   assert(!rm_row.is_empty());
   assert(!par_row.is_empty());
   assert(!presolve_data.was_removed(rm_row));
   assert(!presolve_data.was_removed(par_row));

   /* Presolve statistics are updated in remove_row. */

   if (presolve_data.postsolver) {
      const auto [lhs_row1, rhs_row1] = presolve_data.get_bounds(rm_row);
      const auto [lhs_ind_row1, rhs_ind_row1] = presolve_data.get_bound_indicators(rm_row);

#ifndef NDEBUG
      // TODO : assert that rows are actually parallel...
#endif
      presolve_data.postsolver->notifyRedundantRow(
            rm_row, lhs_ind_row1, rhs_ind_row1, lhs_row1, rhs_row1, presolve_data.getSystemMatrix(rm_row.system_type()));
      assert(presolve_data.was_removed(rm_row));
   }

   if (presolve_data.isTrackedRow(rm_row)) {
      std::cout << "TRACKING_ROW: removal of tracked row as parallel and redundant row to " << par_row << "\n";
      presolve_data.writeRowLocalToStreamDense(std::cout, rm_row);
      presolve_data.writeRowLocalToStreamDense(std::cout, par_row);
   }

   presolve_data.remove_row(rm_row);
}

/** @brief Tightens the bounds of row1 based on the parallel relationship with row2.
 *
 * Given two parallel inequality rows where row1 = factor * row2, this function tightens
 * the left-hand side (lhs) and right-hand side (rhs) bounds of row1 based on the bounds
 * of row2 and the scaling factor. The new bounds (lhs_new, rhs_new) are computed from
 * the parallel row relationship and applied to row1.
 *
 * The function handles both linking rows and block rows. For linking rows, it is critical
 * that all MPI processes perform the bound tightening simultaneously to maintain consistency
 * across the distributed system. Both rows must be either linking rows or block rows (not mixed).
 *
 * The bound tightening is performed by taking the intersection of the original bounds of row1
 * and the new bounds computed from row2. If the new bounds result in lhs == rhs (within tolerance),
 * the row effectively becomes an equality constraint, though this conversion is handled separately
 * by the caller.
 *
 * @param row1 The row whose bounds will be tightened (must be an inequality row)
 * @param row2 The parallel row used to compute new bounds for row1 (must be an inequality row)
 * @param lhs_new The new left-hand side bound for row1 (may be INF_NEG if no tightening)
 * @param rhs_new The new right-hand side bound for row1 (may be INF_POS if no tightening)
 * @param factor The scaling factor such that row1 = factor * row2
 */
void StochPresolverParallelRows::tighten_row_bounds(
      const ROW_INDEX& row1, const ROW_INDEX& row2, double lhs_new, double rhs_new, double factor) const {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_node_valid(nChildren) && row2.is_node_valid(nChildren));
   assert_if_then(row1.is_linking_row() && row2.is_linking_row(), PIPS_MPIisValueEqual(row1.index()) && PIPS_MPIisValueEqual(row2.index()));
   assert(row1.is_linking_row() == row2.is_linking_row());
   assert(row1.node() == row2.node());
   assert(row1.is_inequality());
   assert(row2.is_inequality());
   assert(INF_NEG < lhs_new || rhs_new < INF_POS);
   assert(!presolve_data.was_removed(row1));
   assert(!presolve_data.was_removed(row2));
   assert(PIPSisLE(lhs_new, rhs_new));

   if (presolve_data.isTrackedRow(row1)) {
      std::cout << "TRACKING_ROW: before RHS LHS adjustment\n";
      presolve_data.writeRowLocalToStreamDense(std::cout, row1);
   }

   const auto [lhs, rhs] = presolve_data.get_bounds(row1);

   assert(PIPSisLE(std::max(lhs, lhs_new), std::min(rhs, rhs_new)));

   assert_if_then(lhs_new != INF_NEG, PIPSisLT(lhs, lhs_new));
   assert_if_then(rhs_new != INF_POS, PIPSisLT(rhs_new, rhs));

   if (presolve_data.postsolver)
      presolve_data.postsolver->notifyParallelRowsBoundsTightened(row1, row2, lhs, rhs, lhs_new, rhs_new, factor);

   const auto update_lhs = lhs_new != INF_NEG ? lhs_new : lhs;
   const auto update_rhs = rhs_new != INF_POS ? rhs_new : rhs;

   presolve_data.change_row_rhs(row1, update_lhs, update_rhs);

   if (presolve_data.isTrackedRow(row1)) {
      std::cout << "TRACKING_ROW: after RHS LHS adjustment\n";
      presolve_data.writeRowLocalToStreamDense(std::cout, row1);
   }
}
