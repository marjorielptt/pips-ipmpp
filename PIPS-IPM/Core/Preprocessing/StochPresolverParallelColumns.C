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
 */

// #define PIPS_DEBUG
#include <cstdint>
#include <memory>
#include <numeric>

#include "PresolveData.h"
#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "StochPresolverParallelColumns.h"
#include "PIPSIPMppOptions.h"
#include "DistributedVectorUtilities.h"
#include "SystemType.hpp"

StochPresolverParallelColumns::StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb),
      limit_tol_compare_entries(pipsipmpp_options::get_double_parameter("PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES")) {
}

StochPresolverParallelColumns::~StochPresolverParallelColumns() {
}

/** The presolve routine assumes that all columns are in their respective blocks. This methods first identifies parallel block
 * columns to remove, then the parallel linking columns are detected.
 */
PresolveStatus StochPresolverParallelColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;

   bool infeasible = false;
   bool unbounded = false;

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << "\n";
      std::cout << "--- Before parallel column presolving:" << "\n";
   }
   countRowsCols();
#endif

   /* first hash support of all columns then per hashbucket hash coeffs to find (nearly) parallel columns */
   int n_removed_run = 0;

   /* investigate the block and linking row matrices to identify parallel columns. This doesn't include the linking
    * columns, since these are processed separately. Also, there are no linking columns that will be parallel to the
    * block columns. If they are, these should be moved in the permutation presolver.
    */
   int n_block_cols_removed = 0;
   preprocess_parallel_block_columns(n_block_cols_removed, infeasible, unbounded);

   /* investigating the linking columns matrices to identify parallel columns */
   int n_linking_cols_removed = 0;
   preprocess_parallel_linking_columns(n_linking_cols_removed, infeasible, unbounded);

   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceObjOffset();

   PIPS_MPIgetSumInPlace(n_block_cols_removed, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(unbounded, MPI_COMM_WORLD);

   n_removed_run = n_block_cols_removed + n_linking_cols_removed;

   statistics.num_fixed_cols += n_removed_run;
   if (n_removed_run)
      status = PresolveStatus::SUCCESS;

   if (infeasible)
      status = PresolveStatus::INFEASIBLE;
   else if (unbounded)
      status = PresolveStatus::UNBOUNDED;

   if (my_rank == 0 && verbosity > 1)
      std::cout << "\tRemoved columns during parallel columns detection: " << n_removed_run << "\n";
   else if (my_rank == 0 && verbosity == 1)
      std::cout << "ParCol:\t removed " << n_removed_run << " columns\n";

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1)
      std::cout << "--- After parallel column presolving:\n";
   countRowsCols();
   if (my_rank == 0 && verbosity > 1)
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
#endif

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return status;
}

/* investigating the block and linking row matrices for parallel columns. These are the (B, Bl) and (D, Dl) matrix pairs.
 *
 * The linking columns are not considered in this method, since they are processed separately.
 */
void StochPresolverParallelColumns::preprocess_parallel_block_columns(int& n_removed_run, bool& infeasible, bool& unbounded) {
   col_hashtable col_support_hashtable;
   std::vector<int> col_index;
   std::vector<collib::colData> col_data;

   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* sets pointers to the objective coefficients and the matrices that are relevant for the presolve */
         set_matrix_and_objective_pointers(node);

         col_support_hashtable.clear();
         col_data.clear();
         col_index.clear();

         assert(BmatTrans);
         assert(BlmatTrans);
         assert(DmatTrans);
         assert(DlmatTrans);

         col_support_hashtable.reserve(BmatTrans->n_rows());
         col_data.reserve(BmatTrans->n_rows());
         col_index.reserve(BmatTrans->n_rows());

         /* inserting all columns in to the support hash table */
         insert_columns_into_hashtable(
               col_support_hashtable, col_data, col_index, BmatTrans, BlmatTrans, DmatTrans, DlmatTrans, currNnzColChild, objective_gradient);
         assert(static_cast<int>(col_data.size()) <= nA);

         /* sorting the column indices w.r.t. the support id and the index hashes */
         std::sort(col_index.begin(), col_index.end(), [&](int a, int b) {
            return col_data[a].supportid < col_data[b].supportid || (col_data[a].supportid == col_data[b].supportid && a < b);
         });

         size_t start = 0;
         int _;
         while (start < col_index.size()) {
            size_t end = get_bucket_end(col_index, col_data, start);
            assert(end <= col_index.size());

            /* we are only interested in buckets with at least 2 elements */
            if (end - start >= 2) {
               /* Compare the columns in the bucket */
               compare_columns_in_bucket(start, end, col_index, col_data, nullptr, n_removed_run, node, infeasible, unbounded, _);
            }

            start = end;
         }

         if (infeasible || unbounded)
            break;
      }
   }
}

/** Investigates the linking columns to identify those that are parallel. This process has the following steps:
 *  1. for each block, store the column coefficients and row indices. This will just store the block level data. The
 *  scaling factors are initially set to 1.0 and the row offsets are collected separately. We require row offsets so
 *  that the row indices per block are correct when considering the full linking column
 *  2. A global support hash is computed by performing an XOR on the support hash for all block support hashes. An XOR
 *  reduction is performed to synchronise the global hash across all processes. The global support hash is used to
 *  identify columns that have the same support. These columns are then checked whether their coefficients are parallel.
 *  3. identify the globally parallel columns by checking whether the columns with the same support are parallel within
 *  each block. The check stores a flag to indicate if a column is parallel in a block. If it is not parallel in at
 *  least one block, then the column is marked as not parallel. A logical AND reduction is performed to synchronise the
 *  parallel column pairs across all processes.
 *  4. Given the pairs of columns identified as globally parallel, remove them from the problem.
 *
 *  NOTE: the column data, factors and offsets are stored by node. The indices are different to the normal use in PIPS.
 *  Indices {0, ..., nChildren - 1} identify the blocks A_0 (C_0), A_1 (C_1), ... A_(nChildren - 1) (C_(nChildren - 1)). Then the indices nChildren
 * and nChildren + 1 correspond to blocks B_0 and BL_0 respectively. The indices are used in this way because we collect the column data, factors and
 * offsets from blocks B_0 and BL_0 after collecting all children blocks. Also, for the correctness of the algorithm, it doesn't matter which order
 * the data is collected, because it is only necessary to ensure a column is locally parallel in all block to identify the column as globally
 * parallel.
 *
 *  NOTE: there are synchronisation points in this method, collect_linking_columns_data_and_offset and
 *  identify_identical_support_columns. This is for the factors, offsets and column_pair_parallel_flags.
 */
void StochPresolverParallelColumns::preprocess_parallel_linking_columns(int& n_removed_run, bool& infeasible, bool& unbounded) {
   const int n_linking_vars = presolve_data.n_linking_vars();
   if (n_linking_vars == 0)
      return;

   /* a convenience variable to store the number of matrices that contain linking variables. This is B-1, BL-1, then A0 ... AN-1
    */
   int num_matrices = nChildren + 2;

   std::vector<std::vector<collib::colData>> col_data(num_matrices);

   /* storage of the factors for the for each of the linking columns */
   std::vector<MpiIntDouble> factors(n_linking_vars, {num_matrices + 1, 0.0});

   /* storing the number of rows in the A and C matrix as an offset to ensure that we have unique row indices for each
    * block. The offsets are stored in a single vector, offsets for A are {0, ..., num_matrices - 1} and the offsets for
    * C are {num_matrices, ..., 2*num_matrices - 1}.
    */
   std::vector<int> offsets(2 * num_matrices, -1);

   /* stores the length and offset for each column in each node. */
   collect_linking_columns_data_and_offset(col_data, factors, offsets, num_matrices);

   /* the offset must be a partial sum of all preceding offsets. This is so that the stored indices are correct w.r.t to
    * the matrix that they belong to.
    */
   std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

   /* identifies the columns with identical support by computing global hashes for the linking columns. First, the local hashes are computed. Then an
    * XOR reduction is performed on the local hashes to compute a global hash. The global hashes are inserted into a hash table for identify the
    * columns with identical support.
    *
    * The support_id vector stores a mapping from index i to the column index that has the same support. The
    * construction of this vector is that if i has the same support as j, then support_id[i] = j. It holds that j < i.
    * The col_index is a vector to help with sorting and indexing the col_data array. The col_index is sorted w.r.t to
    * the support_id, so that the indices with the same support are collected together.
    */
   std::vector<int> support_id;
   std::vector<int> col_index;

   support_id.reserve(n_linking_vars);
   col_index.reserve(n_linking_vars);
   identify_identical_support_columns(col_data, col_index, support_id, offsets, num_matrices);

   /* sorting the column indices w.r.t. the support id */
   std::sort(col_index.begin(), col_index.end(),
         [&](int a, int b) { return support_id[a] < support_id[b] || (support_id[a] == support_id[b] && a < b); });

   int total_pairs = 0;
   std::vector<std::pair<size_t, size_t>> buckets;

   /* storing the buckets for the linking columns with the same support id */
   get_linking_column_buckets(col_index, support_id, buckets, total_pairs);

   /* if we don't find any columns with the same support id, then we exit. */
   if (total_pairs == 0)
      return;

   /* given the set of columns with the same support hash, we need to identify whether these columns are globally
    * parallel. This involves checking if the columns are locally parallel in each block. If so, then the pair is marked
    * as parallel in the column_pair_parallel_flags vector. The column_pair_parallel_flags vector is reduced using a logical and operation. If the
    * pair is marked as locally parallel on all processes, then it globally parallel and a reduction can be performed.
    */
   std::vector<unsigned int> column_pair_parallel_flags(total_pairs, 1);
   find_globally_parallel_linking_columns(col_data, col_index, factors, buckets, column_pair_parallel_flags);

   /* reducing the column_pair_parallel_flags to identify the columns that are parallel in all blocks */
   PIPS_MPIlogicAndArrayInPlace(column_pair_parallel_flags);

   /* removing all of the columns identified as parallel and stored in the column_pair_parallel_flags array. */
   perform_globally_parallel_linking_columns_reduction(
         col_data, col_index, buckets, column_pair_parallel_flags, n_removed_run, infeasible, unbounded);
}

/** If it is no dummy child, sets pointers to the matrices:
 * For the matrix blocks B and D and their transposed matrices.
 * The linking blocks are also collected. In block -1, then linking block is stored in Amat and Cmat, instead of Bmat and
 * Dmat. For all other nodes, the linking block is stored as expected.
 */
void StochPresolverParallelColumns::set_matrix_pointers(int node) {
   assert(-1 <= node && node < nChildren);

   BLOCK_INDEX A_block(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
   BLOCK_INDEX B_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   BLOCK_INDEX Bl_block(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node);
   BLOCK_INDEX C_block(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node);
   BLOCK_INDEX D_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node);
   BLOCK_INDEX Dl_block(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node);

   if (node == -1) {
      /* For the A and C matrices, we use the B_block and D_block index. This is due to the naming convention in PIPS. In this implementation, it is
       * convenient to use A and D labels for these matrices.
       */

      /* EQUALITY_SYSTEM */
      Amat = presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicPtr();
      AmatTrans = presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicTransposedPtr();
      Blmat = presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicPtr();
      BlmatTrans = presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicTransposedPtr();

      /* INEQUALITY_SYSTEM */
      Cmat = presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicPtr();
      CmatTrans = presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicTransposedPtr();

      Dlmat = presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicPtr();
      DlmatTrans = presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicTransposedPtr();
   }
   else {
      if (!presolve_data.nodeIsDummy(node)) {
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
      else {
         Amat = nullptr;
         Bmat = nullptr;
         BmatTrans = nullptr;
         Blmat = nullptr;
         BlmatTrans = nullptr;
         Cmat = nullptr;
         Dmat = nullptr;
         DmatTrans = nullptr;
         Dlmat = nullptr;
         DlmatTrans = nullptr;
      }
   }
}

/** setting the pointers for the objective coefficients. */
void StochPresolverParallelColumns::set_objective_pointers(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   objective_gradient = &getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, node);
}

/** setting the pointers to the matrices and objective for performing the presolve. The matrix pointers are copied
 * because it is possible that they can become unordered.
 * TODO: investigate whether it is possible to not copy and just use the existing pointers
 */
void StochPresolverParallelColumns::set_matrix_and_objective_pointers(int node) {
   assert(!presolve_data.nodeIsDummy(node));
   assert(-1 <= node && node < nChildren);

   updatePointersForCurrentNode(node, SystemType::EQUALITY_SYSTEM);

   /* set matrix pointers for B and Bl (not A) */
   set_matrix_pointers(node);

   /* sets pointers for the objective coefficients */
   set_objective_pointers(node);

   assert(Bmat);
   /* set mA, nA */
   mA = Bmat->n_rows();
   nA = Bmat->n_columns();

   /* we are working with the transpose of the matrices, so we only need to restore the order of the transpose. */
   AmatTrans->sort();
   BmatTrans->sort();
   BlmatTrans->sort();

   CmatTrans->sort();
   DmatTrans->sort();
   DlmatTrans->sort();

   assert(Bmat || Dmat);

   if (node != -1) {
      assert(Bmat->n_columns() == Blmat->n_columns());
      assert(Dmat->n_columns() == Dlmat->n_columns());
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
      const SparseStorageDynamic* d_matTrans, const SparseStorageDynamic* dl_matTrans, const DenseVector<int>* nnz_col_orig,
      const DenseVector<double>* grad) {
   assert(b_matTrans);
   assert(bl_matTrans);
   assert(d_matTrans);
   assert(dl_matTrans);
   assert(bl_matTrans->n_rows() == b_matTrans->n_rows());
   assert(dl_matTrans->n_rows() == d_matTrans->n_rows());
   assert(b_matTrans->n_rows() == d_matTrans->n_rows());

   for (int row = 0; row < b_matTrans->n_rows(); row++) {
      double factor = 0.0;

      /* skip empty columns and singleton columns */
      if ((*nnz_col_orig)[row] == 0 || (*nnz_col_orig)[row] == 1)
         continue;

      /* calculate rowlength of b_matTrans and bl_matTrans */
      const int64_t row_B_start = b_matTrans->getRowPtr(row).start;
      const int64_t row_B_length = b_matTrans->getRowPtr(row).end - row_B_start;
      const int64_t row_Bl_start = bl_matTrans->getRowPtr(row).start;
      const int64_t row_Bl_length = bl_matTrans->getRowPtr(row).end - row_Bl_start;
      const int64_t row_D_start = d_matTrans->getRowPtr(row).start;
      const int64_t row_D_length = d_matTrans->getRowPtr(row).end - row_D_start;
      const int64_t row_Dl_start = dl_matTrans->getRowPtr(row).start;
      const int64_t row_Dl_length = dl_matTrans->getRowPtr(row).end - row_Dl_start;

      /* getting the normalisation factor */
      if (row_B_length > 0)
         factor = b_matTrans->get_coef(row_B_start);
      else if (row_Bl_length > 0)
         factor = bl_matTrans->get_coef(row_Bl_start);
      else if (row_D_length > 0)
         factor = d_matTrans->get_coef(row_D_start);
      else if (row_Dl_length > 0)
         factor = dl_matTrans->get_coef(row_Dl_start);
      else
         assert(false);
      assert(!PIPSisZero(factor));

      /* asserting that the row (column) is non-empty. Maybe skip instead */
      assert(row_B_length + row_Bl_length + row_D_length + row_Dl_length != 0);

      /* colIndices and normalized entries are set as pointers to the original data.
       * create and insert the new element:
       */
      col_data.emplace_back(row, mA, 0, factor, (*grad)[row], row_B_length, b_matTrans->get_idx() + row_B_start, b_matTrans->get_coef() + row_B_start,
            row_Bl_length, bl_matTrans->get_idx() + row_Bl_start, bl_matTrans->get_coef() + row_Bl_start, row_D_length,
            d_matTrans->get_idx() + row_D_start, d_matTrans->get_coef() + row_D_start, row_Dl_length, dl_matTrans->get_idx() + row_Dl_start,
            dl_matTrans->get_coef() + row_Dl_start);

      /* computing the hash for the row and storing the support id */
      auto res = cols.emplace(col_data.back(), row);

      /* if the hash exists, then we update the support id of the row */
      if (!res.second)
         col_data.back().supportid = res.first->second;

      /* storing the row index to help with sorting */
      col_index.push_back((int)(col_data.size()) - 1);
   }
}

/** for a given node, stores the local linking column data, the first coefficient for the block for the normalisation
 * factor and the number of rows in each block for the index offsets.
 */
void StochPresolverParallelColumns::get_linking_columns_data_and_node_offset(std::vector<collib::colData>& col_data,
      std::vector<MpiIntDouble>& factors, int& offset_A, int& offset_C, const SparseStorageDynamic* a_matTrans,
      const SparseStorageDynamic* c_matTrans, const DenseVector<int>* nnz_col_orig, const DenseVector<double>* grad, const int node,
      const int num_matrices) {
   for (int row = 0; row < presolve_data.n_linking_vars(); row++) {
      /* skip empty columns and singleton columns. This is done by setting the length of these columns to 0. In the
       * following steps, the methods will assume that the columns are empty.
       */
      if ((*nnz_col_orig)[row] == 0 || (*nnz_col_orig)[row] == 1) {
         factors[row].d = 1.0;
         continue;
      }

      /* computing the length of the column in the matrices. */
      const int64_t row_A_start = a_matTrans->getRowPtr(row).start;
      const int64_t row_A_length = a_matTrans->getRowPtr(row).end - row_A_start;
      const int64_t row_C_start = c_matTrans->getRowPtr(row).start;
      const int64_t row_C_length = c_matTrans->getRowPtr(row).end - row_C_start;

      /* getting the first coefficient for the block as the factor
       * if there are no non-zeros in this row, then we set the factor to 0.0.
       */
      double factor = 0.0;
      if (row_A_length > 0)
         factor = a_matTrans->get_coef(row_A_start);
      else if (row_C_length > 0)
         factor = c_matTrans->get_coef(row_C_start);

      /* updating the factors so that the smallest node number with a non-zero factor is kept for each row. This
       * operation is the same as the custom operation performed for the MpiIntDouble type
       */
      if (!PIPSisZero(factor) && node < factors[row].n) {
         factors[row].n = node;
         factors[row].d = factor;
      }

      /* storing the col data in an array that will be inserted into the hashtable once the offsets are known. The
       * operations are performed in this order so that the hash values are computed with the appropriate support
       * index offsets.
       *
       * NOTE: we set the factor to 1.0 so that any operations performed on col_data don't fail because of divide by
       * zero errors. While these operations should not be performed, it is just a safety measure.
       */
      col_data.emplace_back(row, 0, 0, 1.0, (*grad)[row], row_A_length, a_matTrans->get_idx() + row_A_start, a_matTrans->get_coef() + row_A_start,
            row_C_length, c_matTrans->get_idx() + row_C_start, c_matTrans->get_coef() + row_C_start);
   }

   /* storing the number of columns in the transposed matrices, which correspond to the row in the original matrix */
   offset_A = a_matTrans->n_columns();
   offset_C = c_matTrans->n_columns();
}

/** stores the data, first coefficient and offset for each column per block. The A and C blocks are treated separately,
 * since an offset of the full A blocks must be applied to the C indices.
 */
void StochPresolverParallelColumns::collect_linking_columns_data_and_offset(
      std::vector<std::vector<collib::colData>>& col_data, std::vector<MpiIntDouble>& factors, std::vector<int>& offsets, int num_matrices) {
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* sets pointers to the objective coefficients and the matrices that are relevant for the presolve */
         set_matrix_and_objective_pointers(node);

         /* collecting the objective pointer again, because we need this from node -1 for the linking variables */
         set_objective_pointers(-1);

         assert(AmatTrans);
         assert(CmatTrans);

         get_linking_columns_data_and_node_offset(col_data[node], factors, offsets[node], offsets[num_matrices + node], AmatTrans, CmatTrans,
               currNnzColParent, objective_gradient, node, num_matrices);
      }
   }

   /* collecting the length from node -1. The Bmat and Dmat matrices are stored in Amat and Cmat. */
   set_matrix_and_objective_pointers(-1);

   assert(AmatTrans);
   assert(BlmatTrans);
   assert(CmatTrans);
   assert(DlmatTrans);

   get_linking_columns_data_and_node_offset(col_data[num_matrices - 2], factors, offsets[num_matrices - 2], offsets[2 * num_matrices - 2], AmatTrans,
         CmatTrans, currNnzColParent, objective_gradient, num_matrices - 2, num_matrices);
   get_linking_columns_data_and_node_offset(col_data[num_matrices - 1], factors, offsets[num_matrices - 1], offsets[2 * num_matrices - 1], BlmatTrans,
         DlmatTrans, currNnzColParent, objective_gradient, num_matrices - 1, num_matrices);

   /* initialising the custom MPI type. This will commit the type for MPI to use and create the custom operation */
   MpiType<MpiIntDouble>::init();

   /* This max operation could happen before the node -1 collection, since all processes should collect the same
    * information. However, it is put here so that the node -1 collection is included. */
   PIPS_MPImaxArrayInPlace(offsets);
   PIPS_MPIcustomTypeOpInPlace(factors);

   /* freeing the custom MPI type. */
   MpiType<MpiIntDouble>::free();

#ifndef NDEBUG
   for (size_t i = 0; i < offsets.size(); i++) {
      assert(offsets[i] != -1);
   }

   for (size_t i = 0; i < factors.size(); i++) {
      assert(factors[i].n >= 0);
      assert(!PIPSisZero(factors[i].d));
   }
#endif
}

/** computes the column support hashes for the local node and stores them in a vector.
 */
void StochPresolverParallelColumns::compute_local_column_hashes_node(
      std::vector<collib::colData>& col_data, std::vector<uint64_t>& col_hashes, const int& offset_A, const int& offset_C) {
   assert(col_hashes.size() == (size_t)presolve_data.n_linking_vars());
   for (int col = 0; col < (int)col_data.size(); col++) {
      int col_idx = col_data[col].id;

      /* updating the offset for the column */
      col_data[col].offset_init = offset_A;
      col_data[col].offset_inter = offset_C;

      col_hashes[col_idx] ^= static_cast<unsigned int>(col_data[col].hash_value());
   }
}

/** collects the column support hashes from each node, then performs a reduction to compute a global support hash from all nodes. The global hashes
 * are then compared to identify the columns with the same support
 */
void StochPresolverParallelColumns::identify_identical_support_columns(std::vector<std::vector<collib::colData>>& col_data,
      std::vector<int>& col_index, std::vector<int>& support_id, const std::vector<int>& offsets, const int& num_matrices) {
   /* we initialise the col_hashes with 0, since 0 XOR x = x */
   const int n_linking_vars = presolve_data.n_linking_vars();
   std::vector<uint64_t> col_hashes(n_linking_vars, 0);

   /* processing all nodes to compute the local col hashes. We still need to check if the node is dummy, because this
    * process will only hold the data for the nodes assigned to it.
    *
    * Note that when applying the offsets, we are indexing node instead of (node - 1). This is purely for convenience so
    * that an if statement is not required to apply the offset 0 for node 0. For the algorithm, it doesn't matter
    * whether node or (node - 1) is used, because we only require that the row indices are unique across all blocks.
    */
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         compute_local_column_hashes_node(col_data[node], col_hashes, offsets[node], offsets[num_matrices + node]);
      }
   }

   /* performing the bitwise XOR reduction on the local column hashes. */
   PIPS_MPIbitwiseXorArrayInPlace(col_hashes);

   /* computing the local column hashes for node -1. This has to occur after the reduction, because the hash is computed
    * on all nodes. When computing the XOR, the operation x XOR x = 0, which would not be a valid solution. Because the
    * XOR reduction has already been performed, the local hashes from node -1 update the col_hashes with an XOR
    * operation.
    */
   compute_local_column_hashes_node(col_data[num_matrices - 2], col_hashes, offsets[num_matrices - 2], offsets[2 * num_matrices - 2]);
   compute_local_column_hashes_node(col_data[num_matrices - 1], col_hashes, offsets[num_matrices - 1], offsets[2 * num_matrices - 1]);

   /* at this point, we have a global hash vector on all nodes. We need to create a vector for the support_id, based on
    * the global hashes. This vector will be the same on all processes.
    */
   std::unordered_map<size_t, int> support_hash_table;
   support_hash_table.reserve(n_linking_vars);

   for (int col = 0; col < (int)col_hashes.size(); col++) {
      if (col_hashes[col] != 0) {
         auto res = support_hash_table.emplace(col_hashes[col], col);
         col_index.push_back(support_id.size());
         support_id.push_back(col);

         /* if a hash already exists, then we update the supportid for the column */
         if (!res.second)
            support_id.back() = res.first->second;
      }
   }
}

/** finds all start and end for the buckets of linking columns with the same support hashes. The total number of
 * possible parallel column pairs is stored in total_pairs
 */
void StochPresolverParallelColumns::get_linking_column_buckets(
      const std::vector<int>& col_index, const std::vector<int>& support_id, std::vector<std::pair<size_t, size_t>>& buckets, int& total_pairs) {
   size_t start = 0;
   size_t end = 0;

   while (start < col_index.size()) {
      end = get_bucket_end(col_index, support_id, start);
      size_t bucket_size = end - start;
      assert(end <= col_index.size());

      /* we are only interested in buckets with at least 2 elements */
      if (bucket_size >= 2) {
         buckets.emplace_back(start, end);
         total_pairs += (bucket_size * (bucket_size - 1)) / 2;
      }

      start = end;
   }
}

/** finds the pair of columns that are parallel in all blocks. A pair of linking columns is globally parallel if the
 * columns are local parallel in all blocks.
 */
void StochPresolverParallelColumns::find_globally_parallel_linking_columns(std::vector<std::vector<collib::colData>>& col_data,
      const std::vector<int>& col_index, const std::vector<MpiIntDouble>& factors, const std::vector<std::pair<size_t, size_t>>& buckets,
      std::vector<unsigned int>& column_pair_parallel_flags) {
   for (int node = 0; node < nChildren + 2; ++node) {
      if (node >= nChildren || !presolve_data.nodeIsDummy(node)) {
         int _;
         int pairs_idx = 0;
         for (const auto& bucket : buckets) {
            size_t start = bucket.first;
            size_t end = bucket.second;
            bool infeasible = false;
            bool unbounded = false;

            /* updating the factors for the columns */
            for (size_t i = start; i < end; i++)
               col_data[node][col_index[i]].factor = factors[col_data[node][col_index[i]].id].d;

            /* Compare the columns in the bucket. If the check returns infeasible or unbounded, this is ignored. This is
             * because a local block could identify this, but it is not valid because the column is not actually
             * parallel globally.
             */
            compare_columns_in_bucket(start, end, col_index, col_data[node], &column_pair_parallel_flags, _, -1, infeasible, unbounded, pairs_idx);
         }
      }
   }
}

/** performs a presolve reduction on the pairs of columns that are marked as globally parallel. This will either be a
 * parallel or nearly parallel column reduction. No further checking of whether the columns are parallel is performed.
 */
void StochPresolverParallelColumns::perform_globally_parallel_linking_columns_reduction(const std::vector<std::vector<collib::colData>>& col_data,
      const std::vector<int>& col_index, const std::vector<std::pair<size_t, size_t>>& buckets,
      const std::vector<unsigned int>& column_pair_parallel_flags, int& n_removed_run, bool& infeasible, bool& unbounded) {
   size_t pairs_idx = 0;

   /* we use the col_data stored for the Bl-1 block. This is because we only need the objective coefficient and factor
    * from col_data and we can guarantee that the Bl-1 block has been processed and stored this information
    */
   const collib::colData* col_data_ptr = col_data[nChildren + 1].data();
   for (const auto& bucket : buckets) {
      for (size_t i = bucket.first; i < bucket.second; i++) {
         const int cj = col_index[i];
         const COL_INDEX colj(-1, col_data_ptr[cj].id);

         /* if colj has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(colj)) {
            pairs_idx += (bucket.second - (i + 1)); // TODO: check this calculation
            continue;
         }

         for (size_t j = i + 1; j < bucket.second; j++) {
            /* if at some point colj was removed we have to get a new colj */
            if (presolve_data.was_removed(colj)) {
               pairs_idx += (bucket.second - j); // TODO: check this calculation
               break;
            }

            const int ck = col_index[j];
            const COL_INDEX colk(-1, col_data_ptr[ck].id);

            if (!column_pair_parallel_flags[pairs_idx]) {
               pairs_idx++;
               continue;
            }

            /* if colk has been removed in the meanwhile do not continue with it */
            if (presolve_data.was_removed(colk)) {
               pairs_idx++;
               continue;
            }

            bool removed = false;
            if (PIPSisEQ(col_data_ptr[cj].cost_coeff / col_data_ptr[cj].factor, col_data_ptr[ck].cost_coeff / col_data_ptr[ck].factor))
               removed = two_parallel_columns(colj, colk, col_data_ptr[cj], col_data_ptr[ck], -1);
            else
               removed = two_nearly_parallel_columns(colj, colk, col_data_ptr[cj], col_data_ptr[ck], -1, infeasible, unbounded);

            if (removed)
               ++n_removed_run;

            /* if the problem is identified as infeasible or unbounded, then no further processing is necessary */
            if (infeasible || unbounded)
               return;

            pairs_idx++;
         }
      }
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

/** given a start index, determines the end index of the bucket.
 *  The bucket requires the support id and coefficient hash values to be the same.
 */
size_t StochPresolverParallelColumns::get_bucket_end(const std::vector<int>& col_index, const std::vector<int>& support_id, size_t start) {
   assert(start >= 0 && start < col_index.size());
   int startrow = col_index[start];

   size_t end = start + 1;
   while (end < col_index.size()) {
      int endrow = col_index[end];
      if (support_id[startrow] != support_id[endrow])
         break;

      end++;
   }

   return end;
}

/** Per bucket in col_coefficients_hashtable, compare the containing columns and check if they are parallel.
 *  If so, consider the different possible cases. If a column can be removed, the action is applied
 *  to the original matrices (not the copies).
 *  The column_pair_parallel_flags array is passed in to store the pairs that could potentially be removed. When the column_pair_parallel_flags array
 * is not nullptr, then only a check is performed, and no actual removal takes place. The column_pair_parallel_flags array has a length of
 *  col_data.size().
 */
void StochPresolverParallelColumns::compare_columns_in_bucket(size_t start, size_t end, const std::vector<int>& col_index,
      const std::vector<collib::colData>& col_data, std::vector<unsigned int>* column_pair_parallel_flags, int& nColElims, int node, bool& infeasible,
      bool& unbounded, int& pairs_idx) {
   assert(start >= 0);
   assert(start < end);
   assert(end <= col_data.size());

   if (infeasible || unbounded)
      return;

   if (col_data.size() == 0)
      return;

   bool check_only = (column_pair_parallel_flags != nullptr);

   /* computing the coefficient hashes for the columns in the bucket. */
   std::vector<size_t> coeff_hashes(end - start, 0);

   auto set_flags_false = [&](size_t start, size_t step) {
      if (check_only) {
         for (size_t idx = start; idx < start + step; idx++)
            (*column_pair_parallel_flags)[idx] = 0;
      }
   };

   bool removed = false;
   for (size_t i = start; i < end; i++) {
      const int coeffidxi = i - start;
      const int cj = col_index[i];
      assert((size_t)cj >= 0 && (size_t)cj < col_data.size());
      const int colj_id = col_data[cj].id;
      const COL_INDEX colj(node, colj_id);

      /* if colj has been removed in the meanwhile do not continue with it */
      if (presolve_data.was_removed(colj) || (check_only && removed)) {
         removed = false;

         /* setting all flags for the removed variable to false */
         set_flags_false(pairs_idx, (end - (i + 1)));

         /* updating the pairs_idx */
         pairs_idx += (end - (i + 1));
         continue;
      }

      /* computing the coefficient hash value if it hasn't been computed */
      if (coeff_hashes[coeffidxi] == 0)
         coeff_hashes[coeffidxi] = col_data[cj].coeff_hash_value();

      /* pairwise comparison between all columns in the bucket. */
      for (size_t j = i + 1; j < end; j++) {
         const int coeffidxj = j - start;
         /* if at some point colj was removed we have to get a new colj */
         if (presolve_data.was_removed(colj) || (check_only && (removed || !(*column_pair_parallel_flags)[pairs_idx]))) {
            removed = false;

            /* setting all flags for the removed variable to false */
            set_flags_false(pairs_idx, (end - j));

            /* updating the pairs_idx */
            pairs_idx += (end - j);
            break;
         }

         const int ck = col_index[j];
         assert((size_t)ck >= 0 && (size_t)ck < col_data.size());

         /* computing the coefficient hash value if it hasn't been computed */
         if (coeff_hashes[coeffidxj] == 0)
            coeff_hashes[coeffidxj] = col_data[ck].coeff_hash_value();

         /* we only compare the rows that have the same coefficient hash */
         if (coeff_hashes[coeffidxi] != coeff_hashes[coeffidxj]) {
            /* if the coeff_hashes are not equal, then the pair is not a candidate for removal. */
            if (check_only)
               (*column_pair_parallel_flags)[pairs_idx] = 0;

            pairs_idx++;
            continue;
         }

         const int colk_id = col_data[ck].id;
         const COL_INDEX colk(node, colk_id);
         assert(colk_id != colj_id);

         /* if colk has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(colk) || (check_only && (removed || !(*column_pair_parallel_flags)[pairs_idx]))) {
            removed = false;
            pairs_idx++;
            continue;
         }

         removed = false;
         /* first checking whether the two columns are parallel. If they are parallel, we determine whether the
          * objective coefficients are in the same ratio as the non-zeros, or different
          * there are two cases for parallel columns:
          * 1. the objective coefficients are scaled the same as the constraint coefficients
          * 2. the objective coefficients have a different scale.
          *
          * In the case of 1. the columns are merged into one, with the variable bounds updated accordingly. In the
          * case of 2. it is possible to fix one of the columns based on their dual solutions.
          */
         if (check_columns_are_parallel(col_data[cj], col_data[ck])) {
            if (PIPSisEQ(col_data[cj].cost_coeff / col_data[cj].factor, col_data[ck].cost_coeff / col_data[ck].factor))
               removed = check_only || two_parallel_columns(colj, colk, col_data[cj], col_data[ck], node);
            else
               removed = two_nearly_parallel_columns(colj, colk, col_data[cj], col_data[ck], node, infeasible, unbounded, check_only);

            /* if a check is only being performed, then the parallel pairs are stored. */
            if (check_only) {
               (*column_pair_parallel_flags)[pairs_idx] &= 1;
            }

            /* if infeasibility or unboundedness is detected, we don't continue */
            if (infeasible || unbounded)
               return;
         }
         else if (check_only) {
            (*column_pair_parallel_flags)[pairs_idx] = 0;
         }

         /* the number of removals are only updated if the actual removal is performed */
         if (removed && !check_only)
            ++nColElims;

         pairs_idx++;
      }
   }
}

/** Compare two columns if the normalized coefficients are the same, at the same columns indices. */
bool StochPresolverParallelColumns::check_columns_are_parallel(const collib::colData& colj, const collib::colData& colk) const {
   assert(colj.id >= 0 && colk.id >= 0);
   if (colj.id == colk.id)
      return false;

   /* ensuring that the lengths are equal. The hashing should have already verified this. */
   assert(colj.lengthB == colk.lengthB && colj.lengthBl == colk.lengthBl && colj.lengthD == colk.lengthD && colj.lengthDl == colk.lengthDl);

   /* ensuring that the indices of the cols are identical. This should need to be checked, since the hashing should
    * already verify this.
    */
   assert(!memcmp(static_cast<const void*>(colj.rowIndicesB), static_cast<const void*>(colk.rowIndicesB), colj.lengthB * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(colj.rowIndicesBl), static_cast<const void*>(colk.rowIndicesBl), colj.lengthBl * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(colj.rowIndicesD), static_cast<const void*>(colk.rowIndicesD), colj.lengthD * sizeof(int)));
   assert(!memcmp(static_cast<const void*>(colj.rowIndicesDl), static_cast<const void*>(colk.rowIndicesDl), colj.lengthDl * sizeof(int)));

   /* checking whether the entries are the same.
    * TODO: consider running the loop with the smallest length first.
    */
   for (int i = 0; i < colj.lengthB; i++) {
      if (!PIPSisEQ(colj.entriesB[i] / colj.factor, colk.entriesB[i] / colk.factor, limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < colj.lengthBl; i++) {
      if (!PIPSisEQ(colj.entriesBl[i] / colj.factor, colk.entriesBl[i] / colk.factor, limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < colj.lengthD; i++) {
      if (!PIPSisEQ(colj.entriesD[i] / colj.factor, colk.entriesD[i] / colk.factor, limit_tol_compare_entries))
         return false;
   }
   for (int i = 0; i < colj.lengthDl; i++) {
      if (!PIPSisEQ(colj.entriesDl[i] / colj.factor, colk.entriesDl[i] / colk.factor, limit_tol_compare_entries))
         return false;
   }
   return true;
}

/** two columns are identified as parallel. One of the columns will be discarded. */
bool StochPresolverParallelColumns::two_parallel_columns(
      const COL_INDEX& colj, const COL_INDEX& colk, const collib::colData& col_dataj, const collib::colData& col_datak, const int& node) {
   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(colj.is_node_valid(nChildren));
   assert(colk.is_node_valid(nChildren));
   assert_if_then_else(node == -1, colj.index() < presolve_data.n_linking_vars() && colk.index() < presolve_data.n_linking_vars(),
         colj.index() < nA && colk.index() < nA);
   assert(col_dataj.hash_value() == col_datak.hash_value());
   assert(col_dataj.coeff_hash_value() == col_datak.coeff_hash_value());

   const double factor = col_dataj.factor / col_datak.factor;

   /* one of the cols can be discarded */
   remove_redundant_parallel_column(colj, colk, factor, node);

   return true;
}

/** two columns are parallel in their constraint's coefficients, but the objective coefficients have a different ratio.
 * In this case, one of the columns may be fixed based on the dual solutions
 */
bool StochPresolverParallelColumns::two_nearly_parallel_columns(const COL_INDEX& colj, const COL_INDEX& colk, const collib::colData& col_dataj,
      const collib::colData& col_datak, const int& node, bool& infeasible, bool& unbounded, const bool check_only) const {
   if (infeasible || unbounded)
      return false;

   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(colj.is_node_valid(nChildren));
   assert(colk.is_node_valid(nChildren));
   assert_if_then_else(node == -1, colj.index() < presolve_data.n_linking_vars() && colk.index() < presolve_data.n_linking_vars(),
         colj.index() < nA && colk.index() < nA);
   assert(col_dataj.hash_value() == col_datak.hash_value());
   assert(col_dataj.coeff_hash_value() == col_datak.coeff_hash_value());

   const auto& matrixA = presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM);
   const auto& matrixC = presolve_data.getSystemMatrix(SystemType::INEQUALITY_SYSTEM);

   const auto [lowerj, upperj] = presolve_data.get_bounds(colj);
   const auto [lowerk, upperk] = presolve_data.get_bounds(colk);

   double cost_coeffj = col_dataj.cost_coeff;
   double cost_coeffk = col_datak.cost_coeff;

   const double factor = col_dataj.factor / col_datak.factor;
   const double cost_diff = cost_coeffj - factor * cost_coeffk;

   bool fixed = false;
   double fixed_value = lowerj;
   bool is_unbounded = false;
   bool is_infeasible = false;
   /* the cases considered here follow Table 3 from Andersen and Andersen (1995). As in the paper, we assume that we are
    * working with a minimisation problem
    */
   if (upperk == INF_POS) {
      if (factor > 0 && cost_diff > 0) {
         /* if the lower bound for column j is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (lowerj == INF_NEG) {
            is_unbounded = true;
         }
         else {
            /* fixing column j to its lower bound */
            fixed = true;
            fixed_value = lowerj;
         }
      }
      else if (factor < 0 && cost_diff < 0) {
         /* if the upper bound for column j is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (upperj == INF_POS) {
            is_unbounded = true;
         }
         else {
            /* fixing column j to its upper bound */
            fixed = true;
            fixed_value = upperj;
         }
      }
   }
   else if (lowerk == INF_NEG) {
      if (factor > 0 && cost_diff < 0) {
         /* if the upper bound for column j is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (upperj == INF_POS) {
            is_unbounded = true;
         }
         else {
            /* fixing column j to its upper bound */
            fixed = true;
            fixed_value = upperj;
         }
      }
      else if (factor < 0 && cost_diff > 0) {
         /* if the lower bound for column j is also unbounded, then the problem is unbounded. This should return with a
          * result that the problem is unbounded
          */
         if (lowerj == INF_NEG) {
            is_unbounded = true;
         }
         else {
            /* fixing column j to its lower bound */
            fixed = true;
            fixed_value = lowerj;
         }
      }
   }

   /* fixing the value of the column and removing it from the problem */
   if (!check_only && fixed) {
      presolve_data.getPostsolver().notify_fixed_column(colj, lowerj, upperj, fixed_value, cost_coeffj, matrixA, matrixC);
      presolve_data.fix_column(colj, fixed_value, is_infeasible);
   }

   if (!check_only && is_unbounded) {
      infeasible_message("Unboundedness identified in parallel columns", "StochPresolverParallelColumns.C", "two_nearly_parallel_columns");
      unbounded = unbounded || is_unbounded;
   }

   if (!check_only && is_infeasible) {
      infeasible_message("Dual infeasibility identified in parallel columns", "StochPresolverParallelColumns.C", "two_nearly_parallel_columns");
      infeasible = infeasible || is_infeasible;
   }

   return fixed;
}

/** given a pair of parallel columns, one of the columns is removed and the remaining is the aggregation of the two
 * columns. Column j is removed and column k becomes the aggregated column.
 *
 * NOTE: this method can only be used when the objective coefficients are in the same ratio as the column coefficients.
 */
void StochPresolverParallelColumns::remove_redundant_parallel_column(
      const COL_INDEX& colj, const COL_INDEX& colk, const double factor, const int& node) {
   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(!presolve_data.was_removed(colj));
   assert(!presolve_data.was_removed(colk));
   assert(!PIPSisZero(factor));

   const auto [lowerj, upperj] = presolve_data.get_bounds(colj);
   const auto [lowerk, upperk] = presolve_data.get_bounds(colk);
   /* only handing the case where the objectives are parallel */
#ifndef NDEBUG
   const double cost_coeffj = presolve_data.get_column_objective(colj);
   const double cost_coeffk = presolve_data.get_column_objective(colk);
   assert(PIPSisZero(cost_coeffj - cost_coeffk * factor));
#endif

   /* TODO: need to determine whether it is required that 0.0 is within the bounds. We don't store the basis status,
    * so I don't think it matters. However, we should investigate whether this would cause an issue.
    */

   /* updating the bounds for the remaining column. The remaining column is a combination of the two parallel
    * columns
    */
   double lower_new = INF_NEG;
   double upper_new = INF_POS;
   if (factor > 0) {
      if (lowerj > INF_NEG && lowerk > INF_NEG)
         lower_new = lowerk + factor * lowerj;

      if (upperj < INF_POS && upperk < INF_POS)
         upper_new = upperk + factor * upperj;
   }
   else {
      if (upperj < INF_POS && lowerk > INF_NEG)
         lower_new = lowerk + factor * upperj;

      if (lowerj > INF_NEG && upperk < INF_POS)
         upper_new = upperk + factor * lowerj;
   }

   bool updated;
   bool loc_infeasible = false;
   bool is_infeasible = false;

   /* updating the lower bound */
   presolve_data.update_bound(colk, lower_new, BoundChangeType::LOWER, false, updated, loc_infeasible);
   is_infeasible = loc_infeasible;

   /* updating the upper bound */
   presolve_data.update_bound(colk, upper_new, BoundChangeType::UPPER, false, updated, loc_infeasible);
   is_infeasible = is_infeasible || loc_infeasible;
   assert(!is_infeasible);

#ifndef NDEBUG
   // TODO : assert that columns are actually parallel...
#endif
   presolve_data.getPostsolver().notifyParallelColumn(colj, colk, lowerj, upperj, lowerk, upperk, lower_new, upper_new, factor);
   assert(presolve_data.was_removed(colj));

   if (presolve_data.isTrackedColumn(colj))
      std::cout << "TRACKING_COLUMN: removal of tracked col " << colj << " as parallel and redundant to col " << colk << "\n";

   if (presolve_data.isTrackedColumn(colk))
      std::cout << "TRACKING_COLUMN: removal of col " << colj << " as parallel and redundant to tracked col " << colk << "\n";

   /* removing the column from the problem. The variable is fixed to zero, because its value is aggregated into the new
    * variable k.
    */
   presolve_data.remove_column(colj);
   assert(!is_infeasible);
}
