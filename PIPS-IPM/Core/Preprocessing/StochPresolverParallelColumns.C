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

   presolve_data.getPostsolver().putLinkingVarsSyncEvent();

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

   n_removed_run = n_block_cols_removed + n_linking_cols_removed;

   /* the linking variable bound are only synchronised if linking columns are removed. */
   if (n_linking_cols_removed)
      presolve_data.allreduceLinkingVarBounds();
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceObjOffset();

   PIPS_MPIgetSumInPlace(n_removed_run, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(infeasible, MPI_COMM_WORLD);
   PIPS_MPIgetLogicOrInPlace(unbounded, MPI_COMM_WORLD);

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

         /* inserting all columns in to the support hash table */
         insert_columns_into_hashtable(col_support_hashtable, col_data, col_index, BmatTrans.get(), BlmatTrans.get(), DmatTrans.get(),
               DlmatTrans.get(), currNnzColChild, objective_gradient);
         assert(static_cast<int>(col_data.size()) <= nA);

         /* sorting the column indices w.r.t. the support id and the index hashes */
         std::sort(col_index.begin(), col_index.end(), [&](int a, int b) {
            return col_data[a].supportid < col_data[b].supportid || (col_data[a].supportid == col_data[b].supportid && a < b);
         });

         size_t start = 0;
         while (start < col_index.size()) {
            size_t end = get_bucket_end(col_index, col_data, start);
            assert(end <= col_index.size());

            /* we are only interested in buckets with at least 2 elements */
            if (end - start >= 2) {
               /* Compare the columns in the bucket */
               compare_columns_in_bucket(start, end, col_index, col_data, n_removed_run, node, infeasible, unbounded);
            }

            start = end;
         }

         if (infeasible || unbounded)
            break;
      }
   }
}

/** Investigates the linking columns to identify those that are parallel. This is performed in 4 steps to reduce the
 * number of synchronisation points that are required. These steps are:
 * 1. store the length of each column per block in one contiguous array for the A and C blocks. Also store the number of
 * rows (called the offset) per block for the A and C blocks. The lengths are used to compute the start indices for the
 * indices and coefficients for the linking columns in each block.
 * 2. storing the row indices and coefficients for the linking columns in one contiguous array for the A and C blocks.
 * 3. using the stored column data, the linking columns are inserted into a hashtable to identify columns with the same
 * support.
 * 4. the columns with the same support are then compared to determine if they are actually parallel.
 */
void StochPresolverParallelColumns::preprocess_parallel_linking_columns(int& n_removed_run, bool& infeasible, bool& unbounded) {
   if (n_linking_vars == 0)
      return;

   col_hashtable col_support_hashtable;
   std::vector<int> col_index;
   std::vector<collib::colData> col_data;

   /* a convenience variable to store the number of matrices that contain linking variables. This is B-1, BL-1, then A0 ... AN-1
    */
   int num_matrices = nChildren + 2;

   /* storage of the length of each column in the A and C matrices, and the number of rows in the A and C matrix,
    * offset_A and offset_C respectively.
    */
   int total_offset_A = 0;
   std::vector<int> length_A(num_matrices * n_linking_vars, -1);
   std::vector<int> length_C(num_matrices * n_linking_vars, -1);
   std::vector<int> offset_A(num_matrices, -1);
   std::vector<int> offset_C(num_matrices, -1);

   /* stores the length and offset for each column in each node. */
   store_column_length_and_offset(length_A, length_C, offset_A, offset_C, total_offset_A, num_matrices);

   /* vectors to store the start indices for the column in each of the A and C matrices. */
   std::vector<int> start_A(length_A.size(), 0);
   std::vector<int> start_C(length_C.size(), 0);

   /* using the length creating the start indices for the index and values arrays */
   std::partial_sum(length_A.begin(), length_A.end() - 1, start_A.begin() + 1);
   std::partial_sum(length_C.begin(), length_C.end() - 1, start_C.begin() + 1);

   /* the offset must be a partial sum of all preceding offsets. This is so that the stored indices are correct w.r.t to
    * the matrix that they blong to. The offset for the C matrices must be increased by the total number of rows in the
    * A matrices.
    */
   offset_A[0] = 0;
   offset_C[0] = 0;
   std::partial_sum(offset_A.begin(), offset_A.end(), offset_A.begin());
   std::partial_sum(offset_C.begin(), offset_C.end(), offset_C.begin());
   std::transform(offset_C.begin(), offset_C.end(), offset_C.begin(), [total_offset_A](int offset) { return offset + total_offset_A; });

   /* vectors to store the indices and coefficients for the linking columns */
   std::vector<int> idx_A(start_A.back() + length_A.back(), -1);
   std::vector<int> idx_C(start_C.back() + length_C.back(), -1);
   std::vector<double> vals_A(start_A.back() + length_A.back(), 0.0);
   std::vector<double> vals_C(start_C.back() + length_C.back(), 0.0);

   /* stores the row indices and coefficients for the linking columns */
   store_linking_columns_data(idx_A, idx_C, vals_A, vals_C, length_A, length_C, start_A, start_C, offset_A, offset_C, num_matrices);

   /* inserting the rows into a hashmap */
   insert_linking_columns_into_hashtable(col_support_hashtable, col_data, col_index, idx_A, idx_C, vals_A, vals_C, start_A, start_C, currNnzColParent,
         objective_gradient, num_matrices);

   /* sorting the column indices w.r.t. the support id and the index hashes */
   std::sort(col_index.begin(), col_index.end(),
         [&](int a, int b) { return col_data[a].supportid < col_data[b].supportid || (col_data[a].supportid == col_data[b].supportid && a < b); });

   size_t start = 0;
   while (start < col_index.size()) {
      size_t end = get_bucket_end(col_index, col_data, start);
      assert(end <= col_index.size());

      /* we are only interested in buckets with at least 2 elements */
      if (end - start >= 2) {
         /* Compare the columns in the bucket */
         compare_columns_in_bucket(start, end, col_index, col_data, n_removed_run, -1, infeasible, unbounded);
      }

      start = end;
   }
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
      Amat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(B_block)->getStorageDynamic());
      AmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicTransposed());
      Blmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamic());
      BlmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicTransposed());

      /* INEQUALITY_SYSTEM */
      Cmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(D_block)->getStorageDynamic());
      CmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicTransposed());

      Dlmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamic());
      DlmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicTransposed());
   }
   else {
      if (!presolve_data.nodeIsDummy(node)) {
         /* EQUALITY_SYSTEM */
         Amat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(A_block)->getStorageDynamic());
         AmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(A_block)->getStorageDynamicTransposed());
         Bmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(B_block)->getStorageDynamic());
         BmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicTransposed());

         Blmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamic());
         BlmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicTransposed());

         /* INEQUALITY_SYSTEM */
         Cmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(C_block)->getStorageDynamic());
         CmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(C_block)->getStorageDynamicTransposed());
         Dmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(D_block)->getStorageDynamic());
         DmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicTransposed());

         Dlmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamic());
         DlmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicTransposed());
      }
      else {
         Amat.reset();
         Bmat.reset();
         BmatTrans.reset();
         Blmat.reset();
         BlmatTrans.reset();
         Cmat.reset();
         Dmat.reset();
         DmatTrans.reset();
         Dlmat.reset();
         DlmatTrans.reset();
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
      col_data.emplace_back(row, mA, factor, (*grad)[row], row_B_length, b_matTrans->get_idx() + row_B_start, b_matTrans->get_coef() + row_B_start,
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

/** for a given node, stores the number of non-zeros (length) of the column for both the A and C blocks. Also, the
 * number of rows (columns in the transposed case) for the A and C blocks in that node.
 */
void StochPresolverParallelColumns::get_linking_columns_node_length_and_offset(std::vector<int>& length_A, std::vector<int>& length_C,
      std::vector<int>& offset_A, std::vector<int>& offset_C, int& total_offset_A, const SparseStorageDynamic* a_matTrans,
      const SparseStorageDynamic* c_matTrans, const DenseVector<int>* nnz_col_orig, const int node, const int num_matrices) {
   assert(length_A.size() == (size_t)num_matrices * n_linking_vars);
   assert(length_C.size() == (size_t)num_matrices * n_linking_vars);
   assert(offset_A.size() == (size_t)num_matrices);
   assert(offset_C.size() == (size_t)num_matrices);

   for (int row = 0; row < n_linking_vars; row++) {
      /* skip empty columns and singleton columns. This is done by setting the length of these columns to 0. In the
       * following steps, the methods will assume that the columns are empty.
       */
      if ((*nnz_col_orig)[row] == 0 || (*nnz_col_orig)[row] == 1) {
         length_A[row * num_matrices + node] = 0;
         length_C[row * num_matrices + node] = 0;
         continue;
      }

      /* computing the length of the column in the matrices. */
      const int64_t row_A_start = a_matTrans->getRowPtr(row).start;
      const int64_t row_A_length = a_matTrans->getRowPtr(row).end - row_A_start;
      const int64_t row_C_start = c_matTrans->getRowPtr(row).start;
      const int64_t row_C_length = c_matTrans->getRowPtr(row).end - row_C_start;

      /* storing the start index for all linking vars on all nodes */
      length_A[row * num_matrices + node] = row_A_length;
      length_C[row * num_matrices + node] = row_C_length;
   }

   /* storing the number of columns in the transposed matrices, which correspond to the row in the original matrix */
   if (node < num_matrices - 1) {
      offset_A[node + 1] = a_matTrans->n_columns();
      offset_C[node + 1] = c_matTrans->n_columns();
   }

   total_offset_A += a_matTrans->n_columns();
}

/** stores the length and offset for each column per block. This function iterates over all nodes and then all linking
 * variables to determine the length of the linking column in that block. The A and C blocks are treated separately,
 * since an offset of the full A blocks must be applied to the C indices.
 */
void StochPresolverParallelColumns::store_column_length_and_offset(std::vector<int>& length_A, std::vector<int>& length_C, std::vector<int>& offset_A,
      std::vector<int>& offset_C, int& total_offset_A, int num_matrices) {
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* sets pointers to the objective coefficients and the matrices that are relevant for the presolve */
         set_matrix_and_objective_pointers(node);

         assert(AmatTrans);
         assert(CmatTrans);

         get_linking_columns_node_length_and_offset(
               length_A, length_C, offset_A, offset_C, total_offset_A, AmatTrans.get(), CmatTrans.get(), currNnzColParent, node, num_matrices);
      }
   }

   /* collecting the length from node -1. The Bmat and Dmat matrices are stored in Amat and Cmat. */
   set_matrix_and_objective_pointers(-1);

   assert(AmatTrans);
   assert(BlmatTrans);
   assert(CmatTrans);
   assert(DlmatTrans);

   get_linking_columns_node_length_and_offset(
         length_A, length_C, offset_A, offset_C, total_offset_A, AmatTrans.get(), CmatTrans.get(), currNnzColParent, num_matrices - 2, num_matrices);
   get_linking_columns_node_length_and_offset(length_A, length_C, offset_A, offset_C, total_offset_A, BlmatTrans.get(), DlmatTrans.get(),
         currNnzColParent, num_matrices - 1, num_matrices);

   /* This max operation could happen before the node -1 collection, since all processes should collect the same
    * information. However, it is put here so that the node -1 collection is included. */
   PIPS_MPImaxArrayInPlace(length_A);
   PIPS_MPImaxArrayInPlace(length_C);
   PIPS_MPImaxArrayInPlace(offset_A);
   PIPS_MPImaxArrayInPlace(offset_C);
   PIPS_MPIgetSumInPlace(total_offset_A);

#ifndef NDEBUG
   for (size_t i = 0; i < length_A.size(); i++) {
      assert(length_A[i] != -1);
      assert(length_C[i] != -1);
   }
   for (size_t i = 1; i < offset_A.size(); i++ ) {
      assert(offset_A[i] != -1);
      assert(offset_C[i] != -1);
   }
#endif
}

/** stores the data for the linking columns for a given node into a vector. The data stored comprises the row indices and
 * coefficients for the columns.
 */
void StochPresolverParallelColumns::get_linking_columns_data_node(std::vector<int>& idx_A, std::vector<int>& idx_C, std::vector<double>& vals_A,
      std::vector<double>& vals_C, const SparseStorageDynamic* a_matTrans, const SparseStorageDynamic* c_matTrans, const std::vector<int>& length_A,
      const std::vector<int>& length_C, const std::vector<int>& start_A, const std::vector<int>& start_C, const std::vector<int>& offset_A,
      const std::vector<int>& offset_C, const int node, const int num_matrices) {

   for (int row = 0; row < n_linking_vars; row++) {
      /* columns that are empty or singleton are stored with a length of 0. These are ignored. */
      if (length_A[row * num_matrices + node] + length_C[row * num_matrices + node] == 0)
         continue;

      /* computing the starting index and length of the row in the matrices. The length is not necessarily needed
       * because this was stored previously. It is collected here as a debug check. */
      const int64_t row_A_start = a_matTrans->getRowPtr(row).start;
      const int64_t row_A_length = a_matTrans->getRowPtr(row).end - row_A_start;
      const int64_t row_C_start = c_matTrans->getRowPtr(row).start;
      const int64_t row_C_length = c_matTrans->getRowPtr(row).end - row_C_start;
      assert(row_A_length == length_A[row * num_matrices + node]);
      assert(row_C_length == length_C[row * num_matrices + node]);

      /* writing the indices to the idx_{A,C} vectors. When writing the indicies are increased by the row offset. */
      std::transform(a_matTrans->get_idx() + row_A_start, a_matTrans->get_idx() + row_A_start + row_A_length,
            idx_A.begin() + start_A[row * num_matrices + node], [&offset_A, &node](int idx) { return idx + offset_A[node]; });
      std::transform(c_matTrans->get_idx() + row_C_start, c_matTrans->get_idx() + row_C_start + row_C_length,
            idx_C.begin() + start_C[row * num_matrices + node], [&offset_C, &node](int idx) { return idx + offset_C[node]; });

      /* the coefficients for the columns can be directly copied into the vectors */
      std::copy(a_matTrans->get_coef() + row_A_start, a_matTrans->get_coef() + row_A_start + row_A_length,
            vals_A.begin() + start_A[row * num_matrices + node]);
      std::copy(c_matTrans->get_coef() + row_C_start, c_matTrans->get_coef() + row_C_start + row_C_length,
            vals_C.begin() + start_C[row * num_matrices + node]);
   }
}

/** Stores the data (row indices and coefficients) for the linking columns in contiguous vectors for the A and C blocks.
 * These arrays provide the full column data across all blocks.
 */
void StochPresolverParallelColumns::store_linking_columns_data(std::vector<int>& idx_A, std::vector<int>& idx_C, std::vector<double>& vals_A,
      std::vector<double>& vals_C, const std::vector<int>& length_A, const std::vector<int>& length_C, const std::vector<int>& start_A,
      const std::vector<int>& start_C, const std::vector<int>& offset_A, const std::vector<int>& offset_C, const int num_matrices) {
   /* storing the data for the linking columns for all nodes except the root node. */
   for (int node = 0; node < nChildren; ++node) {
      if (!presolve_data.nodeIsDummy(node)) {
         /* sets pointers to the objective coefficients and the matrices that are relevant for the presolve */
         set_matrix_and_objective_pointers(node);

         assert(AmatTrans);
         assert(CmatTrans);

         get_linking_columns_data_node(idx_A, idx_C, vals_A, vals_C, AmatTrans.get(), CmatTrans.get(), length_A, length_C, start_A, start_C, offset_A,
               offset_C, node, num_matrices);
      }
   }

   PIPS_MPImaxArrayInPlace(idx_A);
   PIPS_MPImaxArrayInPlace(idx_C);
   /* we can use sum because the coefficients should only be on one node. As such, all other nodes should contribute 0
    * to the coefficient value */
   PIPS_MPIsumArrayInPlace(vals_A);
   PIPS_MPIsumArrayInPlace(vals_C);

   /* collecting the column data from node -1. This is performed after the max and sum operation to avoid the node -1
    * data being counted multiple times. Notes that Bmat and Dmat are stored as Amat and Cmat.
    */
   set_matrix_and_objective_pointers(-1);

   assert(AmatTrans);
   assert(BlmatTrans);
   assert(CmatTrans);
   assert(DlmatTrans);

   get_linking_columns_data_node(idx_A, idx_C, vals_A, vals_C, AmatTrans.get(), CmatTrans.get(), length_A, length_C, start_A, start_C, offset_A,
         offset_C, num_matrices - 2, num_matrices);
   get_linking_columns_data_node(idx_A, idx_C, vals_A, vals_C, BlmatTrans.get(), DlmatTrans.get(), length_A, length_C, start_A, start_C, offset_A,
         offset_C, num_matrices - 1, num_matrices);

#ifndef NDEBUG
   for (const int& idx : idx_A) {
      assert(idx != -1);
   }
   for (const int& idx : idx_C) {
      assert(idx != -1);
   }
#endif
}

/** Collects all of the non-empty linking columns and inserts them into a hashtable.
 *
 *  The column data must be previously collected from the nodes. The data is stored in a contiguous array, the non-zeros
 *  for a column are stored node-wise. For example, the column indices are stored as:
 *     [c1n1i1, c1n1i2, ..., c1n2i1, c1n2i2, ..., c2n1i1, c2n1i2, ... ]
 *  where c1n1i1 corresponds to index (i) 1 of column (c) 1 on node (n) 1. The node -1 indices are stored as the last
 *  entries for each column. Since there are nChildren, the indices are stored as nChildren + 1 (Bmat and Dmat) and
 *  nChildren + 2 (Blmat and Dlmat).
 *  The column coefficients are stored in the same way.
 *
 *  The factor for normalising the columns is taken from the first entry of the row. In the above example this would be
 *  r1n1v1.
 */
void StochPresolverParallelColumns::insert_linking_columns_into_hashtable(col_hashtable cols, std::vector<collib::colData>& col_data,
      std::vector<int>& col_index, const std::vector<int>& idx_A, const std::vector<int>& idx_C, const std::vector<double>& vals_A,
      const std::vector<double>& vals_C, const std::vector<int>& start_A, const std::vector<int>& start_C, const DenseVector<int>* nnz_col_orig,
      const DenseVector<double>* grad, const int num_matrices) {
   for (int col = 0; col < n_linking_vars; col++) {
      int nnz_col = (*nnz_col_orig)[col];
      int start_idx = col * num_matrices;
      int col_start_A = start_A[start_idx];
      int col_start_C = start_C[start_idx];
      double factor = 0.0;

      /* skip empty columns and singleton columns. These were skipped in previous steps. It would be possible to
       * identify these columns from the length of the column in the idx_{A,C} and val_{A,C} vectors.
       */
      if (nnz_col == 0 || nnz_col == 1)
         continue;

      /* computing the length of the column in the A matrix */
      int col_length_A = -col_start_A;
      if (col < n_linking_vars - 1)
         col_length_A += start_A[start_idx + num_matrices];
      else
         col_length_A += idx_A.size();

      /* computing the length of the column in the C matrix */
      int col_length_C = -col_start_C;
      if (col < n_linking_vars - 1)
         col_length_C += start_C[start_idx + num_matrices];
      else
         col_length_C += idx_C.size();

      /* extracting the factor as the first entry for the column. The column may not have any non-zeros in the A
       * matrix.
       */
      if (col_length_A > 0)
         factor = vals_A[col_start_A];
      else if (col_length_C > 0)
         factor = vals_C[col_start_C];
      else
         assert(false);
      assert(!PIPSisZero(factor));

      /* adding the indices and coefficients to the col_data vector */
      col_data.emplace_back(col, factor, (*grad)[col], col_length_A, idx_A.data() + col_start_A, vals_A.data() + col_start_A, col_length_C,
            idx_C.data() + col_start_C, vals_C.data() + col_start_C);

      /* computing the hash for the row and storing the support id */
      auto res = cols.emplace(col_data.back(), col);

      /* if the hash exists, then we update the support id of the row */
      if (!res.second)
         col_data.back().supportid = res.first->second;

      /* storing the row index to help with sorting when identifying parallel columns */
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
 *  If so, consider the different possible cases. If a column can be removed, the action is applied
 *  to the original matrices (not the copies).
 */
void StochPresolverParallelColumns::compare_columns_in_bucket(size_t start, size_t end, const std::vector<int>& col_index,
      const std::vector<collib::colData>& col_data, int& nColElims, int node, bool& infeasible, bool& unbounded) {
   assert(start >= 0);
   assert(start < end);
   assert(end <= col_data.size());

   if (infeasible || unbounded)
      return;

   if (col_data.size() == 0)
      return;

   /* computing the coefficient hashes for the columns in the bucket. */
   std::vector<size_t> coeff_hashes;
   for (size_t i = start; i < end; i++)
      coeff_hashes.push_back(col_data[col_index[i]].coeff_hash_value());

   for (size_t i = start; i < end; i++) {
      const int coeffidxi = i - start;
      const int cj = col_index[i];
      assert((size_t)cj >= 0 && (size_t)cj < col_data.size());
      const int colj_id = col_data[cj].id;
      const COL_INDEX colj(node, colj_id);

      /* if colj has been removed in the meanwhile do not continue with it */
      if (presolve_data.was_removed(colj))
         continue;

      /* pairwise comparision between all columns in the bucket. */
      for (size_t j = i + 1; j < end; j++) {
         const int coeffidxj = j - start;
         /* if at some point colj was removed we have to get a new colj */
         if (presolve_data.was_removed(colj))
            break;

         const int ck = col_index[j];
         assert((size_t)ck >= 0 && (size_t)ck < col_data.size());

         /* we only compare the rows that have the same coefficient hash */
         if (coeff_hashes[coeffidxi] != coeff_hashes[coeffidxj])
            continue;

         const int colk_id = col_data[ck].id;
         const COL_INDEX colk(node, colk_id);
         assert(colk_id != colj_id);

         /* if colk has been removed in the meanwhile do not continue with it */
         if (presolve_data.was_removed(colk))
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
         if (check_columns_are_parallel(col_data[cj], col_data[ck])) {
            if (PIPSisEQ(col_data[cj].cost_coeff / col_data[cj].factor, col_data[ck].cost_coeff / col_data[ck].factor))
               removed = two_parallel_columns(colj, colk, col_data[cj], col_data[ck], node);
            else
               removed = two_nearly_parallel_columns(colj, colk, col_data[cj], col_data[ck], node, infeasible, unbounded);

            /* if infeasibility or unboundedness is detected, we don't continue */
            if (infeasible || unbounded)
               return;
         }

         if (removed)
            ++nColElims;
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
   assert_if_then_else(node == -1, colj.index() < n_linking_vars && colk.index() < n_linking_vars, colj.index() < nA && colk.index() < nA);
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
      const collib::colData& col_datak, const int& node, bool& infeasible, bool& unbounded) const {
   if (infeasible || unbounded)
      return false;

   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(colj.is_node_valid(nChildren));
   assert(colk.is_node_valid(nChildren));
   assert_if_then_else(node == -1, colj.index() < n_linking_vars && colk.index() < n_linking_vars, colj.index() < nA && colk.index() < nA);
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
   if (fixed) {
      presolve_data.getPostsolver().notify_fixed_column(colj, lowerj, upperj, fixed_value, cost_coeffj, matrixA, matrixC);
      presolve_data.fix_column(colj, fixed_value, is_infeasible);

      /* if the column is a linking column, we mark the bounds as being outdated. */
      if (node == -1) {
         presolve_data.mark_linking_var_bounds_outdated();
      }
   }

   if (is_unbounded) {
      infeasible_message("Unboundedness identified in parallel columns", "StochPresolverParallelColumns.C", "two_nearly_parallel_columns");
      unbounded = unbounded || is_unbounded;
   }

   if (is_infeasible) {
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

   /* if the column is a linking column, we mark the bounds as being outdated. */
   if (node == -1) {
      presolve_data.mark_linking_var_bounds_outdated();
   }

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
