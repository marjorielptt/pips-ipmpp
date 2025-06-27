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

/** The presolve routine assumes that all columns are in their respective blocks. We are only considering the B and D
 * matrices in this presolve routine, as we are not detecting parallel columns in the linking variables.
 * TODO: extend the presolve to consider the linking variables
 */
PresolveStatus StochPresolverParallelColumns::applyPresolving() {
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   PresolveStatus status = PresolveStatus::DIDNOTFIND;

   PIPS_Bool infeasible = FALSE;
   PIPS_Bool unbounded = FALSE;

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
   presolve_data.getPostsolver().putLinkingVarsSyncEvent();

   /* first hash support of all columns then per hashbucket hash coeffs to find (nearly) parallel columns */
   int n_removed_run = 0;

   /* we need to investigate the block and linking row matrices. These are the (B, Bl) and (D, Dl) matrix pairs. We
    * don't consider the linking columns in this test.
    * TODO: extend the test to include linking columns
    */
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
               DlmatTrans.get(), currNnzColChild, gChild);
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
               compare_columns_in_bucket(start, end, col_index, col_data, n_removed_run, node, infeasible, unbounded);
            }

            start = end;
         }

         if (infeasible || unbounded)
            break;
      }
   }

   /* TODO: some not necessary? */
   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyBoundChanges();
   presolve_data.allreduceObjOffset();

   /* TODO: add detection for linking constraints */

   PIPS_MPIgetSumInPlace(n_removed_run, MPI_COMM_WORLD);
   PIPS_MPIgetMaxInPlace(infeasible, MPI_COMM_WORLD);
   PIPS_MPIgetMaxInPlace(unbounded, MPI_COMM_WORLD);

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

/** If it is no dummy child, sets pointers to the matrices:
 * For the matrix blocks B and D and their transposed matrices.
 * Sets the pointers to currNnzColChild.
 * Sets mA and nA correctly.
 */
void StochPresolverParallelColumns::set_matrix_pointers(int node) {
   assert(-1 <= node && node < nChildren);

   BLOCK_INDEX B_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   BLOCK_INDEX Bl_block(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node);
   BLOCK_INDEX D_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node);
   BLOCK_INDEX Dl_block(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node);

   if (node == -1) {
      assert(false);
   }
   else {
      if (!presolve_data.nodeIsDummy(node)) {
         /* EQUALITY_SYSTEM */
         Bmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(B_block)->getStorageDynamic());
         BmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(B_block)->getStorageDynamicTransposed());

         Blmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamic());
         BlmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Bl_block)->getStorageDynamicTransposed());

         /* INEQUALITY_SYSTEM */
         Dmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(D_block)->getStorageDynamic());
         DmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(D_block)->getStorageDynamicTransposed());

         Dlmat = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamic());
         DlmatTrans = std::make_unique<SparseStorageDynamic>(presolve_data.getSparseGenMatrix(Dl_block)->getStorageDynamicTransposed());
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

/** setting the pointers for the objective coefficients. */
void StochPresolverParallelColumns::set_objective_pointers(int node) {
   assert(-1 <= node && node < nChildren);
   assert(!presolve_data.nodeIsDummy(node));

   if (node != -1)
      gChild = &getSimpleVecFromColStochVec(*presolve_data.getPresProb().objective_gradient, node);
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
   BmatTrans->sort();
   BlmatTrans->sort();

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
      const std::vector<collib::colData>& col_data, int& nColElims, int node, PIPS_Bool& infeasible, PIPS_Bool& unbounded) {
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
               removed = two_parallel_columns(colj, colk, col_data[cj], col_data[ck]);
            else
               removed = two_nearly_parallel_columns(colj, colk, col_data[cj], col_data[ck], infeasible, unbounded);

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
      const COL_INDEX& colj, const COL_INDEX& colk, const collib::colData& col_dataj, const collib::colData& col_datak) {
   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(colj.is_node_valid(nChildren));
   assert(colk.is_node_valid(nChildren));
   assert(colj.index() < nA && colk.index() < nA);
   assert(col_dataj.hash_value() == col_datak.hash_value());
   assert(col_dataj.coeff_hash_value() == col_datak.coeff_hash_value());

   const double factor = col_dataj.factor / col_datak.factor;

   /* one of the cols can be discarded */
   remove_redundant_parallel_column(colj, colk, factor);

   return true;
}

/** two columns are parallel in their constraint's coefficients, but the objective coefficients have a different ratio.
 * In this case, one of the columns may be fixed based on the dual solutions
 */
bool StochPresolverParallelColumns::two_nearly_parallel_columns(const COL_INDEX& colj, const COL_INDEX& colk, const collib::colData& col_dataj,
      const collib::colData& col_datak, PIPS_Bool& infeasible, PIPS_Bool& unbounded) const {
   if (infeasible || unbounded)
      return false;

   assert(!colj.is_empty());
   assert(!colk.is_empty());
   assert(colj.is_node_valid(nChildren));
   assert(colk.is_node_valid(nChildren));
   assert(colj.index() < nA && colk.index() < nA);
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
void StochPresolverParallelColumns::remove_redundant_parallel_column(const COL_INDEX& colj, const COL_INDEX& colk, const double factor) {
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
      std::cout << "TRACKING_col: removal of tracked col " << colj << " as parallel and redundant to col " << colk << "\n";

   if (presolve_data.isTrackedColumn(colk))
      std::cout << "TRACKING_col: removal of col " << colj << " as parallel and redundant to tracked col " << colk << "\n";

   /* removing the column from the problem. The variable is fixed to zero, because its value is aggregated into the new
    * variable k.
    */
   presolve_data.remove_column(colj);
   assert(!is_infeasible);
}
