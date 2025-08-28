#include "StochPresolverLinearDependencies.h"

StochPresolverLinearDependencies::StochPresolverLinearDependencies(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

PresolveStatus StochPresolverLinearDependencies::applyPresolving() {
   PresolveStatus status = PresolveStatus::DIDNOTFIND;
   int n_rows_removed = 0;

   for (int i_node = 0; i_node < nChildren; ++i_node) {
      n_rows_removed += eliminate_linear_dependencies(i_node);
   }

   if (n_rows_removed > 0)
      status = PresolveStatus::SUCCESS;

   return status;
}

/** Run presolver for node, find linear dependent rows in the B_i block, and eliminate these. The Gaussian elimination is run in two steps, first,
 * we run a sparse version, then, once the remaining submatrix has become sufficiently dense, we switch to a dense Gauss elimination. The density
 * check only applies to the B_i part of the matrix (e.g., the pivoting part), not to the appended identity block. */
int StochPresolverLinearDependencies::eliminate_linear_dependencies(int node) {
   int n_rows_removed = 0;

   if (presolve_data.nodeIsDummy(node))
      return n_rows_removed;

   BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const auto& bi_mat = *presolve_data.getSparseGenMatrix(bi_block);

   /* Prefer shorter rows for pivoting. We bias the Markovitz criterion with the full row length. */
   BLOCK_INDEX ai_block(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
   const auto& ai_mat = presolve_data.getSparseGenMatrix(bi_block)->getStorageDynamic();

   std::vector<int> nnz_row_amat(ai_mat.n_rows());
   for (int i_row = 0; i_row < ai_mat.n_rows(); ++i_row)
      nnz_row_amat[i_row] = ai_mat.get_nnz(i_row);

   /* Reset switching criterion. */
   switch_to_dense = false;
   run_sparse_elimination(bi_mat, nnz_row_amat);

   if (switch_to_dense) {
      run_dense_elimination();
   }

   /* The Gaussian elimination finished. Any rows that have not yet been eliminated but are empty are linearly dependent. The linear combination
    * required to get these rows is encoded in the columns [n_cols + 1,..,n_cols + n_rows]. We iterate the empty local B_i rows, apply the linear
    * combination to A_i and buffer the non-zero counters. If a row becomes completely empty, e.g., A_i is empty after linear combination, then also
    * rhs[i] must be zero. Else, we are infeasible. */

   /* Remove the linearly dependent rows and store on poststack. */
   assert(false && "TODO");

   return n_rows_removed;
}

/** Coming from the sparse elimination, setup the dense data structures. Copy the active SparseStorageDynamic matrices over to DenseStorage. */
void StochPresolverLinearDependencies::init_dense_from_sparse() {
   PIPSdebugMessage("Switching to dense gaussian elimination; %ld nnz left (%d x %d)", (int64_t)n_col_remaining * m_row_remaining, n_col_remaining,
         m_row_remaining);

   /* We have n_col_remaining + m_rows many columns in the elimination matrix. */
   elimination_matrix_dense = std::make_unique<DenseStorage>(m_row_remaining, n_col_remaining);
   linear_combination_matrix_dense = std::make_unique<DenseStorage>(m_row_remaining, m_rows);

   map_col_dense.resize(n_cols);
   map_row_dense.resize(m_rows);
   dense_row_permutation.resize(m_rows);

   /* Copy the entries from the sparse storage dynamic to the dense storage. The dense storage is compressed, so remember the mapping sparse->dense
    * for rows and columns. We iterate the sparse matrix and skip eliminated columns. */
   int row_pos = 0;
   for (int irow = 0; irow < elimination_matrix->n_rows(); ++irow) {

      if (is_row_eliminated[irow])
         continue;

      const auto row_ptr = elimination_matrix->getRowPtr(irow);

      for (int inz = row_ptr.start; inz < row_ptr.end; ++inz) {
         const int jcol = elimination_matrix->get_idx(inz);
         assert(0 <= jcol && jcol < n_cols);

         /* Skip eliminated columns. */
         if (is_col_eliminated[jcol])
            continue;

         elimination_matrix_dense->M[irow][jcol] = elimination_matrix->get_coef(inz);
      }

      dense_row_permutation[row_pos] = row_pos;
      map_row_dense[row_pos] = irow;
      ++row_pos;
   }
   assert(m_row_remaining == row_pos);

   /* Now, copy the linear combination matrix. */
   for (int irow = 0; irow < linear_combination_matrix->n_rows(); ++irow) {

      if (is_row_eliminated[irow])
         continue;

      const auto row_ptr = linear_combination_matrix->getRowPtr(irow);

      for (int inz = row_ptr.start; inz < row_ptr.end; ++inz) {
         const int jcol = linear_combination_matrix->get_idx(inz);

         linear_combination_matrix_dense->M[irow][jcol] = linear_combination_matrix->get_coef(inz);
      }
   }

   /* Setup the column mapping. */
   int col_pos = 0;
   for (int jcol = 0; jcol < n_cols; ++jcol) {

      /* Skip eliminated columns. */
      if (is_col_eliminated[jcol])
         continue;

      map_col_dense[col_pos] = jcol;
      ++col_pos;
   }
   assert(n_col_remaining == col_pos);
}

/** Search for the next pivot of the gaussian elimination. Returns {irow_pivot, jcol_pivot}. In contrast to find_pivot_sparse, we only check the
 * Markovitz tolerance here and no longer care about sparsity. */
std::pair<int, int> StochPresolverLinearDependencies::find_pivot_dense() {

   if (n_col_remaining == 0 || m_row_remaining == 0)
      return {-1, -1};

   for (int irow_remaining = 0; irow_remaining < m_row_remaining; ++irow_remaining) {
      const int irow = dense_row_permutation[irow_remaining];

      assert(!is_row_eliminated[irow]);

      const auto [absmax_row_val, absmax_row_col] = elimination_matrix_dense->absmax_row(irow);

      /* If the row is empty, move it to the back and remove it from the active rows. We do not mark the row as removed however! */
      if (absmax_row_val < zero_tol) {
         const auto other = dense_row_permutation[m_row_remaining - 1];
         dense_row_permutation[m_row_remaining - 1] = irow;
         dense_row_permutation[irow_remaining] = other;

         --m_row_remaining;
         /* Move irow_remaining back as we need to check 'other' in the next iteration. */
         --irow_remaining;
      }

      const auto [absmax_col_val, _] = elimination_matrix_dense->absmax_col(absmax_row_col);

      if (absmax_row_val > minimum_pivot && absmax_row_val >= markovitz_tol * absmax_col_val) {
         return {irow, absmax_row_col};
      }
   }

   return {-1, -1};
}

/** Eliminate the pivot column using the pivot row in the dense matrix. */
void StochPresolverLinearDependencies::eliminate_pivot_dense(int irow_pivot, int jcol_pivot) {
   assert(0 <= irow_pivot && irow_pivot < m_row_remaining);
   assert(0 <= jcol_pivot && jcol_pivot < n_col_remaining);

   const double pivot_elem = elimination_matrix_dense->M[irow_pivot][jcol_pivot];

   /* First, swap pivot row and pivot column to the back of the active sub matrix. */
   const auto other = dense_row_permutation[m_row_remaining - 1];
   dense_row_permutation[m_row_remaining - 1] = irow_pivot;
   dense_row_permutation[irow_pivot] = other;

   /* Update irow_pivot to its new position at the back of the matrix. */
   irow_pivot = m_row_remaining - 1;

   elimination_matrix_dense->swap_columns(jcol_pivot, n_col_remaining - 1);

   /* Eliminate jcol_pivot with irow_pivot in the remaining active rows. */
   for (int irow_remaining = 0; irow_remaining < m_row_remaining - 1; ++irow_remaining) {
      const int irow = dense_row_permutation[irow_remaining];

      const double target_jcol_pivot = elimination_matrix_dense->M[irow][jcol_pivot];

      if (!PIPSisZero(target_jcol_pivot, zero_tol)) {
         const double factor = target_jcol_pivot / pivot_elem;

         elimination_matrix_dense->add_row_mult(irow_pivot, irow, factor, zero_tol);
         linear_combination_matrix_dense->add_row_mult(irow_pivot, irow, factor, zero_tol);
      }
   }
}

/** Run the dense elimination part. Switch from the sparse elimination and continue the elimination loop. */
void StochPresolverLinearDependencies::run_dense_elimination() {
   init_dense_from_sparse();
   const int n_pivot = m_row_remaining;

   for (int i_pivot = 0; i_pivot < n_pivot; ++i_pivot) {
      const auto [irow_pivot, jcol_pivot] = find_pivot_dense();

      /* Maybe break. This can happen if we are either done or were unable to find a pivot. */
      if (jcol_pivot == -1)
         break;

      assert(0 <= jcol_pivot && jcol_pivot < n_cols);
      assert(!is_row_eliminated[irow_pivot]);
      assert(!is_col_eliminated[jcol_pivot]);

      eliminate_pivot_dense(irow_pivot, jcol_pivot);
   }
}

/** Run sparse elimination. Breaks when matrix becomes too dense and sets switch_to_dense = true.
 *
 * For the sparse elimination, we prefer short columns for finding the next pivoting candidate. We iterate the shortest columns until we find a
 * pivot row with acceptable properties. The column lengths are tracked using list_n_elem_head (see comment further down).
 *
 * After finding a suitable {irow_pivot, jcol_pivot} pair, we eliminate jcol_pivot from all remaining, active rows and mark irow_pivot and
 * jcol_pivot as inactive.
 *
 * This process continues until either all rows are marked inactive, all columns are marked inactive, or the density threshold is hit. In the
 * latter case, elimination switches to dense processing.
 *
 * @note during pivoting, we check multiple rows and columns as potential pivots. We take the (i,j) entry as pivot, that fullfills the Markovitz
 * criterion
 *   |a_ij| > markovitz_tol * max_k |a_kj|.
 * To reduce fill in, we check multiple rows and columns for potential pivot candidates. In total, we search all rows of the shortest 'ncol_search'
 * columns. We always prefer row, column combinations that produce less fill-in, so where nnz(row) * nnz(column) is minimized. For nnz(row), we use
 * nnz(amat) + nnz(bmat), to avoid picking absolutely dense rows in A_i. This is a heuristic as A_i is not being updated during elimination.
 */
void StochPresolverLinearDependencies::run_sparse_elimination(const SparseMatrix& mat, const std::vector<int>& nnz_row_amat) {
   init_sparse(mat);
   const int n_pivot = m_row_remaining;

   for (int i_pivot = 0; i_pivot < n_pivot; ++i_pivot) {
      /* Check density criterion. */
      // TODO use the one from MA48

      const auto [irow_pivot, jcol_pivot, irow_col_pos] = find_pivot_sparse(nnz_row_amat);

      /* Maybe break. */
      if (jcol_pivot == -1)
         break;

      assert(0 <= jcol_pivot && jcol_pivot < n_cols);
      assert(!is_row_eliminated[irow_pivot]);
      assert(!is_col_eliminated[jcol_pivot]);

      eliminate_pivot_sparse(irow_pivot, jcol_pivot, irow_col_pos);
   }
}

/** Setup sparse elimination. Initialize elimination matrices and column length lists. Eliminates empty columns and empty rows. */
void StochPresolverLinearDependencies::init_sparse(const SparseMatrix& mat) {
   std::tie(m_rows, n_cols) = mat.n_rows_columns();
   std::tie(m_row_remaining, n_col_remaining) = mat.n_rows_columns();

   /* Setup the elimination matrices. */
   auto [elimination_matrix_copy, elimination_matrix_transposed_copy] = mat.getStorageDynamic().copy_initialize_transposed();

   elimination_matrix.reset(elimination_matrix_copy.release());
   elimination_matrix_transposed.reset(elimination_matrix_transposed_copy.release());

   is_row_eliminated.resize(m_rows);
   is_col_eliminated.resize(n_cols);

   std::fill(is_row_eliminated.begin(), is_row_eliminated.end(), false);
   std::fill(is_col_eliminated.begin(), is_col_eliminated.end(), false);

   /* Setup the linear combination matrices, forming [B_i I]. */
   linear_combination_matrix = std::make_unique<SparseStorageDynamic>(m_rows, m_rows, (int64_t)m_rows * 5, 4);

   std::vector<double> ones(m_rows, 1.0);
   linear_combination_matrix->append_diagonal_matrix_columns(ones);

   /* Initialize the elimination buffers. */
   idx_buffer_elim.resize(m_rows);
   val_buffer_elim.resize(m_rows);

   lookup_elim.resize(n_cols);
   lookup_lincomb.resize(m_rows);
   std::fill(lookup_elim.begin(), lookup_elim.end(), -1);
   std::fill(lookup_lincomb.begin(), lookup_lincomb.end(), -1);

   /* Iterate all pivot columns and setup the doubly linked column length lists. */
   list_n_elem_head.resize(n_cols);
   std::fill(list_n_elem_head.begin(), list_n_elem_head.end(), -1);

   for (int jcol = 0; jcol < n_cols; ++jcol) {
      const int nnz = elimination_matrix_transposed->get_nnz(jcol);
      assert(0 <= nnz && nnz < m_rows);

      /* Push jcol to the front if its length list. Eliminate empty columns right away. */
      if (nnz == 0) {
         is_col_eliminated[jcol] = true;
         --n_col_remaining;
      }
      else {
         const int head = list_n_elem_head[nnz];
         list_n_elem_head[nnz] = jcol;
         next[jcol] = head;
         prev[jcol] = -1;
         if (head != -1) {
            prev[head] = jcol;
         }
      }
   }

   /* Count empty rows and eliminate those, too. */
   for (int irow = 0; irow < m_rows; ++irow) {
      if (elimination_matrix->get_nnz(irow) == 0) {
         is_row_eliminated[irow] = true;
         --m_row_remaining;
      }
   }
}

/** Search for the next pivot of the Gaussian elimination. Returns {irow_pivot, jcol_pivot, irow_col_pos} where irow_col_pos is the position of
 * irow_pivot in jcol_pivot (using the CSC matrix format).
 *
 * This method searches the shortest 'ncol_search' columns for suitable pivot row-column combinations. Pivot elements a_ij are required to
 * fulfill the markovitz criterion
 *   |a_ij| > markovitz_tol * max_k |a_kj|.
 * We always prefer row-column combinations which produce less fill in, e.g, for which nnz(row) * nnz(column) is minimized. In case of a tie, we
 * use the more stable looking row. The nnz(row) is computed as the full length of the row, so nnz(amat) + nnz(bmat); artificial columns are
 * ignored here! This is a heuristic as A_i is not being updated during elimination. */
std::tuple<int, int, int> StochPresolverLinearDependencies::find_pivot_sparse(const std::vector<int>& nnz_row_amat) {
   int irow_pivot = -1;
   int jcol_pivot = -1;
   int irow_col_pos = -1;
   int n_col_searched = 0;
   int64_t best_fill_in = std::numeric_limits<int64_t>::infinity();
   double best_pivot_to_max_ratio = 0.0;

   if (n_col_remaining == 0 || m_row_remaining == 0)
      return {irow_pivot, jcol_pivot, irow_col_pos};

   /* Starting from 1, walk short columns and search for a suitable pivot. */
   for (int col_len = 1; col_len <= m_rows; ++col_len) {

      /* Check all columns with length col_len. */
      for (int jcol = list_n_elem_head[col_len]; jcol >= -1; jcol = next[jcol]) {
         assert(!is_col_eliminated[jcol]);

         const double absmax_col_elem = elimination_matrix_transposed->get_abs_max(jcol);

         assert(elimination_matrix_transposed->get_nnz(jcol) == col_len);

         /* Skip the column and do not count it as searched if its abs_max is too small. */
         if (absmax_col_elem < minimum_pivot)
            continue;

         const double markovitz_criterion = std::min(minimum_pivot, markovitz_tol * absmax_col_elem);

         /* Iterate the column and find the best pivot. */
         const auto& col_ptr = elimination_matrix_transposed->getRowPtr(jcol);
         const int* row_idx = elimination_matrix_transposed->get_idx() + col_ptr.start;
         const double* val = elimination_matrix_transposed->get_coef();

         for (int inz = 0; inz < col_len; ++inz) {
            const int irow = row_idx[inz];
            const double abs_pivot = std::fabs(val[inz]);

            assert(!is_row_eliminated[irow]);

            /* Require |a_ij| > markovitz_tol * max_k |a_kj|. */
            if (abs_pivot < markovitz_criterion)
               continue;

            const int row_len = elimination_matrix->get_nnz(irow);

            /* Compute fill_in of the complete row, e.g., [A_i B_i]. */
            const int64_t fill_in = (int64_t)(row_len - 1 + nnz_row_amat[irow]) * (int64_t)(col_len - 1);

            /* Always prefer less fill-in. */
            if (fill_in > best_fill_in)
               continue;

            /* Prefer large pivots (relative within the column). */
            const double pivot_to_max_ratio = abs_pivot / absmax_col_elem;
            if (fill_in == best_fill_in && pivot_to_max_ratio <= best_pivot_to_max_ratio)
               continue;

            /* Update pivot candidate. */
            best_pivot_to_max_ratio = pivot_to_max_ratio;
            best_fill_in = fill_in;
            irow_pivot = irow;
            jcol_pivot = jcol;
            irow_col_pos = inz;
         }

         ++n_col_searched;
         if (n_col_searched >= ncol_search && best_pivot_to_max_ratio >= 0)
            break;
      }

      if (n_col_searched >= ncol_search && best_pivot_to_max_ratio >= 0)
         break;
   }

   return {irow_pivot, jcol_pivot, irow_col_pos};
}

/** Eliminate all other jcol entries using irow as pivot row. Updates the linear combinations matrix. */
void StochPresolverLinearDependencies::eliminate_pivot_sparse(int irow_pivot, int jcol_pivot, int irow_col_pos) {
   assert(0 <= jcol_pivot && jcol_pivot < n_cols);
   assert(!is_col_eliminated[jcol_pivot]);
   assert(!is_row_eliminated[irow_pivot]);
   /* Eliminate the pivot and update the column length lists. First, pop all columns from the length lists that appear in the pivot row. We iterate
    * the pivot column and eliminate jcol in every row (except irow_pivot). Afterwards, get the new columns counts and push the columns of irow_pivot
    * back into the linked lists. */

   const auto row_ptr_elim = elimination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_elim = elimination_matrix->get_idx() + row_ptr_elim.start;

   /* Iterate the pivot row once, and pop all columns from the column length lists. Also, setup the lookup table for irow_pivot. */
   for (int inz = 0; inz < elimination_matrix->get_nnz(irow_pivot); ++inz) {
      const int jcol = row_idx_elim[inz];
      assert(0 <= jcol && jcol < n_cols);

      lookup_elim[jcol] = inz;

      const int jcol_next = next[jcol];
      const int jcol_prev = prev[jcol];

      if (jcol_next >= 0)
         prev[jcol_next] = jcol_prev;

      if (jcol_prev >= 0)
         next[jcol_prev] = jcol_next;
      else {
         const int jcol_len = elimination_matrix_transposed->get_nnz(jcol);
         assert(list_n_elem_head[jcol_len] == jcol);
         list_n_elem_head[jcol_len] = jcol_next;
      }
   }

   const auto row_ptr_lincomb = linear_combination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_lincomb = linear_combination_matrix->get_idx() + row_ptr_lincomb.start;

   /* Setup the lookup table for the linear combinations part of irow_pivot. */
   for (int inz = 0; inz < linear_combination_matrix->get_nnz(irow_pivot); ++inz) {
      const int irow = row_idx_lincomb[inz];
      assert(0 <= irow && irow < m_rows);

      lookup_lincomb[irow] = inz;
   }

   /* Copy the pivot column into our buffers as we are going to modify the matrix. */
   const auto col_ptr = elimination_matrix_transposed->getRowPtr(jcol_pivot);
   const int* col_idx = elimination_matrix_transposed->get_idx() + col_ptr.start;
   const double* col_val = elimination_matrix_transposed->get_coef() + col_ptr.start;

   std::copy(col_idx, col_idx + col_ptr.end, idx_buffer_elim.begin());
   std::copy(col_val, col_val + col_ptr.end, val_buffer_elim.begin());

   assert(col_idx[irow_col_pos] == irow_pivot);
   const double pivot_elem = col_val[irow_col_pos];

   /* Iterate the column and eliminate. */
   for (int inz = 0; inz < col_ptr.end - col_ptr.start; ++inz) {

      /* Skip the pivot row. */
      if (inz == irow_col_pos)
         continue;

      const int irow_other = idx_buffer_elim[inz];

      /* Skip rows that are already eliminated. */
      if (is_row_eliminated[irow_other])
         continue;

      const int irow_other_pivot_col_coef = val_buffer_elim[inz];
      assert(irow_other != irow_pivot);

      /* We add -irow_other/col_val * irow_pivot to irow_other */
      const double factor = -irow_other_pivot_col_coef / pivot_elem;

      elimination_matrix->add_row_mult(irow_pivot, irow_other, factor, lookup_elim, zero_tol);
      linear_combination_matrix->add_row_mult(irow_pivot, irow_other, factor, lookup_lincomb, zero_tol);
   }

   is_col_eliminated[jcol_pivot] = true;
   is_row_eliminated[jcol_pivot] = true;
   --n_col_remaining;
   --m_row_remaining;

   const auto row_ptr_after = elimination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_after = elimination_matrix->get_idx() + row_ptr_after.start;

   /* Finally, re-add all columns (except the pivot column) in our pivot row with their new lengths. Reset the lookup array. */
   for (int inz = 0; inz < elimination_matrix->get_nnz(irow_pivot); ++inz) {
      const int jcol = row_idx_after[inz];
      assert(0 <= jcol && jcol < n_cols);

      lookup_elim[jcol] = -1;

      /* Skip the pivot column. */
      if (jcol == jcol_pivot)
         continue;

      assert(!is_col_eliminated[jcol]);
      const int col_len = elimination_matrix_transposed->get_nnz(jcol);

      const int head = list_n_elem_head[col_len];
      list_n_elem_head[col_len] = jcol;
      next[jcol] = head;
      prev[jcol] = -1;
      if (head != -1)
         prev[head] = jcol;
   }

   /* Reset the linear combinations matrix lookup table. */
   for (int inz = 0; inz < linear_combination_matrix->get_nnz(irow_pivot); ++inz) {
      const int irow = row_idx_lincomb[inz];
      assert(0 <= irow && irow < m_rows);

      lookup_lincomb[irow] = -1;
   }
}