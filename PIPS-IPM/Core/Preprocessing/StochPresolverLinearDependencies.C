#include "StochPresolverLinearDependencies.h"

// TODO: don't add the right hand side - this is useless? We need to check that, for any row that is completely empty after linear combination, the
// rhs is empty.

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

int StochPresolverLinearDependencies::eliminate_linear_dependencies(int node) {
   int n_rows_removed = 0;

   if (presolve_data.nodeIsDummy(node))
      return n_rows_removed;

   BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const auto& bi_mat = *presolve_data.getSparseGenMatrix(bi_block);
   const auto& rhs_i = presolve_data.get_right_hand_sides(bi_block);

   /* Prefer shorter rows for pivoting. We bias the Markovitz criterion with the full row length. */
   BLOCK_INDEX ai_block(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
   const auto& ai_mat = presolve_data.getSparseGenMatrix(bi_block)->getStorageDynamic();

   std::vector<int> amat_len(ai_mat.n_rows());
   for (int i_row = 0; i_row < ai_mat.n_rows(); ++i_row)
      amat_len[i_row] = ai_mat.get_nnz(i_row);

   /* Reset switching criterion. */
   switch_to_dense = false;
   run_sparse_elimination(bi_mat, rhs_i, amat_len);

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

/** Coming from the sparse elimination, setup the dense data structures. Copy the active SparseStorageDynamic over to a DenseStorage */
void StochPresolverLinearDependencies::init_dense_from_sparse() {
   PIPSdebugMessage("Switching to dense gaussian elimination; %ld nnz left (%d x %d)", (int64_t)n_col_remaining * m_row_remaining, n_col_remaining,
         m_row_remaining);

   /* We have n_col_remaining + rhs + m_rows many columns in the elimination matrix. */
   elimination_matrix_dense = std::make_unique<DenseStorage>(m_row_remaining, n_col_remaining + 1 + m_rows);

   map_col_dense.resize(n_cols);
   map_row_dense.resize(m_rows);
   dense_row_permutation.resize(m_rows);

   /* Copy the entries from the sparse storage dynamic to the dense storage. The dense storage is compressed, so remember the mapping sparse->dense
    * for rows and columns. Eliminated columns are singletons. We iterate the sparse matrix and skip eliminated columns. */
   int row_pos = 0;
   for (int irow = 0; irow < elimination_matrix->n_rows(); ++irow) {

      if (is_row_eliminated[irow])
         continue;

      const auto row_ptr = elimination_matrix->getRowPtr(irow);

      for (int inz = row_ptr.start; inz < row_ptr.end; ++inz) {
         const int jcol = elimination_matrix->get_idx(inz);

         /* Skip eliminated columns. */
         if (jcol < n_cols && is_col_eliminated[jcol])
            continue;

         elimination_matrix_dense->M[irow][jcol] = elimination_matrix->get_coef(inz);
      }

      dense_row_permutation[row_pos] = row_pos;
      map_row_dense[row_pos] = irow;
      ++row_pos;
   }
   assert(m_row_remaining == row_pos);

   /* Setup the column mapping. */
   int col_pos = 0;
   for (int jcol = 0; jcol < n_cols; ++jcol) {
      /* Skip eliminated columns. */
      if (jcol < n_cols && is_col_eliminated[jcol])
         continue;

      map_col_dense[col_pos] = jcol;
      ++col_pos;
   }
   assert(n_col_remaining == col_pos);
}

/** Search for the next pivot of the gaussian elimination. Returns {irow_pivot, jcol_pivot}. */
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
      }
   }
}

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

/** Run sparse elimination. Breaks when matrix becomes too dense and sets switch_to_dense = true. */
void StochPresolverLinearDependencies::run_sparse_elimination(
      const SparseMatrix& mat, const DenseVector<double>& rhs, const std::vector<int>& row_bias) {
   init_sparse(mat, rhs);
   const int n_pivot = m_row_remaining;

   for (int i_pivot = 0; i_pivot < n_pivot; ++i_pivot) {
      /* Check density criterion. */
      // TODO use the one from MA48

      const auto [irow_pivot, jcol_pivot, irow_col_pos] = find_pivot_sparse(row_bias);

      /* Maybe break. */
      if (jcol_pivot == -1)
         break;

      assert(0 <= jcol_pivot && jcol_pivot < n_cols);
      assert(!is_row_eliminated[irow_pivot]);
      assert(!is_col_eliminated[jcol_pivot]);

      eliminate_pivot_sparse(irow_pivot, jcol_pivot, irow_col_pos);
   }
}

/** Setup sparse elimination. Initialized elimination matrices and column length lists. */
void StochPresolverLinearDependencies::init_sparse(const SparseMatrix& mat, const DenseVector<double>& rhs) {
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

   /* Add the diagonal to the matrices. */
   std::vector<double> ones(m_rows, 1.0);
   elimination_matrix->append_dense_column(rhs.elements());
   elimination_matrix->append_diagonal_matrix_columns(ones);

   elim_idx_buffer.resize(n_cols);
   elim_val_buffer.resize(n_cols);

   lookup.resize(n_cols + m_rows);

   /* Iterate all columns and setup the double linked column length lists. */
   list_n_elem_head.resize(n_cols);
   std::fill(list_n_elem_head.begin(), list_n_elem_head.end(), -1);

   /* Note, that we do not add our artificial columns to the lists, so these can never be picked as pivots. */
   for (int jcol = 0; jcol < n_cols; ++jcol) {
      const int nnz = elimination_matrix_transposed->get_nnz(jcol);
      assert(0 <= nnz && nnz < m_rows);

      /* Push jcol to the front if its length list. */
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

   /* Count empty rows. */
   for (int irow = 0; irow < m_rows; ++irow) {
      if (elimination_matrix->get_nnz(irow) == 0) {
         is_row_eliminated[irow] = true;
         --m_row_remaining;
      }
   }
}

/** Search for the next pivot of the gaussian elimination. Returns {irow_pivot, jcol_pivot, irow_col_pos} where irow_col_pos is the position of
 * irow_pivot in jcol_pivot (using the CSC matrix format). */
std::tuple<int, int, int> StochPresolverLinearDependencies::find_pivot_sparse(const std::vector<int>& row_bias) {
   int irow_pivot = -1;
   int jcol_pivot = -1;
   int irow_col_pos = -1;
   int n_col_searched = 0;
   int64_t best_markovitz_count = std::numeric_limits<int64_t>::infinity();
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

            /* Compute Markovitz count but bias it with the row length of the associated Amat. */
            const int64_t markovitz_count = (int64_t)(row_len - 1 + row_bias[irow]) * (int64_t)(col_len - 1);

            if (markovitz_count > best_markovitz_count)
               continue;

            /* Prefer large pivots (relative within the column). */
            const double pivot_to_max_ratio = abs_pivot / absmax_col_elem;
            if (markovitz_count == best_markovitz_count && pivot_to_max_ratio <= best_pivot_to_max_ratio)
               continue;

            /* Update pivot candidate. */
            best_pivot_to_max_ratio = pivot_to_max_ratio;
            best_markovitz_count = markovitz_count;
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

void StochPresolverLinearDependencies::eliminate_pivot_sparse(int irow_pivot, int jcol_pivot, int irow_col_pos) {
   assert(0 <= jcol_pivot && jcol_pivot < n_cols);
   assert(!is_col_eliminated[jcol_pivot]);
   assert(!is_row_eliminated[irow_pivot]);
   /* Eliminate the pivot and update the column length lists. First, pop all columns from the length lists that appear in the pivot row. We iterate
    * the pivot column and eliminate jcol in every row (except irow_pivot). Afterwards, get the new columns counts and push the columns of irow_pivot
    * back into the linked lists. */

   const auto row_ptr = elimination_matrix->getRowPtr(irow_pivot);
   const int* row_idx = elimination_matrix->get_idx() + row_ptr.start;

   /* Iterate the pivot row once, and pop all columns from the column length lists. Also, setup the lookup table for irow_pivot. */
   for (int inz = 0; inz < elimination_matrix->get_nnz(irow_pivot); ++inz) {
      const int jcol = row_idx[inz];

      lookup[jcol] = inz;

      /* Skip artificially added columns. */
      if (jcol >= n_cols)
         continue;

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

   /* Copy the pivot column into our buffers as we are going to modify the matrix. */
   const auto col_ptr = elimination_matrix_transposed->getRowPtr(jcol_pivot);
   const int* col_idx = elimination_matrix_transposed->get_idx() + col_ptr.start;
   const double* col_val = elimination_matrix_transposed->get_coef() + col_ptr.start;

   std::copy(col_idx, col_idx + col_ptr.end, elim_idx_buffer.begin());
   std::copy(col_val, col_val + col_ptr.end, elim_val_buffer.begin());

   assert(col_idx[irow_col_pos] == irow_pivot);
   const double pivot_elem = col_val[irow_col_pos];

   /* Iterate the column and eliminate. */
   for (int inz = 0; inz < col_ptr.end - col_ptr.start; ++inz) {

      /* Skip the pivot row. */
      if (inz == irow_col_pos)
         continue;

      const int irow_other = col_idx[inz];

      /* Skip rows that are already eliminated. */
      if (is_row_eliminated[irow_other])
         continue;

      const int irow_other_pivot_col_coef = col_val[inz];
      assert(irow_other != irow_pivot);

      /* We add -irow_other/col_val * irow_pivot to irow_other */
      const double factor = -irow_other_pivot_col_coef / pivot_elem;

      elimination_matrix->add_row_mult(irow_pivot, irow_other, factor, lookup, zero_tol);
   }

   is_col_eliminated[jcol_pivot] = true;
   is_row_eliminated[jcol_pivot] = true;
   --n_col_remaining;
   --m_row_remaining;

   /* Only the pivot row should be left in the pivot column. */
   assert(elimination_matrix_transposed->get_nnz(jcol_pivot) == 1);

   const auto row_ptr_after = elimination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_after = elimination_matrix->get_idx() + row_ptr_after.start;

   /* Finally, re-add all columns (except the pivot column) in our pivot row with their new lengths. Reset the lookup array. */
   for (int inz = 0; inz < elimination_matrix->get_nnz(irow_pivot); ++inz) {
      const int jcol = row_idx_after[inz];

      lookup[jcol] = -1;

      /* Skip artificially added columns and the pivot column. */
      if (jcol >= n_cols || jcol == jcol_pivot)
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
}