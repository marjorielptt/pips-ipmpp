// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverLinearDependencies.h"

StochPresolverLinearDependencies::StochPresolverLinearDependencies(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb, "LinDependencies") {
}

/** On each odd call (so the 1st, 3rd, ..) to applyPresolving)(), this presolver runs on all child nodes. On each even call (so 2nd, 4th, ..), it
 * runs on the root node exclusively. This is implemented to be able to call the permutation presolver in-between and move rows for which B_i has
 * been eliminated but A_i is non-empty to the B_0 block and include them in the next call when processing B_0. */
void StochPresolverLinearDependencies::run(bool& infeasible, bool& unbounded) {
   ++n_calls;

   /* On odd calls, run the child nodes, on even calls, run the root node. */
   if (n_calls % 2 == 1) {
      for (int i_node = 0; i_node < nChildren; ++i_node) {
         eliminate_linear_dependencies(i_node, infeasible);

         if (infeasible)
            break;
      }

      /* Allreduce is only needed for non-root elimination. */
      PIPS_MPIgetLogicOrInPlace(infeasible);

      /* Presolver only touches non-zeros of linking columns. */
      presolve_data.allreduceAndApplyNnzChanges();
   }
   else {
      eliminate_linear_dependencies(-1, infeasible);
   }
}

/** Return whether we should switch to the dense elimination. */
bool StochPresolverLinearDependencies::should_switch_to_dense() const {
   const double density = static_cast<double>(elimination_matrix->get_nnz()) / n_col_remaining / m_row_remaining;

   /* Switch if we have gotten too dense, e.g., nnz_sparse / nnz_dense >= threshold. Require the matrix to still be somewhat large, and that we have
    * eliminated all singleton columns. */
   return density >= density_threshold && n_col_remaining > 500 && m_row_remaining >= 500 && list_n_elem_head[1] == -1;
}

/** Mark a row as inactive. It either was used for elimination or became empty during elimination. */
void StochPresolverLinearDependencies::mark_row_inactive(int irow) {
   assert(0 <= irow && irow < m_rows);
   assert(is_row_active[irow]);

   is_row_active[irow] = false;
   --m_row_remaining;
}

/** Mark a row as linearly dependent. Also marks the row inactive. Row became empty during elimination. */
void StochPresolverLinearDependencies::mark_row_lindep(int irow) {
   assert(0 <= irow && irow < m_rows);
   assert(!is_row_lindep[irow]);

   mark_row_inactive(irow);
   is_row_lindep[irow] = true;
}

/** Mark a column as inactive. It either was used for elimination or became empty during elimination. */
void StochPresolverLinearDependencies::mark_col_inactive(int jcol) {
   assert(0 <= jcol && jcol < n_cols);
   assert(is_col_active[jcol]);

   is_col_active[jcol] = false;
   --n_col_remaining;
}

/** Run presolver for node, find linear dependent rows in the B_i block, and eliminate these. The Gaussian elimination is run in two steps, first,
 * we run a sparse version, then, once the remaining submatrix has become sufficiently dense, we switch to a dense Gauss elimination. The density
 * check only applies to the B_i part of the matrix (e.g., the pivoting part), not to the appended identity block. */
void StochPresolverLinearDependencies::eliminate_linear_dependencies(int node, bool& infeasible) {

   if (presolve_data.nodeIsDummy(node))
      return;

   BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const auto& bi_mat = *presolve_data.getSparseGenMatrix(bi_block);

   /* No need to run if the bi_mat does not contain any non-zeros. */
   if (bi_mat.isEmpty())
      return;

   PIPSdebugMessage("Running linear dependencies check for node %d", node);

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

   /* The Gaussian elimination finished. It may have finished because it became numerically unstable. We don't care about this here. Instead, we
    * simply remove all linearly dependent rows we have found so far. The linear combination required to get these rows is encoded in the columns
    * [n_cols + 1,..,n_cols + n_rows]. We iterate the empty local B_i rows, apply the linear combination to A_i and buffer the non-zero counters. If a
    * row becomes completely empty, e.g., A_i is empty after linear combination, then also rhs[i] must be zero. Else, we are infeasible. */
   eliminate_linearly_dependent_rows(node, infeasible);

   return;
}

/** Coming from the sparse elimination, setup the dense data structures. Copy the active SparseStorageDynamic matrices over to DenseStorage. */
void StochPresolverLinearDependencies::init_dense_from_sparse() {

#ifndef NDEBUG
   /* All empty rows and columns should have been marked inactive. */
   for (int irow = 0; irow < elimination_matrix->n_rows(); ++irow) {
      if (elimination_matrix->get_nnz(irow) == 0)
         assert(!is_row_active[irow]);
   }

   for (int jcol = 0; jcol < elimination_matrix_transposed->n_rows(); ++jcol) {
      if (elimination_matrix_transposed->get_nnz(jcol) == 0)
         assert(!is_col_active[jcol]);
   }
#endif

   PIPSdebugMessage("Switching to dense gaussian elimination; %ld nnz left (%d x %d)", (int64_t)n_col_remaining * m_row_remaining, n_col_remaining,
         m_row_remaining);

   /* We have n_col_remaining + m_rows many columns in the elimination matrix. */
   elimination_matrix_dense = std::make_unique<DenseStorage>(m_row_remaining, n_col_remaining);
   linear_combination_matrix_dense = std::make_unique<DenseStorage>(m_row_remaining, m_rows);

   map_col_from_dense.resize(n_cols);
   map_col_to_dense.resize(n_cols);
   map_row_from_dense.resize(m_rows);
   map_row_to_dense.resize(m_rows);

   dense_row_permutation.resize(m_rows);

   /* Setup the column mappings. */
   int col_pos = 0;
   for (int jcol = 0; jcol < n_cols; ++jcol) {

      /* Skip eliminated columns. */
      if (!is_col_active[jcol]) {
         map_col_from_dense[jcol] = -1;
         map_col_to_dense[jcol] = -1;
         continue;
      }
      map_col_to_dense[jcol] = col_pos;

      map_col_from_dense[col_pos] = jcol;
      ++col_pos;
   }
   assert(n_col_remaining == col_pos);

   /* Copy the entries from the sparse storage dynamic to the dense storage. The dense storage is compressed, so remember the mapping sparse->dense
    * for rows and columns. We iterate the sparse matrix and skip eliminated columns. */
   int irow_dense = 0;
   for (int irow = 0; irow < elimination_matrix->n_rows(); ++irow) {

      /* Don't copy rows that have been used for pivoting or that have been already proven to be linearly dependent. */
      if (!is_row_active[irow]) {
         assert(elimination_matrix->get_nnz(irow) == 0);
         map_row_from_dense[irow] = -1;
         map_row_to_dense[irow] = -1;
         continue;
      }

      const auto row_ptr = elimination_matrix->getRowPtr(irow);

      for (int inz = row_ptr.start; inz < row_ptr.end; ++inz) {
         const int jcol = elimination_matrix->get_idx(inz);
         assert(0 <= jcol && jcol < n_cols);
         assert(is_col_active[jcol]);

         const int jcol_dense = map_col_to_dense[jcol];
         assert(0 <= jcol_dense && jcol_dense < n_col_remaining);

         elimination_matrix_dense->M[irow_dense][jcol_dense] = elimination_matrix->get_coef(inz);
      }

      dense_row_permutation[irow_dense] = irow_dense;
      map_row_from_dense[irow_dense] = irow;
      map_row_to_dense[irow] = irow_dense;
      ++irow_dense;
   }
   assert(m_row_remaining == irow_dense);

   /* Now, copy the linear combination matrix. */
   for (int irow = 0; irow < linear_combination_matrix->n_rows(); ++irow) {

      /* Don't copy rows that have been used for pivoting or that have been already proven to be linearly dependent. */
      if (!is_row_active[irow])
         continue;

      const int irow_dense = map_row_to_dense[irow];
      assert(0 <= irow_dense && irow_dense < m_row_remaining);

      const auto row_ptr = linear_combination_matrix->getRowPtr(irow);

      for (int inz = row_ptr.start; inz < row_ptr.end; ++inz) {
         const int jcol = linear_combination_matrix->get_idx(inz);
         assert(0 <= jcol && jcol < m_rows);

         linear_combination_matrix_dense->M[irow_dense][jcol] = linear_combination_matrix->get_coef(inz);
      }
   }
}

/** Search for the next pivot of the gaussian elimination. Returns {irow_pivot, jcol_pivot}. In contrast to find_pivot_sparse, we only check the
 * Markovitz tolerance here and no longer care about sparsity. */
std::pair<int, int> StochPresolverLinearDependencies::find_pivot_dense() {

   if (n_col_remaining == 0 || m_row_remaining == 0)
      return {-1, -1};

   for (int irow_remaining = 0; irow_remaining < m_row_remaining; ++irow_remaining) {
      const int irow_dense = dense_row_permutation[irow_remaining];
      const int irow_sparse = map_row_from_dense[irow_dense];
      assert(is_row_active[irow_sparse]);

      const auto [absmax_row_val, absmax_row_col] = elimination_matrix_dense->absmax_row(irow_dense);

      /* If the row is empty, move it to the back and mark it linearly dependent. We do not continue here but also check the associated column to
       * potentially remove it. */
      if (absmax_row_val <= zero_tol) {
         mark_row_lindep(irow_sparse);

         const auto other = dense_row_permutation[m_row_remaining];
         dense_row_permutation[m_row_remaining] = irow_dense;
         dense_row_permutation[irow_remaining] = other;

         /* Move irow_remaining back as we need to check 'other' in the next iteration. */
         --irow_remaining;
      }

      const auto [absmax_col_val, _] = elimination_matrix_dense->absmax_col(absmax_row_col);

      /* The column is empty, move it to the back and remove it from the active columns. */
      if (absmax_col_val <= zero_tol) {
         /* This can only happen if the row has already been marked as linearly dependent in the check before. */
         assert(!is_row_active[irow_sparse]);

         mark_col_inactive(map_col_from_dense[absmax_row_col]);
         elimination_matrix_dense->swap_columns(absmax_row_col, n_col_remaining);
         const auto tmp = map_col_from_dense[absmax_row_col];
         map_col_from_dense[absmax_row_col] = map_col_from_dense[n_col_remaining];
         map_col_from_dense[n_col_remaining] = tmp;

         continue;
      }

      if (absmax_row_val > minimum_pivot && absmax_row_val >= markovitz_tol * absmax_col_val) {
         return {irow_remaining, absmax_row_col};
      }
   }

   return {-1, -1};
}

/** Eliminate the pivot column using the pivot row in the dense matrix. */
void StochPresolverLinearDependencies::eliminate_pivot_dense(int irow_pivot, int jcol_pivot) {
   assert(0 <= irow_pivot && irow_pivot < m_row_remaining);
   assert(0 <= jcol_pivot && jcol_pivot < n_col_remaining);

   const int irow_dense = dense_row_permutation[irow_pivot];
   const double pivot_elem = elimination_matrix_dense->M[irow_dense][jcol_pivot];

   /* Mark the pivot row and column as inactive. */
   mark_row_inactive(map_row_from_dense[irow_dense]);
   mark_col_inactive(map_col_from_dense[jcol_pivot]);

   /* First, swap pivot row and pivot column to the back of the active sub matrix. */
   dense_row_permutation[irow_pivot] = dense_row_permutation[m_row_remaining];
   dense_row_permutation[m_row_remaining] = irow_dense;

   elimination_matrix_dense->swap_columns(jcol_pivot, n_col_remaining);
   const auto tmp = map_col_from_dense[jcol_pivot];
   map_col_from_dense[jcol_pivot] = map_col_from_dense[n_col_remaining];
   map_col_from_dense[n_col_remaining] = tmp;

   /* Update jcol_pivot to its new position at the back of the matrix. */
   jcol_pivot = n_col_remaining;

   /* Eliminate jcol_pivot with irow_dense in the remaining active rows. */
   for (int irow_remaining = 0; irow_remaining < m_row_remaining; ++irow_remaining) {
      const int irow = dense_row_permutation[irow_remaining];

      const double target_jcol_pivot = elimination_matrix_dense->M[irow][jcol_pivot];

      if (!PIPSisZero(target_jcol_pivot, zero_tol)) {
         const double factor = -target_jcol_pivot / pivot_elem;

         /* We guarantee that at least the pivot column gets eliminated. */
         const double elem_zero_tol = std::max(zero_tol, std::abs(pivot_elem * factor + target_jcol_pivot));

         bool is_empty = elimination_matrix_dense->add_row_mult(irow_dense, irow, factor, elem_zero_tol);
         linear_combination_matrix_dense->add_row_mult(irow_dense, irow, factor, elem_zero_tol);

         /* The row became empty during elimination. It is linearly dependent. Move it to the back and mark it linearly dependent. */
         if (is_empty) {
            mark_row_lindep(map_row_from_dense[irow]);

            const auto other = dense_row_permutation[m_row_remaining];
            dense_row_permutation[m_row_remaining] = irow;
            dense_row_permutation[irow_remaining] = other;
            --irow_remaining;
         }
      }
   }

   elimination_matrix_dense->clear(irow_dense);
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

      assert(0 <= jcol_pivot && jcol_pivot < n_col_remaining);
      assert(is_row_active[map_row_from_dense[dense_row_permutation[irow_pivot]]]);
      assert(is_col_active[map_col_from_dense[jcol_pivot]]);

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
      if (should_switch_to_dense()) {
         switch_to_dense = true;
         break;
      }

      const auto [irow_pivot, jcol_pivot, irow_col_pos] = find_pivot_sparse(nnz_row_amat);

      /* Maybe break. */
      if (jcol_pivot == -1)
         break;

      assert(0 <= jcol_pivot && jcol_pivot < n_cols);
      assert(is_row_active[irow_pivot]);
      assert(is_col_active[jcol_pivot]);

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

   is_row_active.resize(m_rows);
   is_row_lindep.resize(m_rows);
   is_col_active.resize(n_cols);

   std::fill(is_row_active.begin(), is_row_active.end(), true);
   std::fill(is_row_lindep.begin(), is_row_lindep.end(), false);
   std::fill(is_col_active.begin(), is_col_active.end(), true);

   /* Setup the linear combination matrices, forming [B_i I]. */
   std::vector<double> ones(m_rows, 1.0);
   linear_combination_matrix = std::make_unique<SparseStorageDynamic>(m_rows, 0, (int64_t)m_rows * 5, 4);
   linear_combination_matrix->append_diagonal_matrix_columns(ones);

   /* Initialize the elimination buffers. */
   idx_buffer_elim.resize(m_rows);
   val_buffer_elim.resize(m_rows);

   lookup_elim.resize(n_cols);
   lookup_lincomb.resize(m_rows);
   std::fill(lookup_elim.begin(), lookup_elim.end(), -1);
   std::fill(lookup_lincomb.begin(), lookup_lincomb.end(), -1);

   /* Iterate all pivot columns and setup the doubly linked column length lists. */
   list_n_elem_head.resize(m_rows + 1);
   prev.resize(n_cols);
   next.resize(n_cols);

   std::fill(list_n_elem_head.begin(), list_n_elem_head.end(), -1);
   std::fill(prev.begin(), prev.end(), -1);
   std::fill(next.begin(), next.end(), -1);

   /* Duff an Reid's paper biases towards the original column order. We do the same by putting lower index columns to the front of the linked lists
    * initially. */
   for (int jcol = 0; jcol < n_cols; ++jcol) {
      const int nnz = elimination_matrix_transposed->get_nnz(jcol);
      assert(0 <= nnz && nnz <= m_rows);

      /* Push jcol to the front if its length list. Eliminate empty columns right away. */
      if (nnz == 0) {
         mark_col_inactive(jcol);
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
      if (elimination_matrix->get_nnz(irow) == 0)
         mark_row_inactive(irow);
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
   int64_t best_fill_in = std::numeric_limits<int64_t>::max();
   double best_pivot_to_max_ratio = 0.0;

   if (n_col_remaining == 0 || m_row_remaining == 0)
      return {irow_pivot, jcol_pivot, irow_col_pos};

   /* Starting from 1, walk short columns and search for a suitable pivot. */
   for (int col_len = 1; col_len <= m_rows; ++col_len) {

      /* Check all columns with length col_len. */
      for (int jcol = list_n_elem_head[col_len]; jcol >= 0; jcol = next[jcol]) {
         assert(is_col_active[jcol]);

         const double absmax_col_elem = elimination_matrix_transposed->get_absmax(jcol);

         assert(elimination_matrix_transposed->get_nnz(jcol) == col_len);

         /* Skip the column and do not count it as searched if its abs_max is too small. */
         if (absmax_col_elem < minimum_pivot)
            continue;

         const double markovitz_criterion = std::min(minimum_pivot, markovitz_tol * absmax_col_elem);

         /* Iterate the column and find the best pivot. */
         const auto& col_ptr = elimination_matrix_transposed->getRowPtr(jcol);
         const int* row_idx = elimination_matrix_transposed->get_idx() + col_ptr.start;
         const double* val = elimination_matrix_transposed->get_coef() + col_ptr.start;

         for (int inz = 0; inz < col_len; ++inz) {
            const int irow = row_idx[inz];
            const double abs_pivot = std::fabs(val[inz]);

            assert(is_row_active[irow]);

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
   assert(is_col_active[jcol_pivot]);
   assert(is_row_active[irow_pivot]);

   /* Eliminate the pivot and update the column length lists. First, pop all columns from the length lists that appear in the pivot row. We iterate
    * the pivot column and eliminate jcol in every row (except irow_pivot). Afterwards, get the new columns counts and push the columns of irow_pivot
    * back into the linked lists. */
   const auto row_ptr_elim_before = elimination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_elim_before = elimination_matrix->get_idx() + row_ptr_elim_before.start;

   const int nnz_elim = elimination_matrix->get_nnz(irow_pivot);

   /* Iterate the pivot row once, and pop all columns from the column length lists. Also, setup the lookup table for irow_pivot. */
   for (int inz = 0; inz < nnz_elim; ++inz) {
      const int jcol = row_idx_elim_before[inz];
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

   const auto row_ptr_lincomb_before = linear_combination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_lincomb_before = linear_combination_matrix->get_idx() + row_ptr_lincomb_before.start;

   const int nnz_lincomb = linear_combination_matrix->get_nnz(irow_pivot);

   /* Setup the lookup table for the linear combinations part of irow_pivot. */
   for (int inz = 0; inz < nnz_lincomb; ++inz) {
      const int irow = row_idx_lincomb_before[inz];
      assert(0 <= irow && irow < m_rows);

      lookup_lincomb[irow] = inz;
   }

   /* Copy the pivot column into our buffers as we are going to modify the matrix. */
   const auto col_ptr = elimination_matrix_transposed->getRowPtr(jcol_pivot);
   const int* col_idx = elimination_matrix_transposed->get_idx();
   const double* col_val = elimination_matrix_transposed->get_coef();

   std::copy(col_idx + col_ptr.start, col_idx + col_ptr.end, idx_buffer_elim.begin());
   std::copy(col_val + col_ptr.start, col_val + col_ptr.end, val_buffer_elim.begin());

   assert(col_idx[col_ptr.start + irow_col_pos] == irow_pivot);
   const double pivot_elem = col_val[col_ptr.start + irow_col_pos];

   /* Iterate the column and eliminate. */
   for (int inz = 0; inz < col_ptr.end - col_ptr.start; ++inz) {

      /* Skip the pivot row for now, we eliminated it after this loop. */
      if (inz == irow_col_pos)
         continue;

      const int irow_other = idx_buffer_elim[inz];
      /* Inactive rows should have been eliminated from the matrix. */
      assert(is_row_active[irow_other]);

      const double irow_other_pivot_col_coef = val_buffer_elim[inz];
      assert(irow_other != irow_pivot);

      /* We add -irow_other/col_val * irow_pivot to irow_other */
      const double factor = -irow_other_pivot_col_coef / pivot_elem;

      /* We guarantee that at least the pivot column gets eliminated. */
      const double elem_zero_tol = std::max(zero_tol, std::abs(pivot_elem * factor + irow_other_pivot_col_coef));

      elimination_matrix->add_row_mult(irow_pivot, irow_other, factor, lookup_elim, elem_zero_tol);
      linear_combination_matrix->add_row_mult(irow_pivot, irow_other, factor, lookup_lincomb, elem_zero_tol);

      /* If the other row became empty, it was linearly dependent. Mark it as such (also marks it inactive). */
      if (elimination_matrix->get_nnz(irow_other) == 0) {
         mark_row_lindep(irow_other);
      }
   }

   /* These might have changed during elimination (e.g., if the matrix got re-allocated). */
   const auto row_ptr_elim_after = elimination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_elim_after = elimination_matrix->get_idx() + row_ptr_elim_after.start;

   /* Finally, re-add all columns (except the pivot column) in our pivot row with their new lengths. Reset the lookup array. */
   for (int inz = 0; inz < nnz_elim; ++inz) {
      const int jcol = row_idx_elim_after[inz];
      assert(0 <= jcol && jcol < n_cols);

      lookup_elim[jcol] = -1;

      /* Skip the pivot column. It will be removed completely. */
      if (jcol == jcol_pivot) {
         assert(elimination_matrix_transposed->get_nnz(jcol) == 1);
         continue;
      }

      assert(is_col_active[jcol]);
      /* The pivot row has not been touched, so the column length must be >= 1. */
      assert(elimination_matrix_transposed->get_nnz(jcol) >= 1);
      const int col_len_new = elimination_matrix_transposed->get_nnz(jcol) - 1;

      /* If the column became empty during the last elimination round, mark it inactive. */
      if (col_len_new == 0) {
         mark_col_inactive(jcol);
      }

      const int head = list_n_elem_head[col_len_new];
      list_n_elem_head[col_len_new] = jcol;
      next[jcol] = head;
      prev[jcol] = -1;
      if (head != -1)
         prev[head] = jcol;
   }

   /* The matrix was modified, so these might have moved. */
   const auto row_ptr_lincomb_after = linear_combination_matrix->getRowPtr(irow_pivot);
   const int* row_idx_lincomb_after = linear_combination_matrix->get_idx() + row_ptr_lincomb_after.start;

   /* Reset the linear combinations matrix lookup table. */
   for (int inz = 0; inz < nnz_lincomb; ++inz) {
      const int irow = row_idx_lincomb_after[inz];
      assert(0 <= irow && irow < m_rows);

      lookup_lincomb[irow] = -1;
   }

   /* Finally, mark pivot row and column inactive and remove the pivot row from the elimination matrix. */
   elimination_matrix->clear_row(irow_pivot);

   mark_row_inactive(irow_pivot);
   mark_col_inactive(jcol_pivot);
}

/** Help function for debug mode. Assert that the computed linear combination {coef, idx}_{i=1..nnz} actually removes a given row. */
void StochPresolverLinearDependencies::assert_is_row_lindep(
      int node, const std::vector<double>& coef, const std::vector<int>& idx, int nnz, std::vector<double>& dense_row_buffer) const {
   std::fill(dense_row_buffer.begin(), dense_row_buffer.end(), 0.0);

   /* Fill the dense row buffer with its initial sparse row. */
   BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const SparseStorageDynamic& bi_mat = presolve_data.getSparseGenMatrix(bi_block)->getStorageDynamic();

   /* Iterate the sparse linear combination and compute the final dense row. */
   for (int inz = 0; inz < nnz; ++inz) {
      bi_mat.add_row_mult_to_dense(idx[inz], coef[inz], dense_row_buffer);
   }

   /* The row should be empty now. */
   for (int jcol = 0; jcol < n_cols; ++jcol) {
      assert(PIPSisZero(dense_row_buffer[jcol], zero_tol));
   }
}

/** Given the sparse linear combination {coef, idx}_{i=1..nnz}, compute the combined right hand side. */
double StochPresolverLinearDependencies::combine_rhs(int node, const std::vector<double>& coef, const std::vector<int>& idx, int nnz) const {
   double rhs_combined = 0.0;

   BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const auto& rhs = presolve_data.get_right_hand_sides(bi_block);

   /* Iterate the sparse linear combination and compute the final dense row. */
   for (int inz = 0; inz < nnz; ++inz) {
      rhs_combined += coef[inz] * rhs[idx[inz]];
   }

   return rhs_combined;
}

/** After finishing the elimination, remove B_i rows which were detected as linearly dependent. */
void StochPresolverLinearDependencies::eliminate_linearly_dependent_rows(int node, bool& infeasible) {
   const int n_linking_vars = presolve_data.n_linking_vars();
   std::vector<double> lin_comb_coef(m_rows);
   std::vector<int> lin_comb_idx(m_rows);
   std::vector<double> new_row_coef(n_linking_vars);
   std::vector<int> new_row_idx(n_linking_vars);

   std::vector<double> dense_row_buffer(std::max(n_cols, n_linking_vars));

   /* Iterate all rows once. Each row's final version either lies in the sparse matrix, or in the dense one matrix. If a row is marked linearly
    * dependent, extract its linear combination, adjust the A_i matrix and clear the B_i part of the row. If, after applying the linear combination to
    * A_i, the A_i part of the row is empty, too, we either found a fully linearly dependent row, or we are infeasible (depending on the value of the
    * rhs). */
   for (int irow_sparse = 0; irow_sparse < m_rows; ++irow_sparse) {

      if (!is_row_lindep[irow_sparse])
         continue;

      const int irow_dense = switch_to_dense ? map_row_to_dense[irow_sparse] : -1;
      int n_lincomb = 0;

      if (irow_dense != -1) {
         PIPSdebugMessage("Row %d is empty after sparse + dense elimination -> row is linearly dependent.", irow_sparse);

         /* Extract the sparse linear combination form the dense elimination part. */
         const double* lin_comb_val = linear_combination_matrix_dense->M[irow_dense];
         assert(lin_comb_val[irow_sparse] == 1.0);

         for (int irow = 0; irow < m_rows; ++irow) {
            const double coef = lin_comb_val[irow];
            if (PIPSisZero(coef, zero_tol))
               continue;

            lin_comb_coef[n_lincomb] = coef;
            lin_comb_idx[n_lincomb] = irow;
            ++n_lincomb;

#if 0
            const ROW_INDEX row_local(SystemType::EQUALITY_SYSTEM, node, irow, false);
            printf("Factor %g\n", coef);
            presolve_data.writeRowLocalToStreamDense(std::cout, row_local);
#endif
         }
      }
      else {
         PIPSdebugMessage("Row %d is empty after sparse elimination -> row is linearly dependent.", irow_sparse);

         /* Extract the sparse linear combination from the sparse elimination part. */
         const auto row_ptr_comb = linear_combination_matrix->getRowPtr(irow_sparse);

         /* Iterate the sparse linear combination and compute the final dense row. */
         for (int inz_comb = row_ptr_comb.start; inz_comb < row_ptr_comb.end; ++inz_comb) {
            const double irow = linear_combination_matrix->get_idx(inz_comb);
            const double coef = linear_combination_matrix->get_coef(inz_comb);
            assert_if_then(irow == irow_sparse, coef == 1.0);

            if (PIPSisZero(coef, zero_tol))
               continue;
            lin_comb_coef[n_lincomb] = coef;
            lin_comb_idx[n_lincomb] = irow;
            ++n_lincomb;
         }
      }

      ROW_INDEX row(SystemType::EQUALITY_SYSTEM, node, irow_sparse, false);

      /* We now have extracted the sparse linear combination. */
#ifndef NDEBUG
      assert_is_row_lindep(node, lin_comb_coef, lin_comb_idx, n_lincomb, dense_row_buffer);
#endif
      const double rhs_new = combine_rhs(node, lin_comb_coef, lin_comb_idx, n_lincomb);

      /* Clear the row from the B_i mat. */
      if (node != -1) {
         /* Compute the new coefficients of A_i from the sparse linear combination. */
         BLOCK_INDEX ai_block(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);

         const SparseStorageDynamic& ai_mat = presolve_data.getSparseGenMatrix(ai_block)->getStorageDynamic();

         /* Compute the linearly combined row. If it is empty, remove the whole row as redundant, else, adjust A_i and rhs. We accumulate the full row
          * in dense_row_buffer. */
         std::fill(dense_row_buffer.begin(), dense_row_buffer.end(), 0.0);

         for (int irow_comb = 0; irow_comb < n_lincomb; ++irow_comb) {
            ai_mat.add_row_mult_to_dense(lin_comb_idx[irow_comb], lin_comb_coef[irow_comb], dense_row_buffer);
         }

         int n_nonzero = 0;
         for (int jcol_link = 0; jcol_link < n_linking_vars; ++jcol_link) {
            const double coef = dense_row_buffer[jcol_link];

            if (PIPSisZero(coef, zero_tol))
               continue;

            new_row_coef[n_nonzero] = coef;
            new_row_idx[n_nonzero] = jcol_link;
            ++n_nonzero;
         }

         if (n_nonzero > 0) {
            /* Clear the B_i part. */
            BLOCK_INDEX bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
            presolve_data.remove_row_from_block(row, bi_block);

            /* Change the row coefficients in A_i and adjust the right hand side. */
            presolve_data.change_coefs_row_block(irow_sparse, ai_block, new_row_coef, new_row_idx, n_nonzero);
            presolve_data.change_row_rhs(row, rhs_new, rhs_new);

            presolve_data.compute_row_activity(row);
            presolve_data.postsolver->notify_row_linearly_transformed(row, lin_comb_coef, lin_comb_idx, n_lincomb);
            continue;
         }

         /* The else case is fall through and removes the whole row as redundant! */
      }

      /* The row is linearly dependent and can be removed completely. Its dual multiplier is zero. We reused the redundant row notification here.
       * If the combined row's right hand side is not zero, the problem is infeasible! */
      if (!PIPSisZero(rhs_new, feastol)) {
         std::cout << "Row " << row << " is linearly dependent with non-zero right hand side after elimination\n";
         infeasible = true;
      }

      const auto [lhs, rhs] = presolve_data.get_bounds(row);
      presolve_data.postsolver->notifyRedundantRow(row, 1, 1, lhs, rhs, presolve_data.getSystemMatrix(SystemType::EQUALITY_SYSTEM));
      presolve_data.remove_row(row);
   }
}