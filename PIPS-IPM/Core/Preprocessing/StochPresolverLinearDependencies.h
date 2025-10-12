#pragma once

/** Linear dependency presolver.
 *
 * The inner diagonal blocks of the PIPS-IPM++'s linear system have the form
 *
 *  [D_i B_iT  D_iT  ]
 *  [B_i   0     0   ]
 *  [D_i   0  Omega_i]
 *
 * So, for the successful factorization we need that B_i has full row rank. For each node i and its local equality rows [A_i B_i], this presolver
 * detects linearly dependent rows in B_i. We do this by applying Gauss elimination to the extended matrix
 *
 *   [B_i I]
 *
 * restricting pivoting to the B_i block. After The Gaussian elimination we are left with a matrix
 *
 *   [~B_i  E_1]
 *   [ 0    E_2]
 *
 * where ~B_i is block triangular and E_2 contains the exact linear combination necessary to eliminate each row of the (2,1) block. We then eliminate
 * all linearly dependent rows by applying the linear combinations in E_2 to the actual matrix [A_i B_i]. We store the linear combinations on the
 * poststack. In postsolve, we need to split the linearly combined row again. Each combining rows gets the dual multiplier * linear combination
 * coefficient.
 *
 * We also do this presolve step for the B_0 block, which appears in a similar fashion as part of the Schur complement. For B_0 we simply remove
 * linearly dependent rows that have dual multiplier 0 in the optimal solution.
 *
 * This implementation is based on MA50 and the paper
 * "MA48, a Fortran code for direct solution of sparse unsymmetric linear systems of equations"; I. S. Duff and J. K. Reid.
 * The file can be found here https://www.numerical.rl.ac.uk/technical-reports/ as 'RAL-93-072'.
 *
 * The chapters describing this implementation are 2.1.*. 'Main description' was used as the main template. We do not care about re-factorization. We
 * use
 *
 * The stability criterion (2.1.2) for acceptable pivots. The threshold u is called Markovitz tolerance in our implementation and we use the Markovitz
 * tolerance also used by Gurobi. At the same time we don't allow pivots with absolute value smaller than 1e-9 as a safeguard.
 *
 * We make use of the Zlatev described in the paragraph right after (2.1.2) to find the next suitable pivot, the Markovitz cost described there, the
 * potential fill in, is simply called fill_in in our code. Our n columns to search threshold is taken from here, too.
 *
 * The next paragraph describes the doubly-linked lists used to track the column's lengths which we also implemented here.
 *
 * Contrary to page 5 paragraph 3, our current density threshold is more restrictive than in the Duff and Reid paper. They use 0.5, whichs seems too
 * low and causes too much fill-in.
 *
 * We do not closely follow MA50's way of actual column removal (page 5 and subsequent) but instead use the SparseStorageDynamic and its methods for
 * this.
 *
 * Contrary to 2.1.3, we always use a drop tolerance of 1e-13 (in contrast to MA50).
 *
 * When switching to dense elimination fill_in and column length list are no longer relevant and we use only (2.1.2) to find suitable pivots.
 */

#include "StochPresolverBase.h"
#include "DenseStorage.h"

class StochPresolverLinearDependencies : public StochPresolverBase {
public:
   StochPresolverLinearDependencies(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverLinearDependencies() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "LinDependencies"; }

protected:
   /** On each odd call (so the 1st, 3rd, ..) to run(), this presolver runs on all child nodes. On each even call (so 2nd, 4th, ..), it
    * runs on the root node exclusively. This is implemented to be able to call the permutation presolver in-between and move rows for which B_i has
    * been eliminated but A_i is non-empty to the B_0 block and include them in the next call when processing B_0. */
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   /** Return whether we should switch to the dense elimination. */
   bool should_switch_to_dense() const;

   /** Mark a row as inactive. It either was used for elimination or became empty during elimination. */
   void mark_row_inactive(int irow);

   /** Mark a row as linearly dependent. Also marks the row inactive. Row became empty during elimination. */
   void mark_row_lindep(int irow);

   /** Mark a column as inactive. It either was used for elimination or became empty during elimination. */
   void mark_col_inactive(int jcol);

   /** Run presolver for node, find linear dependent rows in the B_i block, and eliminate these. The Gaussian elimination is run in two steps, first,
    * we run a sparse version, then, once the remaining submatrix has become sufficiently dense, we switch to a dense Gauss elimination. The density
    * check only applies to the B_i part of the matrix (e.g., the pivoting part), not to the appended identity block. */
   void eliminate_linear_dependencies(int node, bool& is_infeasible);

   /** Setup sparse elimination. Initialize elimination matrices and column length lists. Eliminates empty columns and empty rows. */
   void init_sparse(const SparseMatrix& mat);

   /** Search for the next pivot of the Gaussian elimination. Returns {irow_pivot, jcol_pivot, irow_col_pos} where irow_col_pos is the position of
    * irow_pivot in jcol_pivot (using the CSC matrix format).
    *
    * This method searches the shortest 'ncol_search' columns for suitable pivot row-column combinations. Pivot elements a_ij are required to
    * fulfill the markovitz criterion
    *   |a_ij| > markovitz_tol * max_k |a_kj|.
    * We always prefer row-column combinations which produce less fill in, e.g, for which nnz(row) * nnz(column) is minimized. In case of a tie, we
    * use the more stable looking row. The nnz(row) is computed as the full length of the row, so nnz(amat) + nnz(bmat); artificial columns are
    * ignored here! This is a heuristic as A_i is not being updated during elimination. */
   std::tuple<int, int, int> find_pivot_sparse(const std::vector<int>& nnz_row_amat);

   /* Note, that we do not add our artificial columns to the lists, so these can never be picked as pivots implicitly. */
   void eliminate_pivot_sparse(int irow_pivot, int jcol_pivot, int irow_col_pos);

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
   void run_sparse_elimination(const SparseMatrix& mat, const std::vector<int>& nnz_row_amat);

   /** Copy partially completed sparse elimination into dense data structures. */
   void init_dense_from_sparse();

   /** Search for the next pivot of the gaussian elimination. Returns {irow_pivot, jcol_pivots}. */
   std::pair<int, int> find_pivot_dense();

   /** Eliminate the pivot column using the pivot row in the dense matrix. */
   void eliminate_pivot_dense(int irow_pivot, int jcol_pivot);

   /** Coming from the sparse elimination, setup the dense data structures. Copy the active SparseStorageDynamic matrices over to DenseStorage. */
   void run_dense_elimination();

   /** After finishing the elimination, remove B_i rows which were detected as linearly dependent. */
   void eliminate_linearly_dependent_rows(int node, bool& is_infeasible);

   /** Help function for debug mode. Assert that the computed linear combination {coef, idx}_{i=1..nnz} actually removes a given row. */
   void assert_is_row_lindep(
         int node, const std::vector<double>& coef, const std::vector<int>& idx, int nnz, std::vector<double>& dense_row_buffer) const;

   /** Given the sparse linear combination {coef, idx}_{i=1..nnz}, compute the combined right hand side. */
   double combine_rhs(int node, const std::vector<double>& coef, const std::vector<int>& idx, int nnz) const;

   constexpr static double density_threshold = 0.85; /* Threshold for switching to dense. Switch if nnz_sparse / nnz_dense >= threshold. */
   constexpr static double markovitz_tol = 0.999;    /* Max value in Gurobi. */
   constexpr static double minimum_pivot = 1e-9;     /* Minimum value of pivot. */
   constexpr static double zero_tol = 1e-13;         /* Tolerance for considering entries eliminated. */
   constexpr static int ncol_search = 3;             /* Number of columns of minimum length searched for the next pivot element. */

   /** Used to implement the alternating behavior of applyPresolving(). */
   int n_calls{0};

   /** Data structures for sparse elimination. We keep two matrices during elimination, the pivoting matrix B_i (and its modified descendants) and the
    * linear combination matrix (initially I). We do not keep a transposed of the linear_combination_matrix as we never iterate it by column. */
   std::unique_ptr<SparseStorageDynamic> elimination_matrix;
   std::unique_ptr<SparseStorageDynamic> elimination_matrix_transposed;

   std::unique_ptr<SparseStorageDynamic> linear_combination_matrix;

   /* Buffers for holding a column during pivot elimination. Necessary, as the elimination process can lead to matrix re-allocations. */
   std::vector<int> idx_buffer_elim;
   std::vector<double> val_buffer_elim;

   /** Lookup arrays used by SparseStorageDynamic for adding one row to another. */
   std::vector<int> lookup_elim;
   std::vector<int> lookup_lincomb;

   /* During sparse elimination, we keep track of the column lengths present in our matrix. We do by adding each column to a doubly linked list of
    * columns with the same length len:
    *   - list_n_elem_head[len] == -1 iff there is no column of length len; else, we have list_n_elem_head[len] = jcol where jcol is a column of
    * length len
    *   - For a given column jcol, next[jcol] is either -1 if jcol is the last column in its length list, or next[jcol] = kcol where kcol is another
    * column of length len
    *   - For a given column jcol, prev[jcol] is either -1 if jcol is the first column in its length list, e.g. list_n_elem_head[len] == jcol, or
    * pref[jcol] = kcol where kcol is another column of length len.
    */
   std::vector<int> list_n_elem_head;
   std::vector<int> prev;
   std::vector<int> next;

   /** Data structures for dense elimination. We keep two matrices during elimination, the pivoting matrix B_i (and its modified descendants) and the
    * linear combination matrix (initially I). */
   std::unique_ptr<DenseStorage> elimination_matrix_dense;
   std::unique_ptr<DenseStorage> linear_combination_matrix_dense;

   /** During dense elimination we might need to permute some rows for better pivot candidates. */
   std::vector<int> dense_row_permutation;

   /** The dense storage might be compressed, so we remember a mapping dense columns/rows -> sparse columns/rows. Additionally, we remember a mapping
    * sparse->dense for rows. */
   std::vector<int> map_col_from_dense;
   std::vector<int> map_col_to_dense;
   std::vector<int> map_row_from_dense;
   std::vector<int> map_row_to_dense;

   /** Common data. Inactive rows are rows that either have been used for pivoting or rows that became empty during elimination. Same for columns. */
   std::vector<bool> is_row_active;
   std::vector<bool> is_row_lindep;
   std::vector<bool> is_col_active;

   /** Initial problem size. */
   int m_rows;
   int n_cols;

   /** Remaining problem size. */
   int m_row_remaining;
   int n_col_remaining;

   /** Whether we should switch to dense elimination because the sparse matrix became too dense. */
   bool switch_to_dense;
};
