#pragma once

/** Linear dependency presolver.
 *
 * The inner diagonal blocks of the PIPS-IPM++'s linear system have the form
 *
 *  [D_i B_iT  D_iT  ]
 *  [B_i   0     0   ]
 *  [D_i   0  Omega_i]
 *
 * So, for the successful factorization we need that B_i has full row rank. For each node i and its local equality rows [A_i B_i] detect linearly
 * dependent rows in B_i. We do this by applying Gauss elimination to the extended matrix
 *
 *   [B_i I]
 *
 * restricting pivoting to the B_i block. After The Gaussian elimination we are left with a matrix
 *
 *   [~B_i  E_1]
 *   [ 0    E_2]
 *
 * where E_2 contains the exact linear combination necessary to eliminate each row of the (2,1) block. We then eliminate all linearly dependent row
 * and store the linear combinations on the poststack. In postsolve, we re-add the remove rows with dual multiplier 0.
 *
 * We also do this presolve step for the B_0 block.
 */

#include "StochPresolverBase.h"

class StochPresolverLinearDependencies : public StochPresolverBase {
public:
   StochPresolverLinearDependencies(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverLinearDependencies() override = default;

   PresolveStatus applyPresolving() override;

private:
   int eliminate_linear_dependencies(int node);

   /** Setup sparse elimination. Initialized elimination matrices and column length lists. */
   void setup_sparse(const SparseMatrix& mat, const DenseVector<double>& rhs);

   /** Search for the next pivot of the gaussian elimination. Returns {irow_pivot, jcol_pivot, irow_col_pos} where irow_col_pos is the position of
    * irow_pivot in jcol_pivot (using the CSC matrix format). */
   std::tuple<int, int, int> find_pivot_sparse(const std::vector<int>& row_bias);
   void eliminate_pivot_sparse(int irow_pivot, int jcol_pivot, int irow_col_pos);

   /** Run sparse elimination. Breaks when matrix becomes too dense and sets switch_to_dense = true. */
   void setup_and_run_sparse(const SparseMatrix& mat, const DenseVector<double>& rhs, const std::vector<int>& row_bias);

   void setup_dense();
   void find_pivot_dense();
   void eliminate_pivot_dense();
   void setup_and_run_dense();

   constexpr static double markovitz_tol = 0.999; /* Max value in Gurobi. */
   constexpr static double minimum_pivot = 1e-9;  /* Minimum value of pivot. */
   constexpr static double zero_tol = 1e-13;      /* Tolerance for considering entries eliminated. */
   constexpr static int ncol_search = 5;          /* Number of columns of minimum length searched for the next pivot element. */

   std::unique_ptr<SparseStorageDynamic> elimination_matrix;
   std::unique_ptr<SparseStorageDynamic> elimination_matrix_transposed;

   std::vector<int> elim_idx_buffer;
   std::vector<double> elim_val_buffer;
   std::vector<int> lookup;

   int m_rows;
   int n_cols;

   int m_row_remaining;
   int n_col_remaining;

   bool switch_to_dense;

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
};
