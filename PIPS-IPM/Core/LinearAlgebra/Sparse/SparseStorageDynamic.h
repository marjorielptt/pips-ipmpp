/*
 * SparseStorageDynamic.h
 *
 *  Created on: 07.02.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_SPARSELINEARALGEBRA_SPARSESTORAGEDYNAMIC_H_
#define PIPS_IPM_CORE_SPARSELINEARALGEBRA_SPARSESTORAGEDYNAMIC_H_

#include "../Abstract/AbstractMatrix.h"
#include "SparseStorage.h"

#include <vector>

typedef struct {
   int64_t start;
   int64_t end;
} ROWPTRS;

/** A class for managing the matrix elements used by sparse matrices. */
class SparseStorageDynamic : public DoubleStorage {
public:
   /** Initialize empty sparse storage dynamic. */
   SparseStorageDynamic(int m_rows, int n_cols, int64_t len, int n_spare = 4);

   /** Initialize a sparse storage dynamic from SparseStorage; leave n_spare empty non-zeros between the vectors; skips zero entries */
   explicit SparseStorageDynamic(const SparseStorage& storage, int n_spare = 4);

   /** Copy initialized a sparse storage. Does not copy the map! */
   SparseStorageDynamic(const SparseStorageDynamic& other);

   ~SparseStorageDynamic() override = default;

   /** Copy the given sparse storage dynamic and its transposed. */
   std::pair<std::unique_ptr<SparseStorageDynamic>, std::unique_ptr<SparseStorageDynamic>> copy_initialize_transposed() const;

   /** Return the transposed storage dynamic of the current matrix. If link_transposed == true, the internal mappings 'map' will be initialized for
    * both storages mapping non-zeros this <-> non-zeros transposed. Each matrix will get a pointer to its linked, transposed storage. For storages
    * with linked transposed matrices, all modifications are always applied to the matrix and its transposed. */
   [[nodiscard]] std::unique_ptr<SparseStorageDynamic> get_transposed(bool link_transposed);

   /** Initialize map of this and transposed and link the two matrices. After linking the matrices, calling any function that modifies one of the two
    * matrices, will modify both matrices. */
   void link_transposed(SparseStorageDynamic& transposed);

   /** Empties the internal map to the transposed matrix. From here on, this can be modified without supplying a transposed matrix. */
   void unlink_transposed(SparseStorageDynamic& transposed);

   /** Make sure that at least n elements can be added to row.
    *
    * @note: it is not allowed to ensure space for multiple rows one after the other as a later ensure_space call might use empty space used by an
    * earlier call (since it was not filled in the meantime).
    * @note: this is the only method that can extend the matrix non-zeros/trigger a rebuild.
    *
    * Given a row, we check before and after the row whether there is enough space to add n_elem_needed to it. If not, the row is moved to the back of
    * the storage (the storage might be extended/rebuilt). See comment at the top of this file.
    */
   void ensure_space(int irow, int n_elem);

   /** Initialize a static sparse storage from this storage; the vectors row_nnz and col_nnz are used for padding the created storage with empty
    * rows/cols. The newly created storage will keep all rows/columns where row_nnz/col_nnz > 0.
    *
    * For each non-empty row in this storage, row_nnz must be > 0.
    * For each non-empty column in this storage, col_nnz > 0.
    *
    * The created storage is sorted.
    */
   [[nodiscard]] std::unique_ptr<SparseStorage> get_compressed_static_storage(const int* row_nnz, const int* col_nnz) const;

   [[nodiscard]] std::pair<int, int> n_rows_columns() const override;
   [[nodiscard]] int n_rows() const override;
   [[nodiscard]] int n_columns() const override;

   [[nodiscard]] const ROWPTRS* getRowPtrs() const;
   [[nodiscard]] ROWPTRS getRowPtr(int irow) const;

   [[nodiscard]] int64_t get_nnz() const;
   [[nodiscard]] int get_nnz(int irow) const;

   [[nodiscard]] const int* get_idx() const;
   [[nodiscard]] int get_idx(int64_t inz) const;

   [[nodiscard]] const double* get_coef() const;
   [[nodiscard]] double get_coef(int64_t inz) const;

   [[nodiscard]] const int64_t* get_map() const;
   [[nodiscard]] int64_t get_map(int64_t inz) const;

   /** Linearly searches for jcol in the row irow. Returns jcol's position in the idx/val arrays. If jcol was not found, returns -1. */
   [[nodiscard]] int64_t find_col_pos_in_row(int irow, int jcol) const;

   /** TODO: this is a legacy method only used by the ParallelRows presolver. It will be removed. Don't use this. */
   void set_coef(int64_t inz, double value);

   /** Remove the entry at pos in irow. */
   void remove_entry_at_pos(int irow, int64_t pos);

   /** Remove the entry col in row. Throws an assert if the entry (irow, jcol) is zero. */
   void remove_entry_at_row_col(int irow, int jcol);

   /** Add a new entry (irow, jcol) with coefficient coef to the storage. The entry must have been 0.0 before! */
   void add_coef(double coef, int irow, int jcol);

   /** Change the entry of irow at postion pos to coef_new. */
   void change_coef(double coef_new, int irow, int64_t pos);

   /** Replace the element in irow at pos by jcol_new and coef_new. */
   void replace_entry_at_pos(int irow, int64_t pos, int jcol_new, double coef_new);

   /** Delete all non-zeros of irow. */
   void clear_row(int irow);

   /** Delete all non-zeros in the matrix */
   void clear_matrix();

   /** Append alpha times a new row to the matrix. Returns the index of the appended row. */
   int append_row(const double* val, const int* idx, int nnz, double alpha = 1.0);

   /** Append irow from other to this matrix. */
   int append_row(const SparseStorageDynamic& other, int irow);

   /** Append other to this as rows. */
   void append_rows(const SparseStorageDynamic& other);

   /** Append a new column to the matrix. Returns the index of the appended column. */
   int append_column(const double* val, const int* idx, int nnz);

   /** Appends n_cols columns. */
   void append_empty_columns(int n_cols);

   /** Removes n_cols columns from the back of the storage. If the transposed is not initialized, does not actively clear non-zeros in columns. */
   void remove_columns_from_back(int n_cols);

   /** Append an empty diagonal to this storage A, e.g build
    * [ A 0 ]
    * [ 0 0 ]
    *
    * Requires that A was symmetric before!
    */
   void append_empty_diagonal(int n_diag);

   /** Append one dense column to the back of this matrix. */
   void append_dense_column(const double* val);

   /** Append a diagonal matrix D to this SparseStorageDynamic A, e.g. form [A D].  */
   void append_diagonal_matrix_columns(const std::vector<double>& diagonal);

   /** Sort irow. */
   void sort(int irow);

   /** Sort all rows in the storage */
   void sort();

   /** Return the max of irow; 0 if irow is empty. */
   double get_absmax(int irow);

   /** For each row irow, compute result[irow] = sum_jcol transform(A[irow, col]). */
   void sum_transform_rows(Vector<double>& result, const std::function<double(const double&)>& transform) const override;

   /** For each irow add the number of nonzeros of irow to vec[irow]. */
   void add_row_nnz(int* vec) const;

   /** For each irow in [begin_rows, end_rows) add the number of nonzeros of irow to vec[irow]. */
   void add_row_nnz(int* vec, int begin_rows, int end_rows) const;

   /** Compute dot product of irow and the given vector. */
   double dot(const double* vec, int length, int irow) const;

   /** Compute y = alpha irow + beta y */
   void axpby(double alpha, int irow, double beta, double* y, int length) const;

   /** Compute y_pos - y_neg = alpha irow + beta y, with y_pos, y_neg >= 0. Guarantees that y_pos == 0.0 || y_neg == 0.0. */
   void axpby_pos_neg(double alpha, int irow, double beta, double* y_pos, double* y_neg, int length) const;

   /** Store max entry of each irow and vec[irow] in vec[irow]. If col_scale != nullptr, each entry (irow, jcol) is scaled by col_scale[jcol]. */
   void getRowMinVec(const double* col_scale, double* vec) const;

   /** Store max entry of each irow and vec[irow] in vec[irow]. If col_scale != nullptr, each entry (irow, jcol) is scaled by col_scale[jcol]. */
   void getRowMaxVec(const double* col_scale, double* vec) const;

   /** Store min or max entry of each irow and vec[irow] in vec[irow]. If col_scale != nullptr, each entry (irow, jcol) is scaled by col_scale[jcol].
    */
   void getRowMinMaxVec(bool getMin, const double* col_scale, double* vec) const;

   /** Return maximum absolute entry in matrix. Returns 0.0 if matrix is empty. */
   [[nodiscard]] double inf_norm() const override;

   /** Return smallest absolute entry greater than tol. Returns -inf() if matrix is empty. */
   [[nodiscard]] double abminnormNonZero(double tol) const override;

   /** For the row a and each non-zero entry i, compute the maximum of the conditional ratio
    *   ratio_i = {vec_pos_i / |a_i|    a_i > 0
    *             {vec_neg_i / |a_i|    a_i < 0
    */
   double max_row_ratio(int row, const double* vec_pos, const double* vec_neg) const;

   /** Add alpha * source_row to target_row.
    *
    * The lookup is of size n_columns() and contains for each column its position in source_row, so getRowPtr(source_row) + lookup[j] gives the
    * column's postion. For columns j not contained in source_row, lookup[j] < 0.
    *
    * The lookup-array is returned the same as it was input to the function. It is being modified temporarily though, so it cannot be const.
    *
    * A custom elimination tolerance can be supplied.
    *
    * Must have a linked transposed.
    */
   void add_row_mult(int source_row, int target_row, double alpha, std::vector<int>& lookup, double elimination_tolerance = pips_eps);

   /** Add alpha * source_row to the dense target_row. target_row may be longer than this->n_cols. */
   void add_row_mult_to_dense(int source_row, double alpha, std::vector<double>& target_row) const;

   /** PIPS methods not used in presolve/postsolve. */
   void diagonal_set_to_constant_from(int, int, double) override { assert(false && "not implemented here"); };
   void diagonal_add_constant_from(int, int, double) override { assert(false && "not implemented here"); };
   void atPutDense(int, int, const double*, int, int, int) override { assert(0 && "not implemented here"); };
   void putSparseTriple(const int[], int, const int[], const double[], int&) override { assert(false && "not implemented here"); };
   void fromGetDense(int, int, double*, int, int, int) const override { assert(0 && "not implemented here"); };
   void atPutSpRow(int, const double*, int, const int*, int&) override { assert(0 && "not implemented here"); };
   void fromGetSpRow(int, int, double*, int, int*, int&, int, int&) const override { assert(0 && "not implemented here"); };
   void getDiagonal(Vector<double>&) const override { assert(0 && "not implemented here"); };
   void setToDiagonal(const Vector<double>&) override { assert(0 && "not implemented here"); };
   void atPutDiagonal(int, const Vector<double>&) override { assert(0 && "not implemented here"); };
   void atAddDiagonal(int, const Vector<double>&) override { assert(0 && "not implemented here"); };
   void fromGetDiagonal(int, Vector<double>&) const override { assert(0 && "not implemented here"); };
   void symmetricScale(const Vector<double>&) override { assert(0 && "not implemented here"); };
   void columnScale(const Vector<double>&) override { assert(0 && "not implemented here"); };
   void rowScale(const Vector<double>&) override { assert(0 && "not implemented here"); };
   void scalarMult(double) override { assert(0 && "not implemented here"); };

private:
   int m_rows;            /**< number of rows */
   int m_rows_max;        /**< size of row data structure */
   int n_cols;            /**< number of columns */
   int64_t len_max;       /**< maximum entries that can be stored in the matrix */
   int64_t len_used;      /**< non-zeros in the matrix */
   int64_t first_free_nz; /**< first unused non-zero in the matrix; this is needed as the matrix can commute its vectors within the allocated
                               storage for efficiency; first_free_nnz points to the end of the last stored row + n_spare */
   int n_spare;           /**< desired number of spare entires after each row */
   int n_realloc;         /**< number of times the matrix has been reallocated */
   int n_rebuild;         /**< number of times the matrix' spare structure was rebuilt */

   std::vector<ROWPTRS> row_ptr; /**< vector storing begin and end of each row; size m_rows_max */
   std::vector<int> idx;         /**< vector storing column indices for each nnz; size len_max */
   std::vector<double> val;      /**< vector storing values for each nnz; size len_max */

   std::vector<bool> sorted; /**< array storing for each row in the storage whether it is sorted */
   std::vector<int64_t> map; /**< array storing for each non-zero entry the position in the transposed matrix (if there is a transposed) */

   SparseStorageDynamic* linked_transposed; /**< pointer the the linked transposed matrix; nullptr if none is linked */

   const double compress_ratio = 0.6;

   /** Version without transposed. Allocates a buffer and attempts to rebuild spare structure.  */
   void rebuild_spare_structure();

   /** Version with transposed initialized. Shifts all rows and attempts to restore the spare structure leaving n_spare after each row. */
   void rebuild_spare_structure_using_transposed();

   /** Remove the entry at pos in irow. Update map from the transposed matrix. Helper function for remove_entry_at_pos. */
   void remove_entry_at_pos_update_transposed_map(int irow, int64_t pos);

   /** Make sure at least n_rows can be added to the matrix (e.g. m_rows_max >= m_rows + n_rows). */
   void reserve_rows(int n_rows);

   /** Appends n empty rows to the back of the matrix. */
   void extend_rows(int n_rows);

   /** Appends n empty columns to the back of the matrix. */
   void extend_columns(int n_cols);

   /** Helper for add_coef; add entry to matrix without updating the transposed. Updates both maps. The user must have called ensure_space before this
    * method as ensure_space calls assert_correct and cannot be called during a partial modification! */
   void add_coef_transposed(int irow, int64_t idx_orig);

   /** Helper to assert correct matrix structure. Inactive when PIPS_DEBUG is not defined in SparseStorageDynamic.c. */
   void assert_correct() const;
};
#endif /* PIPS_IPM_CORE_SPARSELINEARALGEBRA_SPARSESTORAGEDYNAMIC_H_ */
