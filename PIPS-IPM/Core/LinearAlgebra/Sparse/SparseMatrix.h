/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP */

#ifndef SPARSEMATRIX_H
#define SPARSEMATRIX_H

#include "../Abstract/Vector.hpp"
#include "../Abstract/AbstractMatrix.h"

#include "../Dense/DenseVector.hpp"

#include "SparseStorage.h"
#include "SparseSymmetricMatrix.h"
#include "SparseStorageDynamic.h"

#include <vector>

/** Represents sparse non-symmetric, possibly non-square matrices stored in
 *  row-major Harwell-Boeing format.
 *  @ingroup SparseLinearAlgebra
 */
class SparseMatrix : public GeneralMatrix {
private:
   static void
   getMinMaxVec(bool getMin, bool initializeVec, const SparseStorage* storage, const Vector<double>* coScaleVec, Vector<double>& minmaxVec);
   static void getMinMaxVec(bool getMin, bool initializeVec, const SparseStorageDynamic* storage_dynamic, const Vector<double>* coScaleVec,
         Vector<double>& minmaxVec);

   std::unique_ptr<SparseStorage> mStorage{};
   std::unique_ptr<SparseStorageDynamic> mStorageDynamic{};

   /* transposed will be initialized when necessary */
   mutable std::unique_ptr<SparseMatrix> m_Mt{};
public:

   void updateTransposed() const;
   void deleteTransposed() const;

   void write_row_lp_format(std::ostream& out, int i_row, int block_idx) const;

   SparseMatrix() : SparseMatrix(0,0,0) {};
   SparseMatrix(int rows, int cols, int nnz);
   SparseMatrix(int rows, int cols, int nnz, int krowM[], int jcolM[], double M[], int deleteElts = 0);
   explicit SparseMatrix(std::unique_ptr<SparseStorage> m_storage);

   /** Deep clone the given matrix and return an exact copy of it. For matrices with underlying SparesStorage (the lowest level spares matrix storage
    * in PIPS), if 'switch_to_dynamic_storage' is set, return a (deep) copy that uses SparseStorageDynamic instead. For dense underlying storages,
    * `switch_to_dynamic_storage` has no effect. */
   [[nodiscard]] std::unique_ptr<GeneralMatrix> clone_full(bool switchToDynamicStorage) const override;

   using GeneralMatrix::cloneEmptyRows;
   std::unique_ptr<GeneralMatrix> cloneEmptyRows(bool switchToDynamicStorage) const override;

   std::unique_ptr<SparseMatrix> cloneEmptyRowsTransposed(bool switchToDynamicStorage = false) const;

   [[nodiscard]] std::pair<long long, long long> n_rows_columns() const override;
   [[nodiscard]] long long n_rows() const override;
   [[nodiscard]] long long n_columns() const override;

   /** The actual number of structural non-zero elements in this sparse
    *  matrix. This includes so-called "accidental" zeros, elements that
    *  are treated as non-zero even though their value happens to be zero.
    */
   int numberOfNonZeros() const override;

   int is_a(int matType) const override;

   bool isEmpty() const;

   void atPutDense(int row, int col, const double* A, int lda, int rowExtent, int colExtent) override;
   void fromGetDense(int row, int col, double* A, int lda, int rowExtent, int colExtent) const override;

   void columnScale(const Vector<double>& vec) override;
   void rowScale(const Vector<double>& vec) override;
   void symmetricScale(const Vector<double>& vec) override;
   void scalarMult(double num) override;

   void fromGetSpRow(int row, int col, double A[], int lenA, int jcolA[], int& nnz, int colExtent, int& info) const override;
   void atPutSubmatrix(int destRow, int destCol, const AbstractMatrix& M, int srcRow, int srcCol, int rowExtent, int colExtent) override;
   void atPutSpRow(int col, const double A[], int lenA, const int jcolA[], int& info) override;

   void putSparseTriple(const int irow[], int len, const int jcol[], const double A[], int& info) override;

   void getDiagonal(Vector<double>& vec) const override;
   void setToDiagonal(const Vector<double>& vec) override;

   void mult(double beta, Vector<double>& y, double alpha, const Vector<double>& x) const override;
   void mult_transform(double beta, Vector<double>& y, double alpha, const Vector<double>& x, const std::function<double(const double&)>& transform) const override;
   void multMatSymUpper(double beta, SymmetricMatrix& y, double alpha, const double x[], int yrowstart, int ycolstart) const;

   void transpose_mult(double beta, Vector<double>& y, double alpha, const Vector<double>& x) const override;
   void transpose_mult_transform(double beta, Vector<double>& y, double alpha, const Vector<double>& x, const std::function<double(const double&)>& transform) const override;
   void transmultMatSymUpper(double beta, SymmetricMatrix& y, double alpha, const double x[], int yrowstart, int ycolstart) const;

   /** y = beta * y + this^T diag(d)^-1 x */
   void transpose_mult_div(double beta, Vector<double>& y, double alpha, const Vector<double>& x, const Vector<double>& d) const;

   /** Return upper triangular symbolic (unset values) matrix whose pattern matches this^T * this. */
   std::unique_ptr<SparseSymmetricMatrix> compute_symbolic_ATA() const;

   /** Compute res = this^T D this where D=diag(d) is a diagonal matrix. Assumes res has been allocated calling compute_symbolic_ATA first. If invD is
    * true, D is inverted during computation and computes res = this^T int(D) this. */
   template <bool invD>
   void compute_values_ATDA(const DenseVector<double>& d, SparseSymmetricMatrix& res) const;

   /** initialize (dynamic) transposed matrix */
   void initTransposed(bool dynamic = false) const;

   [[nodiscard]] double inf_norm() const override;
   [[nodiscard]] double abminnormNonZero(double tol) const override;

   void write_to_stream(std::ostream& out) const override;
   void write_to_streamDense(std::ostream& out) const override;
   void write_to_streamDenseRow(std::ostream& out, int rowidx) const override;
   void writeDashedLineToStream(std::ostream& out) const override;

   /** Make the elements in this matrix symmetric. The elements of interest
    *  must be in the lower triangle, and the upper triangle must be empty.
    *  @param info zero if the operation succeeded. Otherwise, insufficient
    *  space was allocated to symmetrize the matrix.
    */
   void symmetrize(int& info);

   void atPutDiagonal(int idiag, const Vector<double>& v) override;
   void atAddDiagonal(int idiag, const Vector<double>& v) override;
   void fromGetDiagonal(int idiag, Vector<double>& v) const override;

   [[nodiscard]] int* krowM() { return mStorage->krowM; }
   [[nodiscard]] const int* krowM() const { return mStorage->krowM; }

   [[nodiscard]] int* jcolM() { return mStorage->jcolM; }
   [[nodiscard]] const int* jcolM() const { return mStorage->jcolM; }

   [[nodiscard]] double* M() { return mStorage->M; }
   [[nodiscard]] const double* M() const { return mStorage->M; }

   [[nodiscard]] SparseStorageDynamic& getStorageDynamic() {
      assert(mStorageDynamic);
      return *mStorageDynamic;
   }

   [[nodiscard]] const SparseStorageDynamic& getStorageDynamic() const {
      assert(mStorageDynamic);
      return *mStorageDynamic;
   }

   /** Returns nullptr if this matrix has no dynamic storage. */
   [[nodiscard]] SparseStorageDynamic* getStorageDynamicPtr() {
      return mStorageDynamic.get();
   }

   /** Returns nullptr if this matrix has no dynamic storage. */
   [[nodiscard]] const SparseStorageDynamic* getStorageDynamicPtr() const {
      return mStorageDynamic.get();
   }


   [[nodiscard]] SparseStorage& getStorage() {
      assert(mStorage);
      return *mStorage;
   }

   [[nodiscard]] const SparseStorage& getStorage() const {
      assert(mStorage);
      return *mStorage;
   }

   [[nodiscard]] SparseStorageDynamic& getStorageDynamicTransposed() {
      assert(m_Mt && m_Mt->hasDynamicStorage());
      return m_Mt->getStorageDynamic();
   }

   /** Returns nullptr if this matrix has no transposed or the transposed has not sparse storage dynamic. */
   [[nodiscard]] SparseStorageDynamic* getStorageDynamicTransposedPtr() {
      if (!m_Mt)         return nullptr;
      else
         return m_Mt->getStorageDynamicPtr();
   }

   /** Returns nullptr if this matrix has no transposed or the transposed has not sparse storage dynamic. */
   [[nodiscard]] SparseStorageDynamic* getStorageDynamicTransposedPtr() const {
      if (!m_Mt)
         return nullptr;
      else
         return m_Mt->getStorageDynamicPtr();
   }

   [[nodiscard]] const SparseStorageDynamic& getStorageDynamicTransposed() const {
      assert(m_Mt && m_Mt->hasDynamicStorage());
      return m_Mt->getStorageDynamic();
   }

   [[nodiscard]] SparseStorage& getStorageTransposed() {
      assert(m_Mt);
      return m_Mt->getStorage();
   }

   [[nodiscard]] const SparseStorage& getStorageTransposed() const {
      assert(m_Mt);
      return m_Mt->getStorage();
   }

   [[nodiscard]] bool hasDynamicStorage() const { return (mStorageDynamic != nullptr); };

   void addNnzPerRow(Vector<int>& nnzVec) const;
   void addNnzPerCol(Vector<int>& nnzVec) const;
   void addNnzPerCol(Vector<int>& nnzVec, int begin_cols, int end_cols) const;

   /** fill vector with absolute minimum/maximum value of each row */
   void getRowMinMaxVec(bool getMin, bool initializeVec, const Vector<double>* colScaleVec, Vector<double>& minmaxVec) const override;

   /** fill vector with absolute minimum/maximum value of each column */
   void getColMinMaxVec(bool getMin, bool initializeVec, const Vector<double>* rowScaleVec, Vector<double>& minmaxVec) const override;

   void sum_transform_rows(Vector<double>& result, const std::function<double(const double&)>& transform) const override;
   void sum_transform_columns(Vector<double>& result, const std::function<double(const double&)>& transform) const override;

   void addRowSums(Vector<double>& sumVec) const override;
   void addColSums(Vector<double>& sumVec) const override;

   void initStaticStorageFromDynamic(const Vector<int>& rowNnzVec, const Vector<int>* colNnzVec);

   void permuteRows(const std::vector<unsigned int>& permvec);

   void permuteCols(const std::vector<unsigned int>& permvec);

   void getLinkVarsNnz(std::vector<int>& vec) const;

   void updateNonEmptyRowsCount(std::vector<int>& rowcount) const;

   void updateNonEmptyRowsCountNew(int blockPosition, std::vector<int>& n_blocks_per_row, std::vector<int>& row_start_block,
         std::vector<int>& row_end_block) const;
   void updateNonEmptyRowsCount(int blockPosition, std::vector<int>& n_blocks_per_row, std::vector<int>& row_start_block,
         std::vector<int>& row_end_block) const;

   const SparseMatrix& getTranspose() const;
   SparseMatrix& getTranspose();

   void deleteEmptyRows(int*& orgIndex);

   void fromGetRowsBlock(const int* rowIndices, int nRows, int arrayLineSize, int arrayLineOffset, double* rowsArrayDense,
         int* rowSparsity = nullptr) const;

   void fromGetRowsBlock(int row_start, int n_rows, int array_line_size, int array_line_offset, double* rows_array_dense,
         int* row_sparsity = nullptr) const;

   void
   fromGetColsBlock(const int* colIndices, int nCols, int arrayLineSize, int arrayLineOffset, double* colsArrayDense, int* rowSparsity = nullptr) const;

   void
   fromGetColsBlock(int col_start, int n_cols, int array_line_size, int array_line_offset, double* cols_array_dense, int* row_sparsity = nullptr) const;

   bool hasTransposed() const;

   void freeDynamicStorage();

   void clear_matrix();

   /** Append alpha times a new row to the matrix. If nnz == 0, appends an empty row. If nnz > 0, val != nullptr and idx != nullptr is required.
    * Returns the index of the appended row. */
   int append_row(const double* val, const int* idx, int nnz, double alpha = 1.0);

   /** Append a new column to the matrix. If nnz == 0, appends an empty column. If nnz > 0, val != nullptr and idx != nullptr is required. Returns the
    * index of the appended row. */
   int append_column(const double* val, const int* idx, int nnz);

   /** Append row from matrix to this matrix. */
   int append_row(const SparseMatrix& matrix, int row);

   void append_matrix_rows(const SparseMatrix& other);
   void append_diagonal_matrix_columns(const std::vector<double>& diagonal);
   void append_empty_columns(int n_columns);
   void append_empty_rows(int n_rows);

   double localRowTimesVec(const DenseVector<double>& vec, int row) const;
   void axpyWithRowAt(double alpha, DenseVector<double>& y, int row) const;
   void axpyWithRowAtPosNeg(double alpha, DenseVector<double>& y_pos, DenseVector<double>& y_neg, int row) const;

   /** For the row a and each non-zero entry i, compute the maximum of the conditional ratio
    *   ratio_i = {vec_pos_i / |a_i|    a_i > 0
    *             {vec_neg_i / |a_i|    a_i < 0
    */
   double max_row_ratio(int row, const DenseVector<double>& vec_pos, const DenseVector<double>& vec_neg) const;

   /** Remove all non-zeros for a given row. Does not change the size of the matrix. */
   void clear_row(int row);

   /** Remove all non-zeros for a given column. Does not change the size of the matrix. */
   void clear_column(int col);

   /** Remove the last n_cols from this storage. Only clears the columns if the transposed storage is initialized. */
   void remove_columns_from_back(int n_cols);

   void removeEntryAtRowCol(int row, int col);
   void removeEntryAtRowColIndex(int row, int64_t col_index);

   void addColToRow(double coeff, int col, int row);

   /** Change the entry of irow at postion pos to coef_new. */
   void change_coef(double coef_new, int irow, int64_t pos);

   std::unique_ptr<SparseMatrix> shaveLeft(int n_cols);
   std::unique_ptr<GeneralMatrix> shaveBottom(int n_rows) override;
   void dropNEmptyRowsBottom(int n_rows);
   void dropNEmptyRowsTop(int n_rows);

   ~SparseMatrix() override = default;
};

#endif
