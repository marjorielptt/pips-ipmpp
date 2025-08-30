/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP */

#include "SparseSymmetricMatrix.h"
#include "SparseMatrix.h"
#include "SparseStorage.h"
#include <cassert>
#include <cmath>
#include "DenseVector.hpp"
#include "DoubleMatrixTypes.h"

int SparseSymmetricMatrix::is_a(int type) const {
   return type == kSparseSymMatrix || type == kSymMatrix;
}

SparseSymmetricMatrix::SparseSymmetricMatrix() : isLower(true) {
}

// TODO implement mStorage copy ctor..
SparseSymmetricMatrix::SparseSymmetricMatrix(const SparseSymmetricMatrix& mat)
    : mStorage{std::make_unique<SparseStorage>(mat.mStorage->m, mat.mStorage->n, mat.mStorage->len)}, isLower(mat.isLower) {
   mat.getStorage().copyFrom(mStorage->krowM, mStorage->jcolM, mStorage->M);
}

SparseSymmetricMatrix::SparseSymmetricMatrix(int size, int nnz, bool isLower)
    : mStorage{std::make_unique<SparseStorage>(size, size, nnz)}, isLower(isLower) {
}

SparseSymmetricMatrix::SparseSymmetricMatrix(std::unique_ptr<SparseStorage> m_storage, bool is_lower_)
    : mStorage{std::move(m_storage)}, isLower(is_lower_) {
}

SparseSymmetricMatrix::SparseSymmetricMatrix(int size, int nnz, int krowM[], int jcolM[], double M[], int deleteElts, bool isLower)
    : mStorage{std::make_unique<SparseStorage>(size, size, nnz, krowM, jcolM, M, deleteElts)}, isLower(isLower) {
}

void SparseSymmetricMatrix::putSparseTriple(const int irow[], int len, const int jcol[], const double A[], int& info) {
   assert(mStorageDynamic == nullptr);

   mStorage->putSparseTriple(irow, len, jcol, A, info);
}

/** Deep clone the given matrix and return an exact copy of it. For matrices with underlying SparesStorage (the lowest level spares matrix storage
 * in PIPS), if 'switch_to_dynamic_storage' is set, return a (deep) copy that uses SparseStorageDynamic instead. For dense underlying storages,
 * `switch_to_dynamic_storage` has no effect. */
std::unique_ptr<SymmetricMatrix> SparseSymmetricMatrix::clone_full(bool switch_to_dynamic_storage) const {
   std::unique_ptr<SparseSymmetricMatrix> clone;

   if (switch_to_dynamic_storage) {
      clone = std::make_unique<SparseSymmetricMatrix>();
      clone->mStorageDynamic = std::make_unique<SparseStorageDynamic>(*mStorage);
   }
   else {
      clone = std::make_unique<SparseSymmetricMatrix>(*this);
   }

   return clone;
}

void SparseSymmetricMatrix::init_static_storage_from_dynamic(const Vector<int>& nnz) {
   assert(mStorageDynamic != nullptr);

   const auto& nnz_dense = dynamic_cast<const DenseVector<int>&>(nnz);
   assert(mStorageDynamic->n_rows() >= nnz_dense.length());
   assert(mStorageDynamic->n_columns() >= nnz_dense.length());

   mStorageDynamic->sort();
   mStorage = mStorageDynamic->get_compressed_static_storage(nnz_dense.elements(), nnz_dense.elements());
}

void SparseSymmetricMatrix::free_dynamic_storage() {
   mStorageDynamic = nullptr;
}

void SparseSymmetricMatrix::fromGetDense(int row, int col, double* A, int lda, int rowExtent, int colExtent) const {
   assert(mStorageDynamic == nullptr);

   mStorage->fromGetDense(row, col, A, lda, rowExtent, colExtent);
}

void SparseSymmetricMatrix::getDiagonal(Vector<double>& vec) const {
   assert(mStorageDynamic == nullptr);

   mStorage->getDiagonal(vec);
}

void SparseSymmetricMatrix::setToDiagonal(const Vector<double>& vec) {
   assert(mStorageDynamic == nullptr);

   mStorage->setToDiagonal(vec);
}

void SparseSymmetricMatrix::diagonal_add_constant_from(int from, int length, double value) {
   assert(mStorageDynamic == nullptr);

   assert(0 <= from);
   assert(from + length <= this->size());
   mStorage->diagonal_add_constant_from(from, length, value);
}

void SparseSymmetricMatrix::diagonal_set_to_constant_from(int from, int length, double value) {
   assert(mStorageDynamic == nullptr);

   assert(0 <= from);
   assert(from + length <= this->size());
   mStorage->diagonal_set_to_constant_from(from, length, value);
}

void SparseSymmetricMatrix::symAtPutSpRow(int row, const double A[], int lenA, const int jcolA[], int& info) {
   assert(mStorageDynamic == nullptr);

   // Lower triangular put
   int lA = lenA;
   while (lA > 0 && jcolA[lA - 1] > row)
      lA--;
   if (lA > 0) {
      mStorage->atPutSpRow(row, A, lA, jcolA, info);
   }
   else {
      info = 0;
   }
}

void SparseSymmetricMatrix::symPutZeroes() {
   assert(mStorageDynamic == nullptr);
   assert(mStorage != nullptr);
   mStorage->clear();
}

void SparseSymmetricMatrix::fromGetSpRow(int row, int col, double A[], int lenA, int jcolA[], int& nnz, int colExtent, int& info) const {
   assert(mStorageDynamic == nullptr);

   mStorage->fromGetSpRow(row, col, A, lenA, jcolA, nnz, colExtent, info);
}

void SparseSymmetricMatrix::symAtPutSubmatrix(
      int this_start_row, int this_start_col, const AbstractMatrix& matrix, int matrix_start_row, int matrix_start_col, int n_rows, int n_cols) {
   assert(mStorageDynamic == nullptr);

   if (n_cols == 0 || n_rows == 0) {
      return;
   }

   /* storages for column indices and values of a row in matrix */
   std::vector<int> ja(n_cols);
   std::vector<double> a(n_cols);

   int info{0};
   int nnz = 0;
   for (int i = 0; i < n_rows; i++) {
      const int matrix_row = matrix_start_row + i;
      const int this_row = this_start_row + i;

      matrix.fromGetSpRow(matrix_row, matrix_start_col, a.data(), n_cols, ja.data(), nnz, n_cols, info);

      const int column_offset = this_start_col - matrix_start_col;
      std::for_each(ja.begin(), ja.begin() + nnz, [column_offset](int& d) { d += column_offset; });

      this->symAtPutSpRow(this_row, a.data(), nnz, ja.data(), info);
      assert(info == 0);
   }
}

std::pair<long long, long long> SparseSymmetricMatrix::n_rows_columns() const {
   if (mStorageDynamic != nullptr)
      return mStorageDynamic->n_rows_columns();
   else
      return mStorage->n_rows_columns();
}

long long SparseSymmetricMatrix::size() const {
   if (mStorageDynamic != nullptr)
      return mStorageDynamic->n_rows();
   else
      return mStorage->n_rows();
}

long long SparseSymmetricMatrix::n_rows() const {
   if (mStorageDynamic != nullptr)
      return mStorageDynamic->n_rows();
   else
      return mStorage->n_rows();
}

long long SparseSymmetricMatrix::n_columns() const {
   if (mStorageDynamic != nullptr)
      return mStorageDynamic->n_columns();
   else
      return mStorage->n_columns();
}

void SparseSymmetricMatrix::mult(double beta, Vector<double>& y_in, double alpha, const Vector<double>& x_in) const {
   assert(mStorageDynamic == nullptr);
   assert(x_in.length() == mStorage->n && y_in.length() == mStorage->m);

   const auto& x = dynamic_cast<const DenseVector<double>&>(x_in);
   auto& y = dynamic_cast<DenseVector<double>&>(y_in);

   mStorage->multSym(beta, y.elements(), alpha, x.elements());
}

void SparseSymmetricMatrix::transpose_mult(double beta, Vector<double>& y_in, double alpha, const Vector<double>& x_in) const {
   assert(mStorageDynamic == nullptr);
   assert(x_in.length() == mStorage->n && y_in.length() == mStorage->m);

   const auto& x = dynamic_cast<const DenseVector<double>&>(x_in);
   auto& y = dynamic_cast<DenseVector<double>&>(y_in);

   mStorage->multSym(beta, y.elements(), alpha, x.elements());
}

double SparseSymmetricMatrix::inf_norm() const {
   if (mStorageDynamic != nullptr)
      return mStorageDynamic->inf_norm();
   else
      return mStorage->inf_norm();
}

double SparseSymmetricMatrix::abminnormNonZero(double tol) const {
   if (mStorageDynamic != nullptr)
      return mStorageDynamic->abminnormNonZero(tol);
   else
      return mStorage->abminnormNonZero(tol);
}

void SparseSymmetricMatrix::write_to_stream(std::ostream& out) const {
   assert(mStorageDynamic == nullptr);

   mStorage->write_to_stream(out);
}

void SparseSymmetricMatrix::writeNNZpatternToStreamDense(std::ostream& out) const {
   assert(mStorageDynamic == nullptr);

   mStorage->writeNNZpatternToStreamDense(out);
}

void SparseSymmetricMatrix::write_to_streamDense(std::ostream& out) const {
   assert(mStorageDynamic == nullptr);

   mStorage->write_to_streamDense(out);
}

void SparseSymmetricMatrix::write_to_streamDenseRow(std::ostream& out, int row) const {
   assert(mStorageDynamic == nullptr);

   if (mStorage->n > 0) {
      assert(row < mStorage->m);
      mStorage->write_to_streamDenseRow(out, row);
   }
}

void SparseSymmetricMatrix::atPutDiagonal(int idiag, const Vector<double>& v) {
   assert(mStorageDynamic == nullptr);

   mStorage->atPutDiagonal(idiag, v);
}

void SparseSymmetricMatrix::atAddDiagonal(int idiag, const Vector<double>& v) {
   assert(mStorageDynamic == nullptr);

   mStorage->atAddDiagonal(idiag, v);
}

void SparseSymmetricMatrix::fromGetDiagonal(int idiag, Vector<double>& v) const {
   assert(mStorageDynamic == nullptr);

   mStorage->fromGetDiagonal(idiag, v);
}

void SparseSymmetricMatrix::symmetricScale(const Vector<double>& vec) {
   assert(mStorageDynamic == nullptr);

   mStorage->symmetricScale(vec);
}

void SparseSymmetricMatrix::columnScale(const Vector<double>& vec) {
   assert(mStorageDynamic == nullptr);

   mStorage->columnScale(vec);
}

void SparseSymmetricMatrix::rowScale(const Vector<double>& vec) {
   assert(mStorageDynamic == nullptr);

   mStorage->rowScale(vec);
}

void SparseSymmetricMatrix::scalarMult(double num) {
   assert(mStorageDynamic == nullptr);

   mStorage->scalarMult(num);
}

void SparseSymmetricMatrix::reduceToLower() {
   assert(mStorageDynamic == nullptr);

   mStorage->reduceToLower();
}

void SparseSymmetricMatrix::getSparseTriplet_c2fortran(int*& irn, int*& jcn, double*& val) const {
   assert(mStorageDynamic == nullptr);

   mStorage->getSparseTriplet_c2fortran(irn, jcn, val);
}

void SparseSymmetricMatrix::getSparseTriplet_fortran2fortran(int*& irn, int*& jcn, double*& val) const {
   assert(mStorageDynamic == nullptr);

   mStorage->getSparseTriplet_fortran2fortran(irn, jcn, val);
}

void SparseSymmetricMatrix::deleteZeroRowsCols(int*& new2orgIdx) {
   assert(mStorageDynamic == nullptr);

   mStorage->deleteZeroRowsColsSym(new2orgIdx);
}

std::unique_ptr<SparseMatrix> SparseSymmetricMatrix::shaveSymLeftBottom(int n_vars) {
   assert(mStorageDynamic == nullptr);

   assert(n_vars <= mStorage->n);
   assert(n_vars >= 0);
   //   SparseStorage* border = mStorage->shaveSymLeftBottom( n_vars );
   // TODO : not implemented properly ..
   assert(mStorage->len == 0);
   assert(mStorage->m == mStorage->n);

   mStorage->m -= n_vars;
   mStorage->n -= n_vars;

   auto m_border = std::make_unique<SparseStorage>(mStorage->m, n_vars, 0);
   auto border = std::make_unique<SparseMatrix>(std::move(m_border));

   return border;
}

void SparseSymmetricMatrix::append_empty_diagonal(int n_values) {
   assert(mStorageDynamic != nullptr);

   mStorageDynamic->append_empty_diagonal(n_values);
}
