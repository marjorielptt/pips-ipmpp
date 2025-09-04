/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP */

#include "SparseMatrix.h"
#include "SparseStorage.h"
#include <cassert>
#include "DenseVector.hpp"
#include "DoubleMatrixTypes.h"
#include <limits>
#include "SparseSymmetricMatrix.h"

int SparseMatrix::is_a(int type) const {
   return type == kSparseGenMatrix || type == kGenMatrix;
}

SparseMatrix::SparseMatrix(int rows, int cols, int nnz) : mStorage{std::make_unique<SparseStorage>(rows, cols, nnz)} {
}

SparseMatrix::SparseMatrix(int rows, int cols, int nnz, int krowM[], int jcolM[], double M[], int deleteElts)
   : mStorage{std::make_unique<SparseStorage>(rows, cols, nnz, krowM, jcolM, M, deleteElts)} {}

SparseMatrix::SparseMatrix( std::unique_ptr<SparseStorage> m_storage) : mStorage{std::move(m_storage)} {}

/* create a matrix with the same amount of columns but no rows in it */
std::unique_ptr<GeneralMatrix> SparseMatrix::cloneEmptyRows(bool switchToDynamicStorage) const {
   std::unique_ptr<SparseMatrix> clone;

   if (switchToDynamicStorage) {
      clone = std::make_unique<SparseMatrix>();
      clone->mStorageDynamic = std::make_unique<SparseStorageDynamic>(0, mStorage->n, 0);
      assert(!m_Mt);
   } else {
      clone = std::make_unique<SparseMatrix>(0, mStorage->n, 0);
   }

   if (m_Mt) {
      assert(!clone->m_Mt);
      clone->m_Mt = std::make_unique<SparseMatrix>(0, m_Mt->getStorage().length(), 0);
   }

   return std::move(clone);
}

/* same as clone empty rows but transposes the matrix first */
std::unique_ptr<SparseMatrix> SparseMatrix::cloneEmptyRowsTransposed(bool switchToDynamicStorage) const {
   std::unique_ptr<SparseMatrix> clone;

   if (switchToDynamicStorage) {
      clone = std::make_unique<SparseMatrix>();
      clone->mStorageDynamic = std::make_unique<SparseStorageDynamic>(0, mStorage->m, 0);
      assert(!m_Mt);
   } else {
      clone = std::make_unique<SparseMatrix>(0, mStorage->m, 0);
   }

   if (m_Mt) {
      assert(clone->m_Mt == nullptr);
      clone->m_Mt = std::make_unique<SparseMatrix>(0, m_Mt->getStorage().m, 0);
   }

   return clone;
}

/** Deep clone the given matrix and return an exact copy of it. For matrices with underlying SparesStorage (the lowest level spares matrix storage
 * in PIPS), if 'switch_to_dynamic_storage' is set, return a (deep) copy that uses SparseStorageDynamic instead. For dense underlying storages,
 * `switch_to_dynamic_storage` has no effect. */
std::unique_ptr<GeneralMatrix> SparseMatrix::clone_full(bool switchToDynamicStorage) const {
   std::unique_ptr<SparseMatrix> clone;

   if (switchToDynamicStorage) {
      clone = std::make_unique<SparseMatrix>();
      clone->mStorageDynamic = std::make_unique<SparseStorageDynamic>(*mStorage);
      assert(!m_Mt);
   }
   else {
      clone = std::make_unique<SparseMatrix>(mStorage->m, mStorage->n, mStorage->len);
      mStorage->copyFrom(clone->krowM(), clone->jcolM(), clone->M());
   }

   if (m_Mt) {
      assert(clone->m_Mt == nullptr);
      SparseStorage& storage_t = m_Mt->getStorage();

      clone->m_Mt = std::make_unique<SparseMatrix>(storage_t.m, storage_t.length(), storage_t.len);
      storage_t.copyFrom(clone->m_Mt->krowM(), clone->m_Mt->jcolM(), clone->m_Mt->M());
   }

   return clone;
}

void SparseMatrix::atPutDense(int row, int col, const double* A, int lda, int rowExtent, int colExtent) {
   mStorage->atPutDense(row, col, A, lda, rowExtent, colExtent);
   assert(m_Mt == nullptr);
}


void SparseMatrix::fromGetDense(int row, int col, double* A, int lda, int rowExtent, int colExtent) const {
   mStorage->fromGetDense(row, col, A, lda, rowExtent, colExtent);
}


void SparseMatrix::fromGetSpRow(int row, int col, double A[], int lenA, int jcolA[], int& nnz, int colExtent,
   int& info) const {
   mStorage->fromGetSpRow(row, col, A, lenA, jcolA, nnz, colExtent, info);
}


void SparseMatrix::putSparseTriple(const int irow[], int len, const int jcol[], const double A[], int& info) {
   mStorage->putSparseTriple(irow, len, jcol, A, info);
   assert(m_Mt == nullptr);
}


void SparseMatrix::write_to_stream(std::ostream& out) const {
   mStorage->write_to_stream(out);
}

void SparseMatrix::write_to_streamDense(std::ostream& out) const {
   assert(mStorage);
   assert(!mStorageDynamic);

   mStorage->write_to_streamDense(out);
}

void SparseMatrix::write_to_streamDenseRow(std::ostream& out, int rowidx) const {
   assert(mStorage);
   assert(!mStorageDynamic);

   if (mStorage->n > 0) {
      assert(rowidx < mStorage->m);
      mStorage->write_to_streamDenseRow(out, rowidx);
   }
}

void SparseMatrix::writeDashedLineToStream(std::ostream& out) const {
   if (mStorageDynamic != nullptr) {
      for (int i = 0; i < mStorageDynamic->n_columns(); ++i)
         out << "-\t";
   } else {
      for (int i = 0; i < mStorage->n; ++i)
         out << "-\t";
   }
}

void SparseMatrix::getDiagonal(Vector<double>& vec) const {
   mStorage->getDiagonal(vec);
}


void SparseMatrix::setToDiagonal(const Vector<double>& vec) {
   mStorage->setToDiagonal(vec);
   assert(m_Mt == nullptr);
}


void SparseMatrix::atPutSpRow(int row, const double A[], int lenA, const int jcolA[], int& info) {
   mStorage->atPutSpRow(row, A, lenA, jcolA, info);
   assert(m_Mt == nullptr);
}

int SparseMatrix::numberOfNonZeros() const {
   if (mStorageDynamic)
      return mStorageDynamic->get_nnz();
   else
      return mStorage->numberOfNonZeros();
}

bool SparseMatrix::isEmpty() const {
   if (mStorageDynamic)
      return mStorageDynamic->get_nnz() == 0;
   else
      return mStorage->n == 0 && mStorage->m == 0 && mStorage->len == 0;
}

void SparseMatrix::symmetrize(int& info) {
   mStorage->symmetrize(info);
   assert(m_Mt == nullptr);
}

std::pair<long long, long long> SparseMatrix::n_rows_columns() const {
   if (mStorageDynamic) {
      return mStorageDynamic->n_rows_columns();
   } else {
      return mStorage->n_rows_columns();
   }
}

long long SparseMatrix::n_rows() const {
   if (mStorageDynamic) {
      return mStorageDynamic->n_rows();
   } else {
      return mStorage->n_rows();
   }
}

long long SparseMatrix::n_columns() const {
   if (mStorageDynamic) {
      return mStorageDynamic->n_columns();
   } else {
      return mStorage->n_columns();
   }
}

void
SparseMatrix::atPutSubmatrix(int destRow, int destCol, const AbstractMatrix& M, int srcRow, int srcCol, int rowExtent,
   int colExtent) {
   int i, k;
   int info, nnz;

   auto* ja = new int[colExtent];
   auto* a = new double[colExtent];

   nnz = 0;
   for (i = 0; i < rowExtent; i++) {
      M.fromGetSpRow(srcRow + i, srcCol, a, colExtent, ja, nnz, colExtent, info);
      for (k = 0; k < nnz; k++) {
         ja[k] += (destCol - srcCol);
      }
      mStorage->atPutSpRow(destRow + i, a, nnz, ja, info);
      assert(m_Mt == nullptr);
   }

   delete[] ja;
   delete[] a;
}

void SparseMatrix::mult(double beta, Vector<double>& y_in, double alpha, const Vector<double>& x_in) const {
   assert(x_in.length() == mStorage->n && y_in.length() == mStorage->m);

   const auto& x = dynamic_cast<const DenseVector<double>&>(x_in);
   auto& y = dynamic_cast<DenseVector<double>&>(y_in);
   mStorage->mult(beta, y.elements(), alpha, x.elements());
}

void SparseMatrix::mult_transform(double beta, Vector<double>& y_in, double alpha, const Vector<double>& x_in,
   const std::function<double(const double&)>& transform) const {
   assert(x_in.length() == mStorage->n && y_in.length() == mStorage->m);

   const auto& x = dynamic_cast<const DenseVector<double>&>(x_in);
   auto& y = dynamic_cast<DenseVector<double>&>(y_in);
   mStorage->mult_transform(beta, y.elements(), alpha, x.elements(), transform);
}

void SparseMatrix::multMatSymUpper(double beta, SymmetricMatrix& y, double alpha, const double x[], int yrowstart,
   int ycolstart) const {
   auto& y_sparse = dynamic_cast<SparseSymmetricMatrix&>(y);
   assert(!y_sparse.is_lower());

   mStorage->multMatSymUpper(beta, y_sparse.getStorage(), alpha, x, yrowstart, ycolstart);
}

void SparseMatrix::transmultMatSymUpper(double beta, SymmetricMatrix& y, double alpha, const double x[], int yrowstart,
   int ycolstart) const {
   if (!m_Mt)
      initTransposed();
   assert(m_Mt);

   auto& y_sparse = dynamic_cast<SparseSymmetricMatrix&>(y);
   assert(!y_sparse.is_lower());

   m_Mt->getStorage().multMatSymUpper(beta, y_sparse.getStorage(), alpha, x, yrowstart, ycolstart);
}

void SparseMatrix::transpose_mult(double beta, Vector<double>& y_in, double alpha, const Vector<double>& x_in) const {
   assert(x_in.length() == mStorage->m && y_in.length() == mStorage->n);

   const auto& x = dynamic_cast<const DenseVector<double>&>(x_in);
   auto& y = dynamic_cast<DenseVector<double>&>(y_in);
   mStorage->transMult(beta, y.elements(), alpha, x.elements());
}

void SparseMatrix::transpose_mult_transform(double beta, Vector<double>& y_in, double alpha, const Vector<double>& x_in,
   const std::function<double(const double&)>& transform) const {
   assert(x_in.length() == mStorage->m && y_in.length() == mStorage->n);

   const auto& x = dynamic_cast<const DenseVector<double>&>(x_in);
   auto& y = dynamic_cast<DenseVector<double>&>(y_in);
   mStorage->transpose_mult_transform(beta, y.elements(), alpha, x.elements(), transform);
}

void SparseMatrix::transMultD(double beta, Vector<double>& y_, double alpha, const Vector<double>& x_,
   const Vector<double>& d_) const {
   const auto& x = dynamic_cast<const DenseVector<double>&>(x_);
   const auto& d = dynamic_cast<const DenseVector<double>&>(d_);
   auto& y = dynamic_cast<DenseVector<double>&>(y_);

   assert(x.length() == d.length());
   if (x.length() == 0 || y.length() == 0)
      return;
   assert(x.length() > 0 && y.length() > 0);
   assert(x.length() == mStorage->m);
   assert(y.length() == mStorage->n);

   mStorage->transMultD(beta, y.elements(), alpha, x.elements(), d.elements());
}

double SparseMatrix::inf_norm() const {
   if (mStorage)
      return mStorage->inf_norm();
   else
      return 0.0;
}

double SparseMatrix::abminnormNonZero(double tol) const {
   if (mStorage)
      return mStorage->abminnormNonZero(tol);
   else
      return std::numeric_limits<double>::infinity();
}

void SparseMatrix::atPutDiagonal(int idiag, const Vector<double>& vvec) {
   const auto& v = dynamic_cast<const DenseVector<double>&>(vvec);

   mStorage->atPutDiagonal(idiag, &v[0], v.length());

   if (m_Mt)
      m_Mt->atPutDiagonal(idiag, vvec);
}

void SparseMatrix::atAddDiagonal(int idiag, const Vector<double>& vvec) {
   const auto& v = dynamic_cast<const DenseVector<double>&>(vvec);
   mStorage->atAddDiagonal(idiag, &v[0], v.length());

   if (m_Mt)
      m_Mt->atAddDiagonal(idiag, vvec);
}

void SparseMatrix::fromGetDiagonal(int idiag, Vector<double>& vvec) const {
   mStorage->fromGetDiagonal(idiag, vvec);
}

void SparseMatrix::columnScale(const Vector<double>& vec) {
   mStorage->columnScale(vec);

   if (m_Mt)
      m_Mt->rowScale(vec);
}

void SparseMatrix::symmetricScale(const Vector<double>& vec) {
   mStorage->symmetricScale(vec);

   if (m_Mt)
      m_Mt->symmetricScale(vec);
}

void SparseMatrix::rowScale(const Vector<double>& vec) {
   mStorage->rowScale(vec);

   if (m_Mt)
      m_Mt->columnScale(vec);
}

void SparseMatrix::scalarMult(double num) {
   mStorage->scalarMult(num);

   if (m_Mt != nullptr)
      m_Mt->scalarMult(num);
}

void SparseMatrix::matTransDMultMat(const Vector<double>& d_, SymmetricMatrix** res) const {
   const auto& d = dynamic_cast<const DenseVector<double>&>(d_);

   int m = mStorage->m;
   int n = mStorage->n;
   int nnz = mStorage->numberOfNonZeros();

   if (!*res) {
      assert(!m_Mt);
      //we need to form the transpose
      m_Mt = std::make_unique<SparseMatrix>(n, m, nnz);
      mStorage->transpose(m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M());

      //find the sparsity pattern of the product -> the buffers for result will be allocated
      int* krowMtM = nullptr;
      int* jcolMtM = nullptr;
      double* dMtM = nullptr;
      mStorage->matTransDSymbMultMat(&d[0], m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M(), &krowMtM, &jcolMtM, &dMtM);

      *res = new SparseSymmetricMatrix(n, krowMtM[n], krowMtM, jcolMtM, dMtM, 1);
   }

   assert(res);
   assert(m_Mt);

   auto* MtDM = dynamic_cast<SparseSymmetricMatrix*>(*res);

   mStorage->matTransDMultMat(&d[0], m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M(), MtDM->krowM(), MtDM->jcolM(), MtDM->M());
}

void SparseMatrix::initTransposed(bool dynamic) const {
   if (m_Mt)
      return;

   if (dynamic) {
      assert(mStorageDynamic != nullptr);
      m_Mt = std::make_unique<SparseMatrix>();
      m_Mt->mStorageDynamic = mStorageDynamic->get_transposed(true);
   }
   else {
      const int m = mStorage->m;
      const int n = mStorage->n;
      const int nnz = mStorage->numberOfNonZeros();

      m_Mt = std::make_unique<SparseMatrix>(n, m, nnz);
      mStorage->transpose(m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M());
   }
}

void SparseMatrix::matTransDinvMultMat(const Vector<double>& d_, SymmetricMatrix** res) const {
   const auto& d = dynamic_cast<const DenseVector<double>&>(d_);
   const int m = mStorage->m;
   const int n = mStorage->n;
   const int nnz = mStorage->numberOfNonZeros();

   if (!*res) {

      // we need to form the transpose
      if (!m_Mt) {
         m_Mt = std::make_unique<SparseMatrix>(n, m, nnz);
         mStorage->transpose(m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M());
      }

      //find the sparsity pattern of the product -> the buffers for result will be allocated
      int* krowMtM = nullptr;
      int* jcolMtM = nullptr;
      double* dMtM = nullptr;
      mStorage->matTransDSymbMultMat(&d[0], m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M(), &krowMtM, &jcolMtM, &dMtM);

      *res = new SparseSymmetricMatrix(n, krowMtM[n], krowMtM, jcolMtM, dMtM, 1);
   }

   assert(res);
   assert(m_Mt);

   auto* MtDM = dynamic_cast<SparseSymmetricMatrix*>(*res);

   mStorage->matTransDinvMultMat(&d[0], m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M(), MtDM->krowM(), MtDM->jcolM(),
      MtDM->M());

   assert(mStorage->isValid());
}

void SparseMatrix::matMultTrans(SymmetricMatrix** res) const {
   int m = mStorage->m;
   int n = mStorage->n;
   int nnz = mStorage->numberOfNonZeros();

   DenseVector<double> d(n);
   d.setToConstant(1.0);

   if (*res == nullptr) {
      //we need to form the transpose
      if (!m_Mt) {
         m_Mt = std::make_unique<SparseMatrix>(n, m, nnz);
         mStorage->transpose(m_Mt->krowM(), m_Mt->jcolM(), m_Mt->M());
      }
      //find the sparsity pattern of the product -> the buffers for result will be allocated
      int* krowMtM = nullptr;
      int* jcolMtM = nullptr;
      double* dMtM = nullptr;

      m_Mt->mStorage->matTransDSymbMultMat(&d[0], krowM(), jcolM(), M(), &krowMtM, &jcolMtM, &dMtM);
      *res = new SparseSymmetricMatrix(m, krowMtM[m], krowMtM, jcolMtM, dMtM, 1);
   }
   auto* MMt = dynamic_cast<SparseSymmetricMatrix*>(*res);
   m_Mt->mStorage->matTransDMultMat(&d[0], krowM(), jcolM(), M(), MMt->krowM(), MMt->jcolM(), MMt->M());
}


void SparseMatrix::addNnzPerRow(Vector<int>& nnzVec) const {
   auto& vec = dynamic_cast<DenseVector<int>&>(nnzVec);

   if (mStorageDynamic != nullptr) {
      assert(vec.length() == mStorageDynamic->n_rows());
      mStorageDynamic->add_row_nnz(vec.elements());
   } else {
      assert(vec.length() == mStorage->m);
      mStorage->addNnzPerRow(vec.elements());
   }
}

void SparseMatrix::addNnzPerCol(Vector<int>& nnzVec) const {
   auto& vec = dynamic_cast<DenseVector<int>&>(nnzVec);

   if (!m_Mt)
      initTransposed();

   if (m_Mt->mStorageDynamic != nullptr) {
      assert(vec.length() == m_Mt->mStorageDynamic->n_rows());
      m_Mt->mStorageDynamic->add_row_nnz(vec.elements());
   } else {
      assert(vec.length() == m_Mt->mStorage->m);
      m_Mt->mStorage->addNnzPerRow(vec.elements());
   }
}

void SparseMatrix::addNnzPerCol(Vector<int>& nnzVec, int begin_cols, int end_cols) const {
   assert(0 <= begin_cols && begin_cols <= end_cols);
   assert(end_cols - begin_cols <= nnzVec.length());

   auto& vec = dynamic_cast<DenseVector<int>&>(nnzVec);

   if (!m_Mt)
      initTransposed();

   if (m_Mt->mStorageDynamic != nullptr) {
      assert(end_cols <= m_Mt->mStorageDynamic->n_rows());
      m_Mt->mStorageDynamic->add_row_nnz(vec.elements(), begin_cols, end_cols);
   } else {
      assert(end_cols <= m_Mt->mStorage->m);
      m_Mt->mStorage->addNnzPerRow(vec.elements(), begin_cols, end_cols);
   }
}

void SparseMatrix::sum_transform_rows(Vector<double>& result_, const std::function<double(const double&)>& transform) const {
   if (mStorageDynamic)
      mStorageDynamic->sum_transform_rows(result_, transform);
   else
      mStorage->sum_transform_rows(result_, transform);
}

void SparseMatrix::sum_transform_columns(Vector<double>& result, const std::function<double(const double&)>& transform) const {
   if (!m_Mt) {
      initTransposed(mStorageDynamic != nullptr);
   }

   if (mStorageDynamic) {
      m_Mt->mStorageDynamic->sum_transform_rows(result, transform);
   }
   else {
      m_Mt->mStorage->sum_transform_rows(result, transform);
   }
}

void SparseMatrix::addRowSums(Vector<double>& sumVec) const {
   auto& vec = dynamic_cast<DenseVector<double>&>(sumVec);

   assert(mStorageDynamic == nullptr && mStorage != nullptr);
   assert(vec.length() == mStorage->m);

   mStorage->addRowSums(vec.elements());
}

void SparseMatrix::addColSums(Vector<double>& sumVec) const {
   if (!m_Mt)
      initTransposed();

   assert(m_Mt);
   assert(!m_Mt->mStorageDynamic && m_Mt->mStorage);

   auto& vec = dynamic_cast<DenseVector<double>&>(sumVec);
   assert(vec.length() == m_Mt->mStorage->m);

   m_Mt->mStorage->addRowSums(vec.elements());
}

void SparseMatrix::getMinMaxVec(bool getMin, bool initializeVec, const SparseStorageDynamic* storage_dynamic,
   const Vector<double>* coScaleVec,
   Vector<double>& minmaxVec) {
   auto& mvec = dynamic_cast<DenseVector<double>&>(minmaxVec);

   assert(mvec.length() == storage_dynamic->n_rows());

   if (initializeVec) {
      if (getMin)
         mvec.setToConstant(std::numeric_limits<double>::max());
      else
         mvec.setToConstant(0.0);
   }

   if (coScaleVec) {
      const auto* covec = dynamic_cast<const DenseVector<double>*>(coScaleVec);

      storage_dynamic->getRowMinMaxVec(getMin, covec->elements(), mvec.elements());
   } else {
      storage_dynamic->getRowMinMaxVec(getMin, nullptr, mvec.elements());
   }
}

void SparseMatrix::getMinMaxVec(bool getMin, bool initializeVec, const SparseStorage* storage,
   const Vector<double>* coScaleVec,
   Vector<double>& minmaxVec) {
   auto& mvec = dynamic_cast<DenseVector<double>&>(minmaxVec);

   assert(mvec.length() == storage->m);
   if (initializeVec) {
      if (getMin)
         mvec.setToConstant(std::numeric_limits<double>::max());
      else
         mvec.setToZero();
   }

   if (coScaleVec) {
      const auto* covec = dynamic_cast<const DenseVector<double>*>(coScaleVec);

      storage->getRowMinMaxVec(getMin, covec->elements(), mvec.elements());
   } else {
      storage->getRowMinMaxVec(getMin, nullptr, mvec.elements());
   }
}

void SparseMatrix::getRowMinMaxVec(bool getMin, bool initializeVec, const Vector<double>* colScaleVec,
   Vector<double>& minmaxVec) const {
   if (hasDynamicStorage())
      getMinMaxVec(getMin, initializeVec, mStorageDynamic.get(), colScaleVec, minmaxVec);
   else
      getMinMaxVec(getMin, initializeVec, mStorage.get(), colScaleVec, minmaxVec);
}

void SparseMatrix::getColMinMaxVec(bool getMin, bool initializeVec, const Vector<double>* rowScaleVec,
   Vector<double>& minmaxVec) const {
   if (hasDynamicStorage()) {
      assert(mStorageDynamic);
      assert(m_Mt->hasDynamicStorage());

      getMinMaxVec(getMin, initializeVec, &getStorageDynamicTransposed(), rowScaleVec, minmaxVec);
   } else {
      // we may need to form the transpose
      if (!m_Mt)
         initTransposed();

      getMinMaxVec(getMin, initializeVec, m_Mt->mStorage.get(), rowScaleVec, minmaxVec);
   }
}

void SparseMatrix::initStaticStorageFromDynamic(const Vector<int>& rowNnzVec, const Vector<int>* colNnzVec) {
   assert(mStorageDynamic);

   const auto& rowNnzVecSimple = dynamic_cast<const DenseVector<int>&>(rowNnzVec);
   const auto* colNnzVecSimple = dynamic_cast<const DenseVector<int>*>(colNnzVec);

   assert(mStorageDynamic->n_rows() >= rowNnzVec.length());
   if(colNnzVec)
      assert(mStorageDynamic->n_columns() == colNnzVec->length());

   mStorageDynamic->sort();
   mStorage = mStorageDynamic->get_compressed_static_storage(rowNnzVecSimple.elements(),
      (colNnzVecSimple == nullptr) ? nullptr : colNnzVecSimple->elements());
}

void SparseMatrix::fromGetRowsBlock(const int* rowIndices, int nRows, int arrayLineSize, int arrayLineOffset,
   double* rowsArrayDense,
   int* rowSparsity) const {

   mStorage->fromGetRowsBlock(rowIndices, nRows, arrayLineSize, arrayLineOffset, rowsArrayDense, rowSparsity);
}

void SparseMatrix::fromGetRowsBlock(int row_start, int n_rows, int array_line_size, int array_line_offset,
   double* rows_array_dense,
   int* row_sparsity) const {
   assert(0 <= row_start && 0 <= n_rows && 0 <= array_line_size && 0 <= array_line_offset);
   mStorage->fromGetRowsBlock(rows_array_dense, row_start, n_rows, array_line_size, array_line_offset, row_sparsity);
}

void SparseMatrix::deleteEmptyRows(int*& orgIndex) {
   mStorage->deleteEmptyRows(orgIndex);

   if (m_Mt)
      this->updateTransposed();
}

void SparseMatrix::fromGetColsBlock(const int* colIndices, int nCols, int arrayLineSize, int arrayLineOffset,
   double* colsArrayDense,
   int* rowSparsity) const {
   if (!m_Mt)
      initTransposed();

   m_Mt->getStorage().fromGetRowsBlock(colIndices, nCols, arrayLineSize, arrayLineOffset, colsArrayDense,
      rowSparsity);
}

void SparseMatrix::fromGetColsBlock(int col_start, int n_cols, int array_line_size, int array_line_offset,
   double* cols_array_dense,
   int* row_sparsity) const {
   if (!m_Mt)
      initTransposed();

   m_Mt->getStorage().fromGetRowsBlock(cols_array_dense, col_start, n_cols, array_line_size, array_line_offset,
      row_sparsity);
}

bool SparseMatrix::hasTransposed() const {
   return (m_Mt != nullptr);
}

void SparseMatrix::freeDynamicStorage() {
   mStorageDynamic = nullptr;
}

void SparseMatrix::updateTransposed() const {
   deleteTransposed();
   initTransposed(this->hasDynamicStorage());
}

void SparseMatrix::deleteTransposed() const {
   if (!hasTransposed())
      return;

   if (hasDynamicStorage()) {
      assert(getStorageDynamicTransposedPtr() != nullptr);
      mStorageDynamic->unlink_transposed(*getStorageDynamicTransposedPtr());
   }

   m_Mt = nullptr;
}

void SparseMatrix::getLinkVarsNnz(std::vector<int>& vec) const {
   mStorage->getLinkVarsNnz(vec);
}

void SparseMatrix::updateNonEmptyRowsCount(std::vector<int>& rowcount) const {
   const int m = mStorage->m;
   const int* const rowStart = mStorage->krowM;

   assert(unsigned(m) == rowcount.size());

   for (int i = 0; i < m; i++)
      if (rowStart[i] != rowStart[i + 1])
         rowcount[i]++;
}

void SparseMatrix::updateNonEmptyRowsCountNew(int block_id, std::vector<int>& n_blocks_per_row,
   std::vector<int>& row_start_block,
   std::vector<int>& row_end_block) const {
   const int m = mStorage->m;
   const int* const rowStart = mStorage->krowM;

   assert(block_id >= 0 && m >= 0);
   assert(unsigned(m) == n_blocks_per_row.size());
   assert(n_blocks_per_row.size() == row_start_block.size() && n_blocks_per_row.size() == row_end_block.size());

   for (int i = 0; i < m; i++)
      if (rowStart[i] != rowStart[i + 1]) {
         row_start_block[i] = std::min(row_start_block[i], block_id);
         row_end_block[i] = std::max(row_end_block[i], block_id);

         n_blocks_per_row[i]++;
      }
}

void SparseMatrix::updateNonEmptyRowsCount(int block_id, std::vector<int>& n_blocks_per_row,
   std::vector<int>& row_start_block,
   std::vector<int>& row_end_block) const {
   const int m = mStorage->m;
   const int* const rowStart = mStorage->krowM;

   assert(block_id >= 0 && m >= 0);
   assert(unsigned(m) == n_blocks_per_row.size());
   assert(n_blocks_per_row.size() == row_start_block.size() && n_blocks_per_row.size() == row_end_block.size());

   for (int i = 0; i < m; i++)
      if (rowStart[i] != rowStart[i + 1]) {
         if (row_start_block[i] < 0)
            row_start_block[i] = block_id;
         else
            row_end_block[i] = block_id;

         n_blocks_per_row[i]++;
      }
}

SparseMatrix& SparseMatrix::getTranspose() {
   if (!m_Mt) {
      initTransposed();
   }

   return *m_Mt;
}

const SparseMatrix& SparseMatrix::getTranspose() const {
   if (!m_Mt) {
      initTransposed();
   }

   return *m_Mt;
}

void SparseMatrix::permuteRows(const std::vector<unsigned int>& permvec) {
   mStorage->permuteRows(permvec);

   if (m_Mt)
      m_Mt->mStorage->permuteCols(permvec);
}

void SparseMatrix::permuteCols(const std::vector<unsigned int>& permvec) {
   mStorage->permuteCols(permvec);

   if (m_Mt)
      m_Mt->mStorage->permuteRows(permvec);
}

void SparseMatrix::clear_matrix() {
   assert(hasDynamicStorage());

   mStorageDynamic->clear_matrix();
}

/** Append alpha times a new row to the matrix. If nnz == 0, appends an empty row. If nnz > 0, val != nullptr and idx != nullptr is required. Returns
 * the index of the appended row. */
int SparseMatrix::append_row(const double* val, const int* idx, int nnz, double alpha) {
   assert(hasDynamicStorage());
   return mStorageDynamic->append_row(val, idx, nnz, alpha);
}

/** Append a new column to the matrix. If nnz == 0, appends an empty column. If nnz > 0, val != nullptr and idx != nullptr is required. Returns the
 * index of the appended row. */
int SparseMatrix::append_column(const double* val, const int* idx, int nnz) {
   assert(hasDynamicStorage());
   return mStorageDynamic->append_column(val, idx, nnz);
}

/** Append row from matrix to this matrix. */
int SparseMatrix::append_row(const SparseMatrix& matrix_row, int row) {
   assert(hasDynamicStorage());
   assert(matrix_row.hasDynamicStorage());

   return mStorageDynamic->append_row(matrix_row.getStorageDynamic(), row);
}

void SparseMatrix::append_matrix_rows(const SparseMatrix& other) {
   assert(hasDynamicStorage());
   assert(other.hasDynamicStorage());

   mStorageDynamic->append_rows(other.getStorageDynamic());
}

void SparseMatrix::append_empty_rows(int n_rows) {
   assert(hasDynamicStorage());

   for (int i_row = 0; i_row < n_rows; ++i_row)
      mStorageDynamic->append_row(nullptr, nullptr, 0);
}

void SparseMatrix::append_empty_columns(int n_columns) {
   assert(!hasTransposed());

   if (hasDynamicStorage()) {
      mStorageDynamic->append_empty_columns(n_columns);
   } else {
      mStorage->n += n_columns;
   }
}

/** Remove the last n_cols from this storage. Only clears the columns if the transposed storage is initialized. */
void SparseMatrix::remove_columns_from_back(int n_cols) {
   assert(hasDynamicStorage());

   mStorageDynamic->remove_columns_from_back(n_cols);
}

void SparseMatrix::append_diagonal_matrix_columns(const std::vector<double>& diagonal) {
   assert(hasDynamicStorage());

   mStorageDynamic->append_diagonal_matrix_columns(diagonal);
}

void SparseMatrix::axpyWithRowAt(double alpha, DenseVector<double>& y, int row) const {
   assert(hasDynamicStorage());

   mStorageDynamic->axpby(alpha, row, 1.0, y.elements(), y.length());
}

void SparseMatrix::axpyWithRowAtPosNeg(double alpha, DenseVector<double>& y_pos, DenseVector<double>& y_neg,
   int row) const {
   assert(hasDynamicStorage());
   assert(y_pos.length() == y_neg.length());

   mStorageDynamic->axpby_pos_neg(alpha, row, 1.0, y_pos.elements(), y_neg.elements(), y_pos.length());
}

/** For the row a and each non-zero entry i, compute the maximum of the conditional ratio
 *   ratio_i = {vec_pos_i / |a_i|    a_i > 0
 *             {vec_neg_i / |a_i|    a_i < 0
 */
double SparseMatrix::max_row_ratio(int row, const DenseVector<double>& vec_pos, const DenseVector<double>& vec_neg) const {
   /* This method is only used by the row_storage of postsolve, so no sparseStorage implementation exists and we require a dynamic storage. */
   assert(hasDynamicStorage());
   assert(vec_pos.length() == vec_neg.length());
   assert(mStorageDynamic->n_columns() == vec_neg.length());

   return mStorageDynamic->max_row_ratio(row, vec_pos.elements(), vec_neg.elements());
}

double SparseMatrix::localRowTimesVec(const DenseVector<double>& vec, int row) const {
   assert(hasDynamicStorage());

   return mStorageDynamic->dot(vec.elements(), vec.length(), row);
}

/** Remove all non-zeros for a given row. Does not change the size of the matrix. */
void SparseMatrix::clear_row(int row) {
   assert(hasDynamicStorage());

   mStorageDynamic->clear_row(row);
}

/** Remove all non-zeros for a given column. Does not change the size of the matrix. */
void SparseMatrix::clear_column(int col) {
   assert(hasDynamicStorage());
   assert(hasTransposed());

   getStorageDynamicTransposedPtr()->clear_row(col);
}

void SparseMatrix::removeEntryAtRowCol(int row, int col) {
   assert(hasDynamicStorage());

   mStorageDynamic->remove_entry_at_row_col(row, col);
}

void SparseMatrix::removeEntryAtRowColIndex(int row, int64_t col_index) {
   assert(hasDynamicStorage());

   mStorageDynamic->remove_entry_at_pos(row, col_index);
}

void SparseMatrix::addColToRow(double coeff, int col, int row) {
   assert(hasDynamicStorage());

   mStorageDynamic->add_coef(coeff, row, col);
}

/** Change the entry of irow at postion pos to coef_new. */
void SparseMatrix::change_coef(double coef_new, int irow, int64_t pos) {
   assert(hasDynamicStorage());

   mStorageDynamic->change_coef(coef_new, irow, pos);
}

std::unique_ptr<SparseMatrix> SparseMatrix::shaveLeft(int n_cols) {
   assert(!hasDynamicStorage());
   assert(n_cols <= mStorage->n);

   std::unique_ptr<SparseStorage> border = mStorage->shaveLeft(n_cols);

   if (n_cols != 0 && m_Mt) {
      m_Mt = nullptr;
      this->initTransposed(false);
   }

   return std::make_unique<SparseMatrix>(std::move(border));
}

std::unique_ptr<GeneralMatrix> SparseMatrix::shaveBottom(int n_rows) {
   assert(!hasDynamicStorage());
   assert(n_rows <= mStorage->m);

   std::unique_ptr<SparseStorage> border = mStorage->shaveBottom(n_rows);

   if (n_rows != 0 && m_Mt) {
      m_Mt = nullptr;
      this->initTransposed(false);
   }

   return std::make_unique<SparseMatrix>(std::move(border));
}

void SparseMatrix::dropNEmptyRowsBottom(int n_rows) {
   assert(!hasDynamicStorage());
   assert(n_rows <= mStorage->m);

   mStorage->dropNEmptyRowsBottom(n_rows);

   if (n_rows != 0 && m_Mt) {
      m_Mt = nullptr;
      this->initTransposed(false);
   }
}

void SparseMatrix::dropNEmptyRowsTop(int n_rows) {
   assert(!hasDynamicStorage());
   assert(n_rows <= mStorage->m);

   mStorage->dropNEmptyRowsTop(n_rows);

   if (n_rows != 0 && m_Mt) {
      m_Mt = nullptr;
      this->initTransposed(false);
   }
}

void SparseMatrix::write_row_lp_format(std::ostream& out, int i_row, int block_idx) const
{
   assert(!hasDynamicStorage());
   assert(0 <= i_row && i_row < mStorage->m);

   int i_row_beg = mStorage->krowM[i_row];
   int i_row_end = mStorage->krowM[i_row + 1];

   /* write out the row */
   for (int inz = i_row_beg; inz < i_row_end; ++inz)
   {
      int j_col = mStorage->jcolM[inz];
      double coef = mStorage->M[inz];

      out << " " << std::showpos << coef << std::noshowpos << " x_" << block_idx << "_" << j_col;
   }
}
