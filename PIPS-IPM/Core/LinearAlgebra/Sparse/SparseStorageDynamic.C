/* SparseStorageDynamic
 *
 * Basic structure:
 *
 * A SparseStorageDynamic is designed to be an easily modifiable matrix. Its design bases on the classic CSR matrix. Instead of a classic row pointer
 * array, the SparseStorageDynamic holds an array of m_rows ROWPTRS {start, end} marking the range of each row [start, end) in the val and idx arrays.
 * This gives the freedom to
 *
 *  1) leave sparse entries between the rows:
 *     Each storage is initialized with n_spare entires between each pair of tightly packed rows. A fresh SparseStorageDynamic with n_spare = 2:
 *
 *       val = [row1_val, 0.0, 0.0, row2_val, 0.0, 0.0, row3_val, 0.0, 0.0, ..]
 *       idx = [row1_idx,  -1,  -1, row2_idx,  -1,  -1, row3_idx,  -1,  -1, ..]
 *              ^          ^        ^          ^        ^          ^
 *              |          |        |          |        |          |
 *   row_ptr = [a1,       a2,      a3,        a4,      a5,        a6,       ..]
 *
 *  2) move rows out of order:
 *     When extending rows by new entries, first, the storage tires to use adjacent entries around the row that are currently not occupied. These are
 *     identified by -1 entries in the idx array. If there is no more space around a row, before reallocating the storage or compressing it to its
 *     original spare structure, we attempt to move the row to the back of the storage.
 *
 *     Given a somewhat tight storage with 3 rows, n_spare = 2, and only idx array and row_ptr array displayed, like
 *
 *       idx = [row1_idx -1, row2_idx, row3_idx,  -1,  -1, ..]
 *              ^         ^  ^         ^          ^
 *              |         |  |       / |          |
 *   row_ptr = [a1,      a2, a3,    a4,a5,       a6]
 *
 *     we can add one entry b to the front of row2, as there is an empty entry there:
 *
 *       idx = [row1_idx, b, row2_idx, row3_idx,  -1,  -1, ..]
 *              ^         ^            ^          ^
 *              |       / |          / |          |
 *   row_ptr = [a1,    a2,a2,       a4,a5,       a6]
 *
 *     the new range of row2 is [a3', a4)
 *     if we now attempt to add another entry c and if there is enough space left at the back of the idx array (which we assume here), we get
 *
 *       idx = [row1_idx, -1, -1, -1, ......, -1, row3_idx,  -1,  -1, row2_idx', c, -1, -1, ..]
 *              ^         ^                       ^          ^        ^             ^
 *              |         |                       |          |        |             |
 *   row_ptr = [a1,      a2, a6+2, a6+2+a4-a3+2   a5,      a6]        |             |
 *                             |_________|____________________________|             |
 *                                       |__________________________________________|
 *
 *  Should there not be enough space at the back of the matrix, we have two options: compress the matrix and rebuild its original spare structure or
 * extend idx/val arrays at the back. We only do one of the two.
 *
 * Transposed storage:
 *
 * The SparseStorageDynamic optionally allows for allocating and linking a transposed matrix. This can be handy especially when modifying columns of
 * the storage. If a transposed is initialized via get_transposed(bool link_transposed) with link_transposed is set to true, each of the 2 storages
 * allocates a map mapping the position of each of its non-zeros to the respective position in the transposed matrix.
 *
 * After allocating a linked transposed storage, all modification operations require the user to supply the transposed with the modified matrix and
 * both matrices plus their maps will be kept up-to-date.
 *
 * One can 'un-link' the two storages by calling unlink_transposed(SparseStorageDynamic& transposed), which de-allocates the maps in each storage.
 *
 * Sorted rows:
 *
 * The SparseStorageDynamic keeps track of whether or not its rows are sorted. After creation, the SparseStorageDynamic marks all currently sorted
 * rows as sorted. When modifying the matrix, it will mark rows as unsorted, if the modification breaks the sorting. It never marks rows as sorted
 * again after modifications (as this is more complicated and expensive to track). The only way to have a row get marked sorted again is calling
 * sort(int irow), or sort() for the whole storage.
 *
 * Calling sort(int irow) will either sort the row, if the storage has it marked as unsorted, or leave it untouched.
 */

// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "SparseStorageDynamic.h"

#include "DenseVector.hpp"
#include "pipsdef.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iomanip>
#include <limits>
#include <numeric>
#include <vector>

/** Initialize empty sparse storage dynamic. */
SparseStorageDynamic::SparseStorageDynamic(int m_rows_, int n_cols_, int64_t len_, int n_spare_)
    : m_rows(m_rows_), m_rows_max(m_rows), n_cols(n_cols_), len_max(len_), len_used(0), first_free_nz(0), n_spare(n_spare_), n_realloc(0),
      n_rebuild(0), row_ptr(m_rows, {0, 0}), idx(len_max, -1), val(len_max, 0.0), sorted(m_rows, true), linked_transposed{nullptr} {
   assert(m_rows >= 0 && n_cols >= 0 && len_max >= 0 && n_spare >= 0);
}

/** Initialize a sparse storage dynamic from SparseStorage; leave n_spare empty non-zeros between the vectors; skips zero entries */
SparseStorageDynamic::SparseStorageDynamic(const SparseStorage& storage, int n_spare)
    : m_rows(storage.m), m_rows_max(m_rows), n_cols(storage.n), len_max(storage.len + storage.m * n_spare), len_used(0), n_spare(n_spare),
      n_realloc(0), n_rebuild(0), row_ptr(m_rows), idx(len_max), val(len_max), sorted(m_rows), linked_transposed{nullptr} {
   assert(m_rows >= 0 && n_cols >= 0 && n_spare >= 0);

   map.reserve(len_max);

   const int* const orig_row_ptr = storage.krowM;
   const int* const orig_idx = storage.jcolM;
   const double* const orig_val = storage.M;

   /* Iterate storage, check for each row whether it is sorted and remove entries == 0.0. */
   int64_t pos = 0;
#ifndef NDEBUG
   int64_t zero_entries = 0;
#endif
   for (int irow = 0; irow < m_rows; ++irow) {
      const int orig_row_start = orig_row_ptr[irow];
      const int orig_row_end = orig_row_ptr[irow + 1];
      bool row_is_sorted = true;

      row_ptr[irow].start = pos;

      for (int64_t inz = orig_row_start; inz < orig_row_end; ++inz) {

         if (PIPSisZero(orig_val[inz])) {
#ifndef NDEBUG
            ++zero_entries;
#endif
            continue;
         }

         val[pos] = orig_val[inz];
         idx[pos] = orig_idx[inz];
         assert(orig_idx[inz] < n_cols);

         /* Spare entries have -1 as their idx value, so this check works. */
         if (pos > 0)
            row_is_sorted = row_is_sorted && (idx[pos - 1] < idx[pos]);

         ++len_used;
         ++pos;
      }

      row_ptr[irow].end = pos;
      sorted[irow] = row_is_sorted;

      for (int inz = 0; inz < n_spare; ++inz) {
         val[pos] = 0.0;
         idx[pos] = -1;
         ++pos;
      }
      assert(pos <= len_max);
   }

   /* Setup remaining entries. */
   std::fill(val.begin() + pos, val.end(), 0.0);
   std::fill(idx.begin() + pos, idx.end(), -1);

   assert(pos + zero_entries == len_max);

   /* Currently, the last row is actually at the back of the matrix. */
   if (m_rows > 0)
      first_free_nz = row_ptr[m_rows - 1].end + n_spare;
   else
      first_free_nz = 0;
}

/** Copy initialized a sparse storage. Does not copy the map! */
SparseStorageDynamic::SparseStorageDynamic(const SparseStorageDynamic& other)
    : m_rows(other.m_rows), m_rows_max(other.m_rows_max), n_cols(other.n_cols), len_max(other.len_max), len_used(other.len_used),
      first_free_nz(other.first_free_nz), n_spare(other.n_spare), n_realloc(0), n_rebuild(0), row_ptr(other.row_ptr), idx(other.idx), val(other.val),
      sorted(other.sorted), linked_transposed{nullptr} {
}

/** Copy the given sparse storage dynamic and its transposed. */
std::pair<std::unique_ptr<SparseStorageDynamic>, std::unique_ptr<SparseStorageDynamic>> SparseStorageDynamic::copy_initialize_transposed() const {

   std::unique_ptr<SparseStorageDynamic> storage_copy = std::make_unique<SparseStorageDynamic>(*this);
   std::unique_ptr<SparseStorageDynamic> storage_transposed_copy = nullptr;

   if (this->linked_transposed != nullptr) {
      /* Copy the transposed storage and both maps. */
      storage_transposed_copy = std::make_unique<SparseStorageDynamic>(*this->linked_transposed);

      storage_copy->map = this->map;
      storage_transposed_copy->map = this->linked_transposed->map;

      /* Link the two storages. */
      storage_copy->linked_transposed = storage_transposed_copy.get();
      storage_transposed_copy->linked_transposed = storage_copy.get();
   }

   return {std::move(storage_copy), std::move(storage_transposed_copy)};
}

/** Return the transposed storage dynamic of the current matrix. If link_transposed == true, the internal mappings 'map' will be initialized for
 * both storages mapping non-zeros this <-> non-zeros transposed. Each matrix will get a pointer to its linked, transposed storage. For storages
 * with linked transposed matrices, all modifications are always applied to the matrix and its transposed. */
std::unique_ptr<SparseStorageDynamic> SparseStorageDynamic::get_transposed(bool link_transposed) {
   assert_if_then(link_transposed, map.empty() && linked_transposed == nullptr);

   /** Initialize the transposed matrix. */
   auto transposed = std::make_unique<SparseStorageDynamic>(n_cols, m_rows, len_used + n_cols * n_spare, n_spare);

   /* Count the number of entries per column in row_ptr[jcol].end. */
   for (int irow = 0; irow < m_rows; ++irow) {
      const int64_t start = row_ptr[irow].start;
      const int64_t end = row_ptr[irow].end;

      for (int64_t inz = start; inz < end; ++inz) {
         const int jcol = idx[inz];
         transposed->row_ptr[jcol].end++;
      }
   }

   /* Correctly initialize the row_ptr array of transposed. We set both, row_ptr[jcol].start/end to the beginning of the-be-added column. */
   if (n_cols > 0)
      transposed->row_ptr[0].start = 0;

   for (int jcol = 1; jcol < n_cols; ++jcol) {
      /* The next row begins after the old one plus spare entries. */
      transposed->row_ptr[jcol].start = transposed->row_ptr[jcol - 1].start + transposed->row_ptr[jcol - 1].end + n_spare;
      assert(transposed->row_ptr[jcol].start < transposed->len_max);

      /* Reset the columns non-zero count. */
      transposed->row_ptr[jcol - 1].end = transposed->row_ptr[jcol - 1].start;
   }

   if (n_cols > 0) {
      /* Reset the last column non-zero count and set the sentinel value. */
      transposed->first_free_nz = transposed->row_ptr[n_cols - 1].start + transposed->row_ptr[n_cols - 1].end + n_spare;
      transposed->row_ptr[n_cols - 1].end = transposed->row_ptr[n_cols - 1].start;
   }
   else
      transposed->first_free_nz = 0;

   /* Fill the transposed matrix and, if link_transposed == true, setup the two mappings and the transposed pointers. */
   if (link_transposed) {
      map.insert(map.end(), len_max, -1);
      transposed->map.insert(transposed->map.end(), transposed->len_max, -1);

      this->linked_transposed = transposed.get();
      transposed->linked_transposed = this;
   }

   for (int irow = 0; irow < m_rows; ++irow) {
      const int64_t start = row_ptr[irow].start;
      const int64_t end = row_ptr[irow].end;

      for (int64_t inz = start; inz < end; ++inz) {
         const int jcol = idx[inz];
         const double coef = val[inz];

         auto& tp_col_ptr = transposed->row_ptr[jcol];

         assert_if_then_else(jcol < n_cols - 1, tp_col_ptr.end + n_spare < transposed->row_ptr[jcol + 1].start,
               tp_col_ptr.end + n_spare < transposed->first_free_nz);

         const int64_t insert_pos = tp_col_ptr.end;

         transposed->val[insert_pos] = coef;
         transposed->idx[insert_pos] = irow;
         ++transposed->len_used;

         /* The column is sorted if it was sorted and either this is the first element added or the added element is larger than the last one. */
         transposed->sorted[jcol] = transposed->sorted[jcol] && (tp_col_ptr.start == tp_col_ptr.end || transposed->idx[insert_pos - 1] < irow);

         if (link_transposed) {
            map[inz] = insert_pos;
            transposed->map[insert_pos] = inz;
         }

         ++tp_col_ptr.end;
      }
   }

   transposed->assert_correct();

   return transposed;
}

/** Initialize map of this and transposed and link the two matrices. After linking the matrices, calling any function that modifies one of the two
 * matrices, will modify both matrices. */
void SparseStorageDynamic::link_transposed(SparseStorageDynamic& transposed) {
   assert(false);
}

/** Empties the internal map to the transposed matrix. From here on, this can be modified without supplying a transposed matrix. */
void SparseStorageDynamic::unlink_transposed(SparseStorageDynamic& transposed) {
   map.clear();
   transposed.map.clear();

   this->linked_transposed = nullptr;
   transposed.linked_transposed = nullptr;
}

/** Make sure that at least n elements can be added to irow.
 *
 * @note: it is not allowed to ensure space for multiple rows one after the other as a later ensure_space call might use empty space used by an
 * earlier call (since it was not filled in the meantime).
 * @note: this is the only method that can extend the matrix non-zeros/trigger a rebuild.
 *
 * Given a row, we check before and after the row whether there is enough space to add n_elem_needed to it. If not, the row is moved to the back of
 * the storage (the storage might be extended/rebuilt). See comment at the top of this file.
 */
void SparseStorageDynamic::ensure_space(int irow, int n_elem_needed) {
   assert(0 <= irow && irow < m_rows);
   assert(0 <= n_elem_needed);

   if (n_elem_needed <= 0)
      return;

   /* Count empty elements before and after the row. Empty elements are marked by -1 in the index array. */
   int n_after = 0;
   int n_before = 0;

   /* After the row. */
   for (int64_t inz = row_ptr[irow].end; inz < len_max && idx[inz] == -1 && n_after < n_elem_needed; ++inz)
      ++n_after;

   /* In front of the row. */
   for (int64_t inz = row_ptr[irow].start - 1; inz >= 0 && idx[inz] == -1 && n_before + n_after < n_elem_needed; --inz)
      ++n_before;

   /* If the empty elements before and after this row suffices to add n_elem_needed, return. */
   if (n_before + n_after >= n_elem_needed) {
      /* If we are reserving space at the end of the matrix, update first_free_nz. */
      if (first_free_nz < row_ptr[irow].end + n_after)
         first_free_nz = row_ptr[irow].end + n_after;
      return;
   }

   /* The more complicated case - we did not find enough space around our current row. First, try to move the row to the end of the storage. */
   const int64_t row_len = row_ptr[irow].end - row_ptr[irow].start;

   /* If the row cannot be moved to the end of the matrix due to insufficient space, we need to make some space. */
   if (len_max - first_free_nz < row_len + n_elem_needed) {
      /* If the SparseStorageDynamic is quite empty, we compress it. Else, we extend it at the back. Only compress if
       * we end up with > compress_ratio * len_max non-zeros at the back. */
      if (len_max - len_used - m_rows * n_spare - n_elem_needed > compress_ratio * len_max) {
         if (linked_transposed != nullptr)
            rebuild_spare_structure_using_transposed();
         else
            rebuild_spare_structure();
      }
      else {
         /* Expand matrix by 60%; add at least space for the extended row at the back. */
         int64_t len_added = std::max(std::max((int64_t)(1.6 * len_max), len_max + row_len + n_elem_needed + n_spare), (int64_t)1000) - len_max;
         assert(len_added > 0);

         idx.insert(idx.end(), len_added, -1);
         val.insert(val.end(), len_added, 0.0);
         if (linked_transposed != nullptr)
            map.insert(map.end(), len_added, -1);

         ++n_realloc;
         len_max += len_added;
      }
   }

   assert(len_max - first_free_nz >= row_len + n_elem_needed);

   /* Move row to the back. */

   /* First, move all entries of the row. */
   for (int64_t inz_row = row_ptr[irow].start; inz_row < row_ptr[irow].end; ++inz_row) {
      const int64_t pos_new = first_free_nz + (inz_row - row_ptr[irow].start);

      assert(idx[pos_new] == -1);
      assert(val[pos_new] == 0.0);

      idx[pos_new] = idx[inz_row];
      idx[inz_row] = -1;
      val[pos_new] = val[inz_row];
      val[inz_row] = 0.0;

      if (linked_transposed != nullptr) {
         assert(map[pos_new] == -1);
         map[pos_new] = map[inz_row];
         map[inz_row] = -1;

         linked_transposed->map[map[pos_new]] = pos_new;
      }
   }

   /* Update the row pointers. */
   row_ptr[irow].start = first_free_nz;
   row_ptr[irow].end = first_free_nz + row_len;

   first_free_nz = std::min(row_ptr[irow].end + n_elem_needed + n_spare, len_max);
   assert(first_free_nz >= row_ptr[irow].end + n_elem_needed);

   assert_correct();
}

/** Initialize a static sparse storage from this storage; the vectors row_nnz and col_nnz are used for padding the created storage with empty
 * rows/cols. The newly created storage will keep all rows/columns where row_nnz/col_nnz > 0.
 *
 * For each non-empty row in this storage, row_nnz must be > 0.
 * For each non-empty column in this storage, col_nnz > 0.
 */
std::unique_ptr<SparseStorage> SparseStorageDynamic::get_compressed_static_storage(const int* row_nnz, const int* col_nnz) const {
   int m_rows_static = 0;
   int n_cols_static = 0;
   int64_t nnz_static = len_used;

   assert_if_then(row_nnz == nullptr, m_rows == 0);
   assert_if_then(col_nnz == nullptr, n_cols == 0);

   /* Count rows of static storage. */
   for (int irow = 0; irow < m_rows; ++irow) {
      assert(row_ptr[irow].end - row_ptr[irow].start <= row_nnz[irow]);

      if (row_nnz[irow] > 0)
         ++m_rows_static;
   }

   /* Count columns of static storage and initialize col_map. */
   std::vector<int> col_map(n_cols, -1);
   for (int jcol = 0; jcol < n_cols; ++jcol) {

      if (col_nnz[jcol] > 0) {
         col_map[jcol] = n_cols_static;
         ++n_cols_static;
      }
   }

   /** Allocate the new SparseStorage. */
   auto static_storage = std::make_unique<SparseStorage>(m_rows_static, n_cols_static, nnz_static);

   int* row_ptr_static = static_storage->krowM;
   int* idx_static = static_storage->jcolM;
   double* val_static = static_storage->M;
   nnz_static = 0;

   /** Fill the storage. */
   row_ptr_static[0] = 0;
   m_rows_static = 0;
   for (int irow = 0; irow < m_rows; ++irow) {

      if (row_nnz[irow] <= 0)
         continue;

      const int64_t start = row_ptr[irow].start;
      const int64_t end = row_ptr[irow].end;

      for (int64_t inz = start; inz < end; ++inz) {
         const int jcol = idx[inz];
         const double coef = val[inz];
         const int jcol_static = col_map[jcol];

         assert(jcol_static != -1);

         idx_static[nnz_static] = jcol_static;
         val_static[nnz_static] = coef;
         ++nnz_static;
      }

      row_ptr_static[m_rows_static + 1] = row_ptr_static[m_rows_static] + end - start;
      ++m_rows_static;
   }

   assert(m_rows_static == static_storage->n_rows());
   assert(nnz_static == static_storage->len);

   return static_storage;
}

std::pair<int, int> SparseStorageDynamic::n_rows_columns() const {
   return {m_rows, n_cols};
}

int SparseStorageDynamic::n_rows() const {
   return m_rows;
}

int SparseStorageDynamic::n_columns() const {
   return n_cols;
}

const ROWPTRS* SparseStorageDynamic::getRowPtrs() const {
   return row_ptr.data();
}

ROWPTRS SparseStorageDynamic::getRowPtr(int irow) const {
   assert(0 <= irow && irow < m_rows);
   return row_ptr[irow];
}

int64_t SparseStorageDynamic::get_nnz() const {
   return len_used;
};

int SparseStorageDynamic::get_nnz(int irow) const {
   assert(0 <= irow && irow < m_rows);
   return static_cast<int>(row_ptr[irow].end - row_ptr[irow].start);
}

const int* SparseStorageDynamic::get_idx() const {
   return idx.data();
}

int SparseStorageDynamic::get_idx(int64_t inz) const {
   assert(0 <= inz && inz < len_max);
   assert(idx[inz] != -1);

   return idx[inz];
}

const double* SparseStorageDynamic::get_coef() const {
   return val.data();
}

double SparseStorageDynamic::get_coef(int64_t inz) const {
   assert(0 <= inz && inz < len_max);
   assert(idx[inz] != -1);

   return val[inz];
}

const int64_t* SparseStorageDynamic::get_map() const {
   assert_if_then(len_max > 0, !map.empty());
   return map.data();
}

int64_t SparseStorageDynamic::get_map(int64_t inz) const {
   assert(0 <= inz && inz < len_max);
   assert(map[inz] != -1);

   return map[inz];
}

/** Linearly searches for jcol in the row irow. Returns jcol's position in the idx/val arrays. If jcol was not found, returns -1. */
int64_t SparseStorageDynamic::find_col_pos_in_row(int irow, int jcol) const {
   const int64_t row_start = row_ptr[irow].start;
   const int64_t row_end = row_ptr[irow].end;

   const auto pos = std::find(idx.begin() + row_start, idx.begin() + row_end, jcol);

   if (pos == idx.begin() + row_end)
      return -1;
   else
      return std::distance(idx.begin(), pos);
}

void SparseStorageDynamic::set_coef(int64_t inz, double value) {
   assert(0 <= inz && inz < len_max);
   assert(idx[inz] != -1);

   val[inz] = value;
}

/** Remove the entry at pos in irow. */
void SparseStorageDynamic::remove_entry_at_pos(int irow, int64_t pos) {
   assert(0 <= irow && irow < m_rows);
   assert(row_ptr[irow].start <= pos && pos < row_ptr[irow].end);

   /* First, if we have a transposed matrix, remove the entry form the transposed and update our map. */
   if (linked_transposed != nullptr) {
      int64_t pos_tp = map[pos];
      int col = idx[pos];

      assert(linked_transposed->idx[pos_tp] == irow);
      assert(linked_transposed->val[pos_tp] == val[pos]);

      linked_transposed->remove_entry_at_pos_update_transposed_map(col, pos_tp);
   }

   int64_t row_last = row_ptr[irow].end - 1;

   /* Swap the last and the to-be-deleted entry. */
   if (pos != row_last) {
      /* We moved the element at pos. Update the transposed mapping. */
      if (linked_transposed != nullptr) {
         map[pos] = map[row_last];
         linked_transposed->map[map[pos]] = pos;
      }

      idx[pos] = idx[row_last];
      val[pos] = val[row_last];

      /* The row only stays sorted if the last element was swapped with the second last. */
      sorted[irow] = sorted[irow] && (pos == row_last - 1);
   }

   row_ptr[irow].end -= 1;
   --len_used;

   idx[row_last] = -1;
   val[row_last] = 0.0;

   if (linked_transposed != nullptr)
      map[row_last] = -1;

   assert_correct();
}

/** Remove the entry col in row. Throws an assert if the entry (irow, jcol) is zero. */
void SparseStorageDynamic::remove_entry_at_row_col(int irow, int jcol) {
   assert(0 <= irow && irow < m_rows);
   assert(0 <= jcol && jcol < n_cols);

   const int64_t pos = find_col_pos_in_row(irow, jcol);
   assert(pos != -1);

   remove_entry_at_pos(irow, pos);
   /* remove_entry_at_pos calls assert_correct in the end */
}

/** Add a new entry (irow, jcol) with coefficient coef to the storage. The entry must have been 0.0 before! */
void SparseStorageDynamic::add_coef(double coef, int irow, int jcol) {
   assert(0 <= irow && irow < m_rows);
   assert(0 <= jcol && jcol < n_cols);

   /* Col is not already part of row! */
   assert(std::find(idx.begin() + row_ptr[irow].start, idx.begin() + row_ptr[irow].end, jcol) == idx.begin() + row_ptr[irow].end);

   ensure_space(irow, 1);
   if (linked_transposed != nullptr)
      linked_transposed->ensure_space(jcol, 1);

   /* Get start and end after ensuring space! */
   const int64_t start = row_ptr[irow].start;
   const int64_t end = row_ptr[irow].end;

   int64_t idx_insert;

   /* Add element either to the back or the front. We ensured space, so the free element should exist. */
   if (end < len_max && idx[end] == -1) {
      assert(val[end] == 0.0);
      assert_if_then(!map.empty(), map[end] == -1);

      idx_insert = end;
      row_ptr[irow].end += 1;
      sorted[irow] = (end - start == 0) || (sorted[irow] && idx[idx_insert - 1] < jcol);
   }
   else {
      assert(start > 0);
      assert(idx[start - 1] == -1);
      assert(val[start - 1] == 0.0);
      assert_if_then(!map.empty(), map[start - 1] == -1);

      idx_insert = start - 1;
      row_ptr[irow].start -= 1;
      sorted[irow] = (end - start == 0) || (sorted[irow] && idx[idx_insert + 1] > jcol);
   }

   idx[idx_insert] = jcol;
   val[idx_insert] = coef;
   ++len_used;

   /* Update both maps and the linked_transposed if exists. */
   if (linked_transposed != nullptr) {
      linked_transposed->add_coef_transposed(irow, idx_insert);
   }

   assert(end - start + 1 == row_ptr[irow].end - row_ptr[irow].start);
   assert_correct();
}

/**< Change the entry of irow at postion pos to coef_new. */
void SparseStorageDynamic::change_coef(double coef_new, int irow, int64_t pos) {
   assert(coef_new != 0.0);
   assert(0 <= irow && irow < m_rows);
   assert(row_ptr[irow].start <= pos && pos < row_ptr[irow].end);

   val[pos] = coef_new;
   if (linked_transposed != nullptr)
      linked_transposed->val[map[pos]] = coef_new;

   assert_correct();
}

/** Replace the element in irow at pos by jcol_new and coef_new. */
void SparseStorageDynamic::replace_entry_at_pos(int irow, int64_t pos, int jcol_new, double coef_new) {
   assert(0 <= irow && irow < m_rows);
   assert(row_ptr[irow].start <= pos && pos < row_ptr[irow].end);
   assert(0 <= jcol_new && jcol_new < n_cols);
   assert(coef_new != 0.0);

   int jcol_old = idx[pos];

   /* If there is no actual update happening, just change the coefficient. */
   if (jcol_old == jcol_new) {
      change_coef(coef_new, irow, pos);
      return;
   }

   /* Ensure sparse before modifying the matrices. */
   if (linked_transposed != nullptr)
      linked_transposed->ensure_space(jcol_new, 1);

   idx[pos] = jcol_new;
   val[pos] = coef_new;

   /* Update the sorted flag. Check left and right element of the updated one. */
   const bool lower_sorted = (pos == row_ptr[irow].start || idx[pos - 1] <= jcol_new);
   const bool upper_sorted = (pos == row_ptr[irow].end - 1 || jcol_new <= idx[pos + 1]);
   sorted[irow] = sorted[irow] && lower_sorted && upper_sorted;

   if (linked_transposed != nullptr) {
      /* First, remove the element from its current vector in the transposed, then add it to the new vector. */
      linked_transposed->remove_entry_at_pos_update_transposed_map(jcol_old, map[pos]);
      linked_transposed->add_coef_transposed(irow, pos);
   }

   assert_correct();
}

/** Delete all non-zeros of irow. */
void SparseStorageDynamic::clear_row(int irow) {
   assert(0 <= irow && irow < m_rows);

   for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
      const int jcol = idx[inz];

      if (linked_transposed != nullptr) {
         const int64_t jcol_pos = map[inz];
         linked_transposed->remove_entry_at_pos_update_transposed_map(jcol, jcol_pos);
         map[inz] = -1;
      }

      idx[inz] = -1;
      val[inz] = 0.0;
      --len_used;
   }

   row_ptr[irow].end = row_ptr[irow].start;

   assert_correct();
}

/** Delete all non-zeros in the matrix */
void SparseStorageDynamic::clear_matrix() {

   std::fill(row_ptr.begin(), row_ptr.end(), ROWPTRS{0, 0});
   std::fill(idx.begin(), idx.end(), -1);
   std::fill(val.begin(), val.end(), 0.0);

   len_used = 0;
   first_free_nz = 0;

   if (linked_transposed != nullptr) {
      std::fill(map.begin(), map.end(), -1);

      std::fill(linked_transposed->row_ptr.begin(), linked_transposed->row_ptr.end(), ROWPTRS{0, 0});
      std::fill(linked_transposed->val.begin(), linked_transposed->val.end(), 0.0);
      std::fill(linked_transposed->idx.begin(), linked_transposed->idx.end(), -1);
      std::fill(linked_transposed->map.begin(), linked_transposed->map.end(), -1);

      linked_transposed->len_used = 0;
      linked_transposed->first_free_nz = 0;
   }

   assert_correct();
}

/** Append alpha times a new row to the matrix. Returns the index of the appended row. */
int SparseStorageDynamic::append_row(const double* val, const int* idx, int nnz, double alpha) {
   assert_if_then(val == nullptr || idx == nullptr, val == nullptr && idx == nullptr && nnz == 0);

   int irow_new = m_rows;

   extend_rows(1);
   ensure_space(irow_new, nnz);

   for (int inz = 0; inz < nnz; ++inz) {
      const int jcol = idx[inz];
      const double coef = val[inz];

      assert(0 <= jcol && jcol < n_cols);
      assert(coef != 0.0);

      add_coef(alpha * coef, irow_new, jcol);
   }

   assert_correct();
   return irow_new;
}

/** Append irow from other to this matrix. */
int SparseStorageDynamic::append_row(const SparseStorageDynamic& other, int irow) {
   assert(0 <= irow && irow < other.m_rows);
   assert(other.n_cols <= n_cols);

   const int64_t start = other.row_ptr[irow].start;
   const int64_t end = other.row_ptr[irow].end;

   return append_row(other.val.data() + start, other.idx.data() + start, static_cast<int>(end - start));
}

/** Append other to this as rows. */
void SparseStorageDynamic::append_rows(const SparseStorageDynamic& other) {
   assert(other.n_cols <= n_cols);

   reserve_rows(other.m_rows);

   for (int irow = 0; irow < other.m_rows; ++irow) {
      append_row(other, irow);
   }

   assert_correct();
}

/** Append a new column to the matrix. Returns the index of the appended column. */
int SparseStorageDynamic::append_column(const double* val, const int* idx, int nnz) {
   assert_if_then(val == nullptr || idx == nullptr, val == nullptr && idx == nullptr && nnz == 0);

   int jcol_new = n_cols;

   if (linked_transposed != nullptr) {
      linked_transposed->append_row(val, idx, nnz);
   }
   else {
      extend_columns(1);

      for (int inz = 0; inz < nnz; ++inz) {
         const int irow = idx[inz];
         const double coef = val[inz];

         assert(0 <= irow && irow < m_rows);
         assert(coef != 0.0);

         add_coef(coef, irow, jcol_new);
      }
   }

   assert_correct();
   return jcol_new;
}

/** Appends n_cols columns. */
void SparseStorageDynamic::append_empty_columns(int n_cols) {
   assert(n_cols >= 0);

   extend_columns(n_cols);
   assert_correct();
}

/** Removes n_cols columns from the back of the storage. If the transposed is not initialized, does not actively clear non-zeros in columns. */
void SparseStorageDynamic::remove_columns_from_back(int n_cols) {

   for (int i = 0; i < n_cols; ++i) {

      if (linked_transposed != nullptr) {
         linked_transposed->clear_row(linked_transposed->m_rows);
         --linked_transposed->m_rows;
      }

      --this->n_cols;
   }
}

/** Append an empty diagonal to this storage A, e.g build
 * [ A 0 ]
 * [ 0 0 ]
 *
 * Requires that A was symmetric before!
 */
void SparseStorageDynamic::append_empty_diagonal(int n_diag) {
   assert(n_diag >= 0);
   assert(m_rows == n_cols);

   this->extend_rows(n_diag);
   this->extend_columns(n_diag);
}

/** Append one dense column to the back of this matrix. */
void SparseStorageDynamic::append_dense_column(const double* val) {
   int jcol_new = n_cols + 1;

   /** Add rows to the transposed matrix, this also updates this->n_cols. */
   if (linked_transposed != nullptr)
      linked_transposed->extend_rows(1);
   else
      this->n_cols += 1;

   for (int irow = 0; irow < m_rows; ++irow) {
      add_coef(val[irow], irow, jcol_new);
   }

   assert_correct();
}

/** Append a diagonal matrix D to this SparseStorageDynamic A, e.g. form [A D].  */
void SparseStorageDynamic::append_diagonal_matrix_columns(const std::vector<double>& diagonal) {
   assert(diagonal.size() == static_cast<size_t>(m_rows));

   const int n_cols_old = n_cols;

   /** Add rows to the transposed matrix, this also updates this->n_cols. */
   if (linked_transposed != nullptr)
      linked_transposed->extend_rows(m_rows);
   else
      this->n_cols += m_rows;

   for (int irow = 0; irow < m_rows; ++irow) {
      int jcol_new = irow + n_cols_old;
      add_coef(diagonal[irow], irow, jcol_new);
   }

   assert_correct();
}

/** Sort irow. */
void SparseStorageDynamic::sort(int irow) {
   assert(0 <= irow && irow < m_rows);

   if (sorted[irow])
      return;

   const int64_t start = row_ptr[irow].start;
   const int64_t end = row_ptr[irow].end;
   const int64_t len = end - start;

   /* Get sort permutation. */
   Permutation permutation(len);
   std::iota(permutation.begin(), permutation.end(), 0);
   std::sort(permutation.begin(), permutation.end(), [&](size_t i, size_t j) { return idx[i + start] < idx[j + start]; });

   /* Apply permutation. */
   permuteArray(permutation, val.data() + start, len);
   permuteArray(permutation, idx.data() + start, len);

   /* Update the map and transposed->map if necessary. */
   if (linked_transposed != nullptr) {
      permuteArray(permutation, map.data() + start, len);
      for (int64_t inz = start; inz < end; ++inz) {
         linked_transposed->map[map[inz]] = inz;
      }
   }

   sorted[irow] = true;
   assert_correct();
}

/** Sort all rows in the storage */
void SparseStorageDynamic::sort() {
   for (int irow = 0; irow < m_rows; ++irow)
      sort(irow);
}

/** Return the max of irow; 0 if irow is empty. */
double SparseStorageDynamic::get_absmax(int irow) {
   assert(0 <= irow && irow < m_rows);

   const auto ptr = row_ptr[irow];

   if (ptr.start == ptr.end)
      return 0.0;

   return std::abs(*std::max_element(
         val.begin() + ptr.start, val.begin() + ptr.end, [](const double& a, const double& b) { return std::abs(a) < std::abs(b); }));
}

/** For each row irow, compute result[irow] = sum_jcol transform(A[irow, col]). */
void SparseStorageDynamic::sum_transform_rows(Vector<double>& result_, const std::function<double(const double&)>& transform) const {
   assert(result_.length() == m_rows);

   auto& result = dynamic_cast<DenseVector<double>&>(result_);

   auto accumulate = [&transform](const double& sum, const double& other) { return sum + transform(other); };

   for (int irow = 0; irow < m_rows; ++irow) {
      result[irow] = std::accumulate(val.begin() + row_ptr[irow].start, val.begin() + row_ptr[irow].end, result[irow], accumulate);
   }
}

/** For each irow add the number of nonzeros of irow to vec[irow]. */
void SparseStorageDynamic::add_row_nnz(int* vec) const {
   add_row_nnz(vec, 0, m_rows);
}

/** For each irow in [begin_rows, end_rows) add the number of nonzeros of irow to vec[irow]. */
void SparseStorageDynamic::add_row_nnz(int* vec, int begin_rows, int end_rows) const {
   assert(0 <= begin_rows && begin_rows <= end_rows && end_rows <= m_rows);

   std::transform(
         row_ptr.begin() + begin_rows, row_ptr.begin() + end_rows, vec, vec, [](ROWPTRS pt, double v) -> double { return v + pt.end - pt.start; });
}

/** Compute dot product of row and the given vector. */
double SparseStorageDynamic::dot(const double* vec, int length, int irow) const {
   assert(0 <= irow && irow < m_rows);
   assert(length == n_cols);
   double res = 0.0;

   if (length == 0)
      return res;

   assert(vec != nullptr);

   for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz)
      res += vec[idx[inz]] * val[inz];

   return res;
}

/** Compute y = alpha irow + beta y */
void SparseStorageDynamic::axpby(double alpha, int irow, double beta, double* y, int length) const {
   assert(0 <= irow && irow < m_rows);
   assert(length == n_cols);

   if (length == 0)
      return;

   assert(y != nullptr);

   for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
      y[idx[inz]] = alpha * val[inz] + beta * y[idx[inz]];
   }
}

/** Compute y_pos - y_neg = alpha irow + beta y, with y_pos, y_neg >= 0. Guarantees that y_pos == 0.0 || y_neg == 0.0. */
void SparseStorageDynamic::axpby_pos_neg(double alpha, int irow, double beta, double* y_pos, double* y_neg, int length) const {
   assert(0 <= irow && irow < m_rows);
   assert(length == n_cols);

   if (length == 0)
      return;

   assert(y_pos != nullptr && y_neg != nullptr);

   for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
      const int jcol = idx[inz];
      const double coef = alpha * val[inz] + beta * (y_pos[jcol] - y_neg[jcol]);

      if (coef > 0.0) {
         y_pos[jcol] = coef;
         y_neg[jcol] = 0.0;
      }
      else {
         y_pos[jcol] = 0.0;
         y_neg[jcol] = -coef;
      }
   }
}

/** Store max entry of each irow and vec[irow] in vec[irow]. If col_scale != nullptr, each entry (irow, jcol) is scaled by col_scale[jcol]. */
void SparseStorageDynamic::getRowMinVec(const double* col_scale, double* vec) const {
   const bool scale = (col_scale != nullptr);

   if (scale) {
      for (int irow = 0; irow < m_rows; ++irow) {
         double minval = vec[irow];
         assert(minval >= 0.0);

         for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
            const double absval = std::abs(val[inz] * col_scale[idx[inz]]);

            if (absval < minval && absval > pips_eps)
               minval = absval;
         }
         vec[irow] = minval;
      }
   }
   else {
      for (int irow = 0; irow < m_rows; ++irow) {
         double minval = vec[irow];
         assert(minval >= 0.0);

         for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
            const double absval = std::abs(val[inz]);

            if (absval < minval && absval > pips_eps)
               minval = absval;
         }
         vec[irow] = minval;
      }
   }
}

/** Store max entry of each irow and vec[irow] in vec[irow]. If col_scale != nullptr, each entry (irow, jcol) is scaled by col_scale[jcol]. */
void SparseStorageDynamic::getRowMaxVec(const double* col_scale, double* vec) const {
   const bool scale = (col_scale != nullptr);

   if (scale) {
      for (int irow = 0; irow < m_rows; ++irow) {
         double maxval = vec[irow];
         assert(maxval >= 0.0);

         for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
            const double absval = std::abs(val[inz] * col_scale[idx[inz]]);

            if (absval > maxval)
               maxval = absval;
         }
         vec[irow] = maxval;
      }
   }
   else {
      for (int irow = 0; irow < m_rows; ++irow) {
         double maxval = vec[irow];
         assert(maxval >= 0.0);

         for (int64_t inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
            const double absval = std::abs(val[inz]);

            if (absval > maxval)
               maxval = absval;
         }
         vec[irow] = maxval;
      }
   }
}

/** Store min or max entry of each irow and vec[irow] in vec[irow]. If col_scale != nullptr, each entry (irow, jcol) is scaled by col_scale[jcol]. */
void SparseStorageDynamic::getRowMinMaxVec(bool getMin, const double* col_scale, double* vec) const {
   if (getMin)
      getRowMinVec(col_scale, vec);
   else
      getRowMaxVec(col_scale, vec);
}

/** Return maximum absolute entry in matrix. Returns 0.0 if matrix is empty. */
double SparseStorageDynamic::inf_norm() const {
   double max = 0.0;

   for (int irow = 0; irow < m_rows; ++irow) {
      for (int inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
         const double coef = val[inz];

         if (std::fabs(coef) > max)
            max = std::fabs(coef);
      }
   }
   return max;
}

/** Return smallest absolute entry greater than tol. Returns -inf() if matrix is empty. */
double SparseStorageDynamic::abminnormNonZero(double tol) const {
   double min = std::numeric_limits<double>::infinity();

   for (int irow = 0; irow < m_rows; ++irow) {
      for (int inz = row_ptr[irow].start; inz < row_ptr[irow].end; ++inz) {
         const double coef = val[inz];

         if (std::fabs(coef) < min && tol < std::fabs(coef))
            min = std::fabs(coef);
      }
   }
   return min;
}

/** For the row a and each non-zero entry i, compute the maximum of the conditional ratio
 *   ratio_i = {vec_pos_i / |a_i|    a_i > 0
 *             {vec_neg_i / |a_i|    a_i < 0
 */
double SparseStorageDynamic::max_row_ratio(int row, const double* vec_pos, const double* vec_neg) const {
   assert(0 <= row && row < m_rows);
   double ratio = 0.0;

   if (n_columns() == 0)
      return ratio;

   assert(vec_pos != nullptr && vec_neg != nullptr);

   /* For each non-zero in the row, compute the ratio of vec_pos/neg / |coef|. */
   for (int inz = row_ptr[row].start; inz < row_ptr[row].end; ++inz) {
      const double coef = val[inz];
      const int jcol = idx[inz];

      if (coef > 0.0)
         ratio = std::max(ratio, vec_pos[jcol] / coef);
      else
         ratio = std::max(ratio, vec_neg[jcol] / (-coef));
   }

   return ratio;
}

/** Add alpha * source_row to target_row.
 *
 * The lookup is of size n_columns() and contains for each column its position in source_row, so getRowPtr(source_row) + lookup[j] gives the column's
 * postion. For columns j not contained in source_row, lookup[j] < 0.
 *
 * The lookup-array is returned the same as it was input to the function. It is being modified temporarily though, so it cannot be const.
 *
 * A custom elimination tolerance can be supplied.
 */
void SparseStorageDynamic::add_row_mult(int source_row, int target_row, double alpha, std::vector<int>& lookup, double elimination_tolerance) {
   assert(source_row != target_row);
   assert(0 <= source_row && source_row < n_rows());
   assert(0 <= target_row && target_row < n_rows());
   assert(static_cast<int>(lookup.size()) >= n_columns());

   auto row_ptr_source = row_ptr[source_row];
   const int64_t beg_target = row_ptr[target_row].start;
   int64_t end_target = row_ptr[target_row].end;

   const auto len_source = row_ptr_source.end - row_ptr_source.start;

   if (len_source == 0)
      return;

   int n_added = 0;

   /* Sum common part. */
   for (int64_t inz_target = beg_target; inz_target < end_target; ++inz_target) {
      int jcol_target = idx[inz_target];

      if (lookup[jcol_target] >= 0) {
         /* If the target row exists in the source column, change it. */
         const int64_t inz_source = row_ptr_source.start + lookup[jcol_target];
         assert(row_ptr_source.start <= inz_source && inz_source < row_ptr_source.end);
         assert(idx[inz_source] == jcol_target);

         const double source_val = val[inz_source];
         const double target_val = val[inz_target];
         const double new_val = source_val * alpha + target_val;

         if (std::fabs(new_val) <= elimination_tolerance) {
            remove_entry_at_pos(target_row, inz_target);
            --inz_target;
            --end_target;
         }
         else
            change_coef(new_val, target_row, inz_target);

         /* Mark the element as processed. */
         ++n_added;
         lookup[jcol_target] = -lookup[jcol_target] - 1;
      }
   }

   /* Now deal with the non-overlapping part. */
   const int n_fill_in = len_source - n_added;

   /* We are done if there is no fill-in. */
   if (n_fill_in == 0) {
      for (int64_t inz_source = row_ptr_source.start; inz_source < row_ptr_source.end; ++inz_source) {
         const int jcol_source = idx[inz_source];
         assert(lookup[jcol_source] < 0);
         lookup[jcol_source] = -lookup[jcol_source] - 1;
      }
      return;
   }

   /* This does not affect lookup, as lookup is relative to the source row's begin and the row gets moved (if at all) as a compact sequence. */
   ensure_space(target_row, n_fill_in);
   /* Update the invalidated source pointer. */
   row_ptr_source = row_ptr[source_row];

   for (int64_t inz_source = row_ptr_source.start; inz_source < row_ptr_source.end; ++inz_source) {
      const int jcol_source = idx[inz_source];

      /* Skip the overlap elements. */
      if (lookup[jcol_source] < 0) {
         lookup[jcol_source] = -lookup[jcol_source] - 1;
         continue;
      }

      const double new_coef = alpha * val[inz_source];

      if (std::fabs(new_coef) < elimination_tolerance)
         continue;

      add_coef(new_coef, target_row, jcol_source);
   }

   /* Assert that the lookup array is still correct. */
#ifndef NDEBUG
   int n_lookup = 0;
   for (int j_col = 0; j_col < n_cols; ++j_col) {
      if (lookup[j_col] < 0)
         continue;

      ++n_lookup;
      assert(idx[row_ptr[source_row].start + lookup[j_col]] == j_col);
   }
   assert(n_lookup == row_ptr[source_row].end - row_ptr[source_row].start);
#endif
   assert_correct();
}

/** Add alpha * source_row to the dense target_row. target_row may be longer than this->n_cols. */
void SparseStorageDynamic::add_row_mult_to_dense(int source_row, double alpha, std::vector<double>& target_row) const {
   assert(0 <= source_row && source_row < m_rows);
   assert(n_cols <= static_cast<int>(target_row.size()));
   assert(alpha != 0.0);

   for (int64_t inz = row_ptr[source_row].start; inz < row_ptr[source_row].end; ++inz) {
      const int target_col = idx[inz];
      const double coef = val[inz];

      target_row[target_col] += coef * alpha;
   }
}

/** Private member functions. */

/** Version without transposed. Allocates a buffer and attempts to rebuild spare structure.  */
void SparseStorageDynamic::rebuild_spare_structure() {
   assert(linked_transposed == nullptr);

   /* When having no transposed given and as the rows are not guaranteed to lie consecutively anywhere, we need to restore the structure by iterating
    * the row_ptr array and reallocating the matrix. */
   assert(len_max - len_used > m_rows * n_spare);

   std::vector<int> idx_new;
   idx_new.reserve(len_max);
   std::vector<double> val_new;
   val_new.reserve(len_max);

   for (auto& row : row_ptr) {
      const int64_t start = row.start;
      const int64_t end = row.end;

      row.start = idx_new.size();

      idx_new.insert(idx_new.end(), idx.begin() + start, idx.begin() + end);
      val_new.insert(val_new.end(), val.begin() + start, val.begin() + end);

      row.end = idx_new.size();

      idx_new.insert(idx_new.end(), n_spare, -1);
      val_new.insert(val_new.end(), n_spare, 0.0);
   }

   first_free_nz = idx_new.size();

   idx_new.insert(idx_new.end(), len_max - first_free_nz, -1);
   val_new.insert(val_new.end(), len_max - first_free_nz, 0.0);

   ++n_rebuild;

   assert_correct();
}

/** Version with transposed initialized. Shifts all rows and attempts to restore the spare structure leaving n_spare after each row. */
void SparseStorageDynamic::rebuild_spare_structure_using_transposed() {
   assert(linked_transposed != nullptr);

   /* Iterate the whole matrix once and try to shift all set entries. We only attempt to rebuild the spare structure. If the first few rows are packed
    * tightly, we leave them like that. We do not leave spare entries at the front, so we initialize pos to -n_spare. */
   int64_t pos = -n_spare;
   int64_t inz = 0;

   /* Iterate each nonzero, for each new row, we first leave n_sparse empty elements (if possible) and then place the row. */
   while(inz < first_free_nz) {

      /* Skip empty elements until we find the next row. */
      while (inz < first_free_nz && idx[inz] == -1) {
         assert(val[inz] == 0.0);
         assert(map[inz] == -1);
         ++inz;
      }

      if (inz == first_free_nz)
         break;

      /* leave n_spare for the row before if possible */
      pos = std::min(pos + n_spare, inz);

      /* The index of the transposed matrix gives the row this column belongs to. */
      const int irow = linked_transposed->idx[map[inz]];
      assert(row_ptr[irow].start == inz);

      /* Now, move the row. */
      if (row_ptr[irow].start == pos) {
         /* Nothing to be done. */
         inz = row_ptr[irow].end;
         pos = row_ptr[irow].end;
      }
      else {
         /* Here, as the rows can be anywhere, we need to copy the row and update the transposed map. */
         row_ptr[irow].start = pos;
         while (inz < row_ptr[irow].end) {
            assert(linked_transposed->idx[map[inz]] == irow);
            idx[pos] = idx[inz];
            val[pos] = val[inz];
            map[pos] = map[inz];

            /* Delete the old entry. */
            idx[inz] = -1;
            val[inz] = 0.0;
            map[inz] = -1;

            linked_transposed->map[map[pos]] = pos;
            ++pos;
            ++inz;
         }
         row_ptr[irow].end = pos;
      }
   }
   assert(pos <= first_free_nz);

   /* Reset the reserved space at the back if possible. */
   first_free_nz = std::min(pos + n_spare, len_max);

   /* Empty rows will not have been moved by the above procedure. */
   for (auto& row : row_ptr) {
      if (row.start == row.end)
         row.start = row.end = 0;
   }

   ++n_rebuild;

   assert_correct();
}

/** Remove the entry at pos in row. Update map from the transposed matrix. Helper function for remove_entry_at_pos. */
void SparseStorageDynamic::remove_entry_at_pos_update_transposed_map(int irow, int64_t pos) {
   assert(0 <= irow && irow < m_rows);
   assert(row_ptr[irow].start <= pos && pos < row_ptr[irow].end);
   assert(linked_transposed != nullptr);
   assert(!map.empty());

   int64_t row_last = row_ptr[irow].end - 1;

   /* Swap the last and the to-be-deleted entry. */
   if (pos != row_last) {
      map[pos] = map[row_last];

      assert(map[row_last] >= 0);
      /* We moved the element at pos. Update the transposed mapping. */
      linked_transposed->map[map[pos]] = pos;

      idx[pos] = idx[row_last];
      val[pos] = val[row_last];

      /* The row only stays sorted if the last element was swapped with the second last. */
      sorted[irow] = sorted[irow] && (pos == row_last - 1);
   }

   row_ptr[irow].end -= 1;
   --len_used;

   idx[row_last] = -1;
   val[row_last] = 0.0;
   /* The respective entry should also be deleted in the transposed matrix. Set our map to -1 already. */
   map[row_last] = -1;
}

/** Make sure at least n_rows can be added to the matrix (e.g. m_rows_max >= m_rows + n_rows). */
void SparseStorageDynamic::reserve_rows(int n_rows) {
   assert(n_rows >= 0);

   /* There is enough space in the matrix to append at least n new rows. */
   if (n_rows < m_rows_max - m_rows)
      return;

   /* We increase the amount of available rows by a factor of 1.6, but use at least 100 and increase by at least n_rows. */
   const int m_rows_max_new = std::max(std::max(m_rows_max + n_rows, (int)(m_rows_max * 1.6)), 100);
   const int n_new = m_rows_max_new - m_rows_max;

   row_ptr.insert(row_ptr.end(), n_new, {0, 0});
   sorted.insert(sorted.end(), n_new, true);

   m_rows_max = m_rows_max_new;
}

/** Appends n empty rows to the back of the matrix. */
void SparseStorageDynamic::extend_rows(int n_rows) {
   assert(n_rows >= 0);

   if (n_rows == 0)
      return;

   /* If the current amount of rows does not suffice, allocate more space in the row arrays. */
   if (m_rows_max < m_rows + n_rows) {
      reserve_rows(n_rows - (m_rows_max - m_rows));
   }
   assert(m_rows_max >= m_rows + n_rows);

   if (linked_transposed != nullptr) {
      linked_transposed->n_cols += n_rows;
   }
   m_rows += n_rows;
}

/** Appends n empty columns to the back of the matrix. */
void SparseStorageDynamic::extend_columns(int n_cols) {
   assert(n_cols >= 0);

   if (n_cols == 0)
      return;

   this->n_cols += n_cols;

   if (linked_transposed != nullptr) {

      /* If the current amount of rows in the transposed does not suffice, allocate more space in its row arrays. */
      if (linked_transposed->m_rows_max < linked_transposed->m_rows + n_cols) {
         linked_transposed->reserve_rows(n_cols - (linked_transposed->m_rows_max - linked_transposed->m_rows));
      }
      assert(linked_transposed->m_rows_max >= linked_transposed->m_rows + n_cols);
      linked_transposed->m_rows += n_cols;
   }
}

/** Helper for add_coef; add entry to matrix without updating the transposed. Updates both maps. The user must have called ensure_space before this
 * method as ensure_space calls assert_correct and cannot be called during a partial modification! */
void SparseStorageDynamic::add_coef_transposed(int jcol, int64_t idx_orig) {
   assert(0 <= jcol && jcol < n_cols);
   assert(linked_transposed != nullptr);
   assert(0 <= idx_orig && idx_orig < linked_transposed->len_max);

   double coef = linked_transposed->val[idx_orig];
   int irow = linked_transposed->idx[idx_orig];

   const int64_t start = row_ptr[irow].start;
   const int64_t end = row_ptr[irow].end;

   /* Col is not already part of row! */
   assert(std::find(idx.begin() + start, idx.begin() + end, jcol) == idx.begin() + end);

   int64_t idx_insert;

   /* Add element either to the back or the front. */
   if (end < len_max && idx[end] == -1) {
      assert(val[end] == 0.0);
      assert(map[end] == -1);

      idx_insert = end;
      row_ptr[irow].end += 1;
      sorted[irow] = (end - start == 0) || (sorted[irow] && idx[idx_insert - 1] < jcol);
   }
   else {
      assert(start > 0);
      assert(idx[start - 1] == -1);
      assert(val[start - 1] == 0.0);
      assert(map[start - 1] == -1);

      idx_insert = start - 1;
      row_ptr[irow].start -= 1;
      sorted[irow] = (end - start == 0) || (sorted[irow] && idx[idx_insert + 1] > jcol);
   }

   idx[idx_insert] = jcol;
   val[idx_insert] = coef;
   map[idx_insert] = idx_orig;
   linked_transposed->map[idx_orig] = idx_insert;

   ++len_used;
   assert(end - start + 1 == row_ptr[irow].end - row_ptr[irow].start);
}

/** Helper to assert correct matrix structure. Inactive when PIPS_DEBUG is not defined in SparseStorageDynamic.c. */
void SparseStorageDynamic::assert_correct() const {
#ifdef PIPS_DEBUG
   assert_iff(map.empty(), len_max == 0 || linked_transposed == nullptr);
   int64_t nnz_total = 0;
   int64_t n_free_total = 0;

   assert_if_then(linked_transposed != nullptr,
         len_used == linked_transposed->len_used && m_rows == linked_transposed->n_cols && n_cols == linked_transposed->m_rows);

   for (int irow = 0; irow < m_rows; ++irow) {
      const bool row_sorted = sorted[irow];

      const int64_t start = row_ptr[irow].start;
      const int64_t end = row_ptr[irow].end;
      assert(0 <= start && start <= end && end <= len_max);

      nnz_total += (end - start);

      for (int64_t inz = start; inz < end; ++inz) {
         int jcol = idx[inz];
         double coef = val[inz];

         assert(coef != 0.0);
         assert(0 <= jcol && jcol < n_cols);
         assert_if_then(linked_transposed != nullptr, linked_transposed->map[map[inz]] == inz);
         assert_if_then(linked_transposed != nullptr, linked_transposed->idx[map[inz]] == irow);
         assert_if_then(linked_transposed != nullptr, linked_transposed->val[map[inz]] == coef);
         assert_if_then(
               linked_transposed != nullptr, linked_transposed->row_ptr[jcol].start <= map[inz] && map[inz] < linked_transposed->row_ptr[jcol].end);

         /* If the row is sorted, the next element is larger or we are the last element. */
         assert_if_then(row_sorted, inz == end - 1 || jcol < idx[inz + 1]);
      }
   }
   assert(nnz_total == len_used);

   /* Count the free values. */
   for (int64_t inz = 0; inz < len_max; ++inz) {
      const int jcol = idx[inz];

      if (jcol == -1) {
         assert(val[inz] == 0.0);
         assert_if_then(linked_transposed != nullptr, map[inz] == -1);
         ++n_free_total;
      }
   }
   assert(n_free_total + nnz_total == len_max);

   /* Now, also assert the transposed if it exists. */
   if (linked_transposed == nullptr)
      return;

   nnz_total = 0;
   n_free_total = 0;

   for (int jcol = 0; jcol < n_cols; ++jcol) {
      const bool col_sorted = linked_transposed->sorted[jcol];

      const int64_t start = linked_transposed->row_ptr[jcol].start;
      const int64_t end = linked_transposed->row_ptr[jcol].end;
      assert(0 <= start && start <= end && end <= linked_transposed->len_max);

      nnz_total += (end - start);

      for (int64_t inz = start; inz < end; ++inz) {
         int irow = linked_transposed->idx[inz];
         double coef = linked_transposed->val[inz];

         assert(coef != 0.0);
         assert(0 <= irow && irow < m_rows);
         assert(map[linked_transposed->map[inz]] == inz);
         assert(idx[linked_transposed->map[inz]] == jcol);
         assert(val[linked_transposed->map[inz]] == coef);
         assert(row_ptr[irow].start <= linked_transposed->map[inz] && linked_transposed->map[inz] < row_ptr[irow].end);

         /* If the row is sorted, the next element is larger or we are the last element. */
         assert_if_then(col_sorted, inz == end - 1 || irow < linked_transposed->idx[inz + 1]);
      }
   }
   assert(nnz_total == len_used);

   /* Count the free values. */
   for (int64_t inz = 0; inz < linked_transposed->len_max; ++inz) {
      const int irow = linked_transposed->idx[inz];

      if (irow == -1) {
         assert(linked_transposed->val[inz] == 0.0);
         assert_if_then(linked_transposed != nullptr, linked_transposed->map[inz] == -1);
         ++n_free_total;
      }
   }
   assert(n_free_total + nnz_total == linked_transposed->len_max);
#endif
}
