#include "DistributedProblem.hpp"
#include "DistributedTree.h"
#include "DistributedTreeCallbacks.h"
#include "DistributedSymmetricMatrix.h"
#include "DistributedMatrix.h"
#include "DistributedVector.h"

#include "mpi.h"
#include "PIPSIPMppOptions.h"
#include "BorderedSymmetricMatrix.h"
#include "BorderedMatrixLiftedA0wrapper.h"

#include <iomanip>
#include <iostream>
#include <numeric>
#include <functional>

/** A block is in allocation range if block_start - 1 <= block < block_end or the block is the dense block (== -1). */
static bool block_in_allocation_range(int block, int blocks_start, int blocks_end) {

   return block == -1 || (blocks_start - 1 <= block && block < blocks_end);
}

static int nnzTriangular(int size) {
   assert(size >= 0);
   return ((1 + size) * size) / 2;
}

static void appendRowDense(int start, int end, int64_t& nnz, int* jcolM) {
   assert(jcolM);
   assert(nnz >= 0);
   assert(start >= 0 && end >= start);

   for (int i = start; i < end; i++)
      jcolM[nnz++] = i;
}

static void
appendRowSparse(int startColIdx, int endColIdx, int colOffset, const int* jcolM_append, int64_t& nnz, int* jcolM) {
   assert(jcolM);
   assert(nnz >= 0);
   assert(startColIdx >= 0 && startColIdx <= endColIdx);

   for (int c = startColIdx; c < endColIdx; c++)
      jcolM[nnz++] = colOffset + jcolM_append[c];
}

/** Append the sparse row indices in idx_source[inz_start,..,inz_end) to idx_target starting at position nnz and using the offset col_offset. Ignore
 * any (col_offset + idx_source[inz]) < col_start. Return the number of appended indices. */
static int appendRowSparseStartingFromCol(
      int inz_start, int inz_end, int col_offset, int col_start, const int* idx_source, int64_t& nnz, int* idx_target) {
   assert(inz_start <= inz_end);
   assert(col_offset >= 0);
   assert(col_start >= 0);
   assert(idx_source != nullptr);
   assert(idx_target != nullptr);
   assert(nnz >= 0);

   int n_appended = 0;
   for (int inz = inz_start; inz < inz_end; ++inz) {
      const int jcol = col_offset + idx_source[inz];

      if (jcol >= col_start) {
         idx_target[nnz] = jcol;
         ++nnz;
         ++n_appended;
      }
   }
   return n_appended;
}

/* Return the number of indices in the given sparse row idx[inz_start,..,inz_end) that are >= col_start. Row must be sorted. */
static int get_nnz_row_sparse_starting_from_col(int inz_start, int inz_end, int col_start, const int* idx) {
   /* We need to find the first entry in each row with column index >= col_start. */
   while (inz_start < inz_end) {
      const int jcol = idx[inz_start];

      /* Break if we found the start of the subrow. */
      if (jcol >= col_start)
         break;

      ++inz_start;
   }
   assert(inz_start <= inz_end);

   return inz_end - inz_start;
}

/** Append a row in the local Schur complement part of this process
 *
 *    [ 0  0                             0 ]
 *    [ 0  .  .                          0 ]
 *    [    .  .  0                       0 ]
 *    [       .  x  x                    0 ]
 *    [          o  x  x                 x ]  <- i
 *    [             o  x  x              x ]
 *    [                o  x  0           x ]  <- j
 *    [                   0  0  0        0 ]
 *    [                      0  0  .     0 ]
 *    [                         .  .  .  0 ]
 *    [                            .  .  0 ]
 *    [ 0  0  0  0  o  o  o  0  0  0  0  0 ]
 *                  ^     ^
 *                  i     j
 * (x are dense blocks, o are dense blocks in the full system that are not part of the upper triangular half)
 *
 * We allocate block (i-1, i-1) for reduction with the previous process and block (j, j+1) is reduced to the next process.
 *
 * See also append_blocks_mixed_linking_row for a longer version of this comment.
 */
static void append_blocks_linking_row(const std::vector<int>& linkStartBlockId, const std::vector<int>& linkStartBlockLengths,
   std::vector<int>& twoLinkBlockStart, int borderstart,
      int bordersize, int rowSC, int rowBlock, int blocksStart, int blocksEnd, int64_t& nnz, int* jcolM) {
   assert(borderstart >= 0 && bordersize >= 0 && nnz >= 0);

   const int block = linkStartBlockId[rowBlock];
   const int last_block = blocksEnd - 1;

   /* The blocks residing on this process are [blocksStart,..,blocksEnd). block_in_allocation_range returns true for blocks in [blocksStart-1,..,blocksEnd-1] or
    * if block == -1; block == -1 implies that this is a linking row associated with the global linking constraints and we add the bottom border.*/
   if (block_in_allocation_range(block, blocksStart, blocksEnd)) {
      /* For block == -1, add the bottom right x block. Else, add the diagonal, and off-diagonal x in the current block row as well as the border
       * part. */
      if (block == -1) {
         const int diag_length = bordersize - (rowBlock - twoLinkBlockStart[linkStartBlockLengths.size()]);
         assert(diag_length >= 0);

         /* Add the diagonal block; for block == -1, this is the bottom right block. */
         for (int jcol_diag = 0; jcol_diag < diag_length; ++jcol_diag) {
            jcolM[nnz] = rowSC + jcol_diag;
            ++nnz;
         }
      }
      else {
         const int irow_block = rowBlock - twoLinkBlockStart[block];
         assert(irow_block >= 0);
         const int diag_length = linkStartBlockLengths[block] - irow_block;
         assert(diag_length >= 1);

         /* Add the diagonal block; for block == -1, this is the bottom right block */
         for (int jcol_diag = 0; jcol_diag < diag_length; ++jcol_diag) {
            jcolM[nnz] = rowSC + jcol_diag;
            ++nnz;
         }

         /* Add right off-diagonal block and border part. We do not append the off-diagonal block for the last block in the range. See (j, j+1) in the schematic. */
         const int diag_next_length = (block == last_block) ? 0 : linkStartBlockLengths[block + 1];
         assert_if_then(block == int(linkStartBlockLengths.size()) - 1, diag_next_length == 0);

         assert(diag_next_length >= 0);
         assert(block != int(linkStartBlockLengths.size()) - 1 || diag_next_length == 0);

         for (int jcol_offdiag = diag_length; jcol_offdiag < diag_length + diag_next_length; ++jcol_offdiag)
            jcolM[nnz++] = rowSC + jcol_offdiag;

         for (int jcol_border = borderstart; jcol_border < borderstart + bordersize; ++jcol_border)
            jcolM[nnz++] = jcol_border;
      }
   }
}

/** Append the non-zero pattern of one row of the mixed local Schur complement part of this process:
 *
 * Pattern for blocks i,..,j-1 owned by process:
 *
 *    [ 0  0                             0 ] l1
 *    [ 0  .  .                          0 ] l2
 *    [    .  .  0                       0 ] .
 *    [       0  x  x                    x ] .
 *    [          x  x  x                 x ] li    <- i
 *    [             x  x  x              x ] .                (1)
 *    [                x  x  0           x ] lj    <- j
 *    [                   0  0  0        0 ] lj+1
 *    [                      0  0  .     0 ] .
 *    [                         .  .  .  0 ] .
 *    [                            .  .  0 ] .
 *    [ 0  0  0  x  x  x  x  0  0  0  0  x ] ln
 *      r1 r2 ..   ri .. rj rj+1   ..    rn
 *                  ^     ^
 *                  i     j
 * (x are dense blocks, o are dense blocks in the full system that are not part of the upper triangular half).
 *
 * The linking matrix of block i contains the second part to the previous block's two-links and the start of the current block's two links plus the
 * global linking constraint part.
 *
 *   F1     F2        Fn-1    Fn
 *
 *  [Fl1] [Fl1']    [   0  ] [   0  ]    1
 *  [ 0 ] [Fl2 ] .. [   0  ] [   0  ]    2
 *  [ 0 ] [  0 ]    [   0  ] [   0  ]    3
 *    .      .         .         .       .
 *  [ 0 ] [  0 ]    [Fln-2'] [   0  ]   n-2
 *  [ 0 ] [  0 ] .. [ Fln-1] [Fln-1']   n-1
 *  [Fg1] [ Fg2]    [ Fgn-1] [  Fgn ]    n
 *
 * (equivalent for the inequality linking constraints Gi). The i'th outer product is (note that for i = 1, F/Gli-1 are empty):
 *
 *
 *            [ 0  ..  0  Gli-1'  Gli  0  ..  0  Ggi ]
 *
 * [   0   ]  [                                      ]
 * [   .   ]  [                                      ]
 * [   0   ]  [                                      ]
 * [ Fli-1']  [             x       x             x  ]  <- i-1
 * [  Fli  ]  [             x       x             x  ]  <-  i
 * [   0   ]  [                                      ]
 * [   .   ]  [                                      ]
 * [   0   ]  [                                      ]
 * [  Fgi  ]  [             x       x             x  ]
 *                          ^       ^
 *                         i-1      i
 *
 * Summing from i,..,j results in the pattern depicted in (1).
 *
 * @param linkStartBlockId_Eq: for each equality 2-link row the block \in [0,..,N-2] the link starts in, -1 for all other equality linking
 * constraints.
 * @param linkStartBlockId_Ineq: for each inequality 2-link row the block \in [0,..,N-2] the 2-link starts in, -1 for all other inequality linking
 * constraints.
 * @param linkStartBlockLengths_Eq: for each block (node), the number of equality two links starting in that node.
 * @param linkStartBlockLengths_Ineq: for each block (node), the number of inequality two links starting in that node.
 * @param twoLinkBlockStartIneq: for each column block, the relative index of its first column in the arrowhead matrix.
 * @param col_offset_mixed_arrowhead_matrix: column offset of the whole arrow-head matrix
 * @param bordersize_cols: size of the dense border; equal to number of non-2-link inequality linking constraints.
 * @param row: the row to append the nonzero pattern for
 * @param blocksStart: if using the distributed SC, the first block owned by this process, 0 else.
 * @param blocksEnd: if using the distributed SC, one past the last block owned by this process, nChildren else.
 * @param nnz: counter for total non-zeros
 * @param jColM: index array to append the column indices for row
 *
 * @note For the distributed SC, row must be owned by this process.
 */
static void append_blocks_mixed_linking_row(const std::vector<int>& linkStartBlockId_Eq, const std::vector<int>& linkStartBlockId_Ineq,
      const std::vector<int>& linkStartBlockLengths_Eq, const std::vector<int>& linkStartBlockLengths_Ineq, const std::vector<int>& twoLinkBlockStartIneq, int col_offset_mixed_arrowhead_matrix,
      int bordersize_cols, int row, int blocksStart, int blocksEnd, int64_t& nnz, int* jcolM) {
   const int nCols = int(linkStartBlockId_Ineq.size());

   assert(0 <= col_offset_mixed_arrowhead_matrix);
   assert(0 <= nnz);
   assert(0 <= bordersize_cols && bordersize_cols <= nCols);
   assert(linkStartBlockLengths_Eq.size() == linkStartBlockLengths_Ineq.size());

   /* Get the block associated with this row. */
   const int block = linkStartBlockId_Eq[row];
   /* Check whether we need to allocate its non-zero pattern. */
   const bool row_is_allocated = block_in_allocation_range(block, blocksStart, blocksEnd);
   /* For blockStart == 0 and blocksEnd = nChildren-1 we build the full Schur complement, so every row should be allocated. */
   assert_if_then(blocksStart == 0 && blocksEnd == static_cast<int>(linkStartBlockLengths_Eq.size()), row_is_allocated);

   if (row_is_allocated) {
      /* Add the non-zero pattern of the current row. */

      if (block == -1) {
         /* If this is a dense row, add the (partial) border. */

         /* We skip entries not in allocation range, e.g., we only append blocks blocksStart-1,..,blocksEnd-1 plus the bottom right dense block. */
         for (int i = 0; i < nCols; ++i) {
            /* Get the block of this column and whether or not it is allocated on this process. */
            const int col_block = linkStartBlockId_Ineq[i];
            const bool col_is_allocated = block_in_allocation_range(col_block, blocksStart, blocksEnd);
            /* For blockStart == 0 and blocksEnd = nChildren-1 we build the full Schur complement, so every column should be allocated. */
            assert_if_then(blocksStart == 0 && blocksEnd == static_cast<int>(linkStartBlockLengths_Eq.size()), col_is_allocated);

            if (col_is_allocated)
               jcolM[nnz++] = col_offset_mixed_arrowhead_matrix + i;
         }
      }
      else {
         /* Add the diagonal blocks and the right border block. For the first allocated block (blocksStart -1) we do not need to allocate the left
          * off-diagonal block. */
         const int col_start_idx_border = col_offset_mixed_arrowhead_matrix + nCols - bordersize_cols;

         /* 1) left off-diagonal block (not for first block of this arrowhead part). */
         if (block > 0 && block != blocksStart - 1) {
            const int previous_column_block_length = linkStartBlockLengths_Ineq[block - 1];
            assert(0 <= previous_column_block_length);

            /* Offset of the previous block. */
            const int col_offset_prev = col_offset_mixed_arrowhead_matrix + twoLinkBlockStartIneq[block - 1];

            for (int i = 0; i < previous_column_block_length; ++i)
               jcolM[nnz++] = col_offset_prev + i;

            assert(col_offset_prev + previous_column_block_length <= col_start_idx_border);
         }

         /* 2) diagonal block */
         const int column_block_length_diag = linkStartBlockLengths_Ineq[block];
         assert(0 <= column_block_length_diag);
         assert_if_then(0 < block, twoLinkBlockStartIneq[block] == twoLinkBlockStartIneq[block - 1] + linkStartBlockLengths_Ineq[block - 1]);

         /* Offset of the diagonal block. */
         const int col_offset_diag = col_offset_mixed_arrowhead_matrix + twoLinkBlockStartIneq[block];

         for (int i = 0; i < column_block_length_diag; ++i)
            jcolM[nnz++] = col_offset_diag + i;

         assert(col_offset_diag + column_block_length_diag <= col_start_idx_border);

         /* 3) right off-diagonal block (not for last block) */
         if (block != blocksEnd - 1) {
            const int next_column_block_length = linkStartBlockLengths_Ineq[block + 1];
            assert(0 <= next_column_block_length);
            assert(twoLinkBlockStartIneq[block + 1] == twoLinkBlockStartIneq[block] + linkStartBlockLengths_Ineq[block]);

            /* Offset of the next block. */
            const int col_offset_next = col_offset_mixed_arrowhead_matrix + twoLinkBlockStartIneq[block + 1];

            for (int i = 0; i < next_column_block_length; ++i)
               jcolM[nnz++] = (col_offset_next + i);

            assert(col_offset_next + next_column_block_length <= col_start_idx_border);
         }


         /* 4) right border */
         for (int i = 0; i < bordersize_cols; ++i)
            jcolM[nnz++] = col_start_idx_border + i;
      }
   }
}

/* For the Schur complement
 *
 * [ Q0   0   A0T  C0T  F0T  G0T   ]       [ Xsymi  0  0  0    XiT FiT      XiT GiT   ]   [ x   0   A0T  C0T   x    x   ]
 * [ 0   Q00  A00T C00T F00T G00T  ]       [   0    0  0  0       0            0      ]   [ 0  Q00  A00T C00T F00T G00T ]
 * [ A0  A00   0    0    0    0    ]       [   0    0  0  0       0            0      ]   [ A0 A00   0    0    0    0   ]  (1)
 * [ C0  C00   0   Om0   0    0    ] - sum [   0    0  0  0       0            0      ] = [ C0 C00   0   Om0   0    0   ]
 * [ F0  F00   0    0    0    0    ]       [ Fi Xi  0  0  0  Fi Ki11 FiT  Fi Ki11 GiT ]   [ x  F00   0    0    x    x   ]
 * [ G0  G00   0    0    0   OmN+1 ]       [ Gi Xi  0  0  0  Gi Ki11 FiT  Gi Ki11 GiT ]   [ x  G00   0    0    x    x   ]
 *
 * or its transformed version
 *
 * [ Q0 - C0T Om0^-1 C0     -C0T Om0^-1 C00      A0T  F0T  G0T   ]
 * [ -C00T Om0^-1 C0     Q00 - C00T Om0^-1 C00T  A00T F00T G00T  ]
 * [        A0                   A00              0    0    0    ]
 * [        F0                   F00              0    0    0    ]
 * [        G0                   G00              0    0   OmN+1 ]
 *
 * return start and end row positions of the local equality linking and inequality linking part, that is return the SC-global start and end positions
 * i and j in
 *
 *                          [ 0  0                             0 ]
 *                          [ 0  .  .                          0 ]
 *                          [    .  .  0                       0 ]
 *                          [       .  x  x                    0 ]
 *                          [          o  x  x                 x ]  <- i
 *                          [             o  x  x              x ]
 * sum_i F/Gi Ki11 F/GiT =  [                o  x  0           x ]  <- j
 *                          [                   0  0  0        0 ]
 *                          [                      0  0  .     0 ]
 *                          [                         .  .  .  0 ]
 *                          [                            .  .  0 ]
 *                          [ 0  0  0  0  o  o  o  0  0  0  0  x ]
 *                                        ^     ^
 *                                        i     j
 *
 * If start_only == false, returns the start positions of i-1 and j (the ones we actually allocated locally).
 * // TODO: remove start_only?
 * Returns {two_links_eq_start, two_links_eq_end, two_links_ineq_start, two_links_ineq_end}.
 */
template <bool start_only>
std::tuple<int, int, int, int> DistributedProblem::get_schur_complement_start_end_rows_of_local_two_links(
      int blocks_start, int blocks_end, bool eliminate_c) const {
   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int myl = getLocalmyl();

   const int blocks_start_real = (blocks_start != 0 && !start_only) ? (blocks_start - 1) : blocks_start;
   int two_links_eq_start = nx0 + my0;
   int two_links_ineq_start = nx0 + my0 + myl;

   if (!eliminate_c) {
      const int mz0 = getLocalmz();
      two_links_eq_start += mz0;
      two_links_ineq_start += mz0;
   }

   /* Offset all non-specified blocks. */
   for (int block = 0; block < blocks_start_real; ++block) {
      const int length_eq = linkStartBlockLengthsA[block];
      const int length_ineq = linkStartBlockLengthsC[block];

      assert(length_eq >= 0 && length_ineq >= 0);

      two_links_eq_start += length_eq;
      two_links_ineq_start += length_ineq;
   }

   int two_links_eq_end = two_links_eq_start + get_n_two_links<start_only>(linkStartBlockLengthsA, blocks_start, blocks_end);
   int two_links_ineq_end = two_links_ineq_start + get_n_two_links<start_only>(linkStartBlockLengthsC, blocks_start, blocks_end);

#ifndef NDEBUG
   int start_eq, end_eq, start_ineq, end_ineq;
   if (start_only)
      getSCrangeMarkersMy(blocks_start, blocks_end, eliminate_c, start_eq, end_eq, start_ineq, end_ineq);
   else
      getSCrangeMarkers(blocks_start, blocks_end, eliminate_c, start_eq, end_eq, start_ineq, end_ineq);
   assert(start_eq == two_links_eq_start);
   assert(end_eq == two_links_eq_end);
   assert(start_ineq == two_links_ineq_start);
   assert(end_ineq == two_links_ineq_end);
#endif
   return {two_links_eq_start, two_links_eq_end, two_links_ineq_start, two_links_ineq_end};
}

template std::tuple<int, int, int, int> DistributedProblem::get_schur_complement_start_end_rows_of_local_two_links<true>(
      int blocks_start, int blocks_end, bool eliminate_c) const;
template std::tuple<int, int, int, int> DistributedProblem::get_schur_complement_start_end_rows_of_local_two_links<false>(
      int blocks_start, int blocks_end, bool eliminate_c) const;

/** For the given range of child nodes, return the numer of 2-links associated with these children. If start_only == true, return only the number of
 * two links that start in the specified blocks. We have previously sorted all linking rows like
 *
 *         [Bl_1   to Bl_2] n_1
 * B/D_l : [Bl_2   to Bl_3] n_2
 *         [Bl_3   to Bl_4] n_3
 *                 ...       .
 *         [Bl_n-1 to Bl_n] n_n-1
 *         [ global links ]
 *
 * For blocksStart = 3 and blocksEnd = 5, this returns n_2 + n_3 + n_4 + n_5 (as n_2 is the number of two links from Bl_2 to Bl_3).
 */
template<bool start_only>
int DistributedProblem::get_n_two_links(const std::vector<int>& linkStartBlockLengths, int blocksStart, int blocksEnd) {
   assert(blocksStart >= 0 && blocksStart < blocksEnd);
   assert(blocksEnd <= int(linkStartBlockLengths.size()));

   int nRowsRange = 0;

   /* Include the previous block in our count if we're not counting the starting two links only. */
   const int blocksStartReal = (start_only || blocksStart == 0) ? blocksStart : (blocksStart - 1);

   // main loop, going over specified 2-link blocks
   for (int block = blocksStartReal; block < blocksEnd; ++block) {
      const int length = linkStartBlockLengths[block];
      assert(length >= 0);

      nRowsRange += length;
   }

   if (start_only)
      assert(nRowsRange == getSCdiagBlocksNRowsMy(linkStartBlockLengths, blocksStart, blocksEnd));
   else
      assert(nRowsRange == getSCdiagBlocksNRows(linkStartBlockLengths, blocksStart, blocksEnd));

   return nRowsRange;
}

/** Return the number of non-zeros required for accommodating the linking block structure of the given block range. This includes the diagonal block
 * of the block before the blocksStart.
 *
 *    [ 0  0                             0 ]
 *    [ 0  .  .                          0 ]
 *    [    .  .  0                       0 ]
 *    [       .  x  x                    0 ]
 *    [          o  x  x                 x ]  <- i
 *    [             o  x  x              x ]
 *    [                o  x  0           x ]  <- j
 *    [                   0  0  0        0 ]
 *    [                      0  0  .     0 ]
 *    [                         .  .  .  0 ]
 *    [                            .  .  0 ]
 *    [ 0  0  0  0  o  o  o  0  0  0  0  x ]
 *                  ^     ^
 *                  i     j
 * (x are dense blocks, o are dense blocks in the full system that are not part of the upper triangular half)
 *
 * We allocate block (i-1, i-1) for reduction with the previous process and block (j, j+1) is reduced to the next process.
 */
int DistributedProblem::get_nonzeros_in_linking_part(
      int n_rows, const std::vector<int>& linkStartBlockLengths, int blocks_start, int blocks_end) const {
   assert(0 <= blocks_start && blocks_start < blocks_end && blocks_end <= static_cast<int>(linkStartBlockLengths.size()));
   assert(2 <= linkStartBlockLengths.size());
   assert(linkStartBlockLengths.back() == 0);

   /* We include the diagonal block of the previous linking row block. */
   const int blocks_start_real = (blocks_start != 0) ? blocks_start - 1 : blocks_start;
   const int last_block = blocks_end - 1;

   /* Get the number of total two links and the number of two links that intersect with our children. */
   const int n_two_links_total = get_n_two_links(linkStartBlockLengths);
   const int n_two_links_local = get_n_two_links<false>(linkStartBlockLengths, blocks_start, blocks_end);
   assert_if_then(blocks_start_real == 0 && blocks_end == static_cast<int>(linkStartBlockLengths.size()), n_two_links_total == n_two_links_local);

   int nnz = 0;

   for (int block = blocks_start_real; block < blocks_end; ++block) {
      const int length = linkStartBlockLengths[block];

      if (length == 0)
         continue;

      /* Size of the right off-diagonal block. We do not append the off-diagonal block for the last block in the range. See (j, j+1) in the schematic.
       */
      const int length_next = (block == last_block) ? 0 : linkStartBlockLengths[block + 1];

      assert(length > 0);
      assert(length_next >= 0);
      assert(block != static_cast<int>(linkStartBlockLengths.size()) - 1); /* length should be 0 for last block */

      /* nonzeros for the diagonal block */
      nnz += nnzTriangular(length);

      /* nonzeros for the right off-diagonal block */
      nnz += length_next * length;
   }

   /* Nonzeros for the dense linking rows border. */
   const int n_dense_links = n_rows - n_two_links_total;

   /* Add nonzeros for the bottom right block and the border. */
   nnz += nnzTriangular(n_dense_links);
   nnz += n_dense_links * n_two_links_local;

   assert(nnz == getSCdiagBlocksMaxNnzDist(n_rows, linkStartBlockLengths, blocks_start, blocks_end));
   assert(getSCdiagBlocksMaxNnz(n_rows, linkStartBlockLengths) == getSCdiagBlocksMaxNnzDist(n_rows, linkStartBlockLengths, 0, children.size()));

   return nnz;
}

/** Return the number of non-zeros required for accommodating the mixed linking block structure of the given block range. This includes the diagonal block
 * of the block before the blocksStart. Similar to get_nonzeros_in_linking_part but uses two arrays for the block length computation. Also, appends the full block structure as the mixed part lies fully within the upper triangular part of the Schur complement.
 *
 *    [ 0  0                             0 ] l1
 *    [ 0  .  .                          0 ] l2
 *    [    .  .  0                       0 ] .
 *    [       .  x  x                    0 ] .
 *    [          x  x  x                 x ] li    <- i
 *    [             x  x  x              x ] .
 *    [                x  x  0           x ] lj    <- j
 *    [                   0  0  0        0 ] lj+1
 *    [                      0  0  .     0 ] .
 *    [                         .  .  .  0 ] .
 *    [                            .  .  0 ] .
 *    [ 0  0  0  0  x  x  x  0  0  0  0  x ] ln
 *      r1 r2 ..   ri .. rj rj+1   ..    rn
 *                  ^     ^
 *                  i     j
 * (x are dense blocks)
 *
 * We allocate block (i-1, i-1) for reduction with the previous process and block (j, j+1) is reduced to the next process.
 */
int
DistributedProblem::get_nonzeros_in_mixed_linking_part(int n_rows, int n_cols, const std::vector<int>& linkStartBlockLength_Left,
   const std::vector<int>& linkStartBlockLength_Right, int blocks_start, int blocks_end) const {
   assert(linkStartBlockLength_Left.size() == linkStartBlockLength_Right.size());
   assert(0 <= blocks_start && blocks_start < blocks_end && blocks_end <= static_cast<int>(linkStartBlockLength_Left.size()));
   assert(2 <= linkStartBlockLength_Left.size());
   assert(linkStartBlockLength_Left.back() == 0);
   assert(linkStartBlockLength_Right.back() == 0);

   const int last_block = blocks_end - 1;
   const int blocks_start_real = (blocks_start != 0) ? blocks_start - 1 : blocks_start;

   const int n_two_links_total_left = get_n_two_links(linkStartBlockLength_Left);
   const int n_two_links_total_right = get_n_two_links(linkStartBlockLength_Right);

   const int n_two_links_local_left = get_n_two_links<false>(linkStartBlockLength_Left, blocks_start, blocks_end);
   const int n_two_links_local_right = get_n_two_links<false>(linkStartBlockLength_Right, blocks_start, blocks_end);
   assert_if_then(blocks_start_real == 0 && blocks_end == static_cast<int>(linkStartBlockLength_Left.size()),
         n_two_links_total_left == n_two_links_local_left);
   assert_if_then(blocks_start_real == 0 && blocks_end == static_cast<int>(linkStartBlockLength_Left.size()),
         n_two_links_total_right == n_two_links_local_right);

   int nnz = 0;

   for (int block = blocks_start_real; block < blocks_end; ++block) {
      const int length_Left = linkStartBlockLength_Left[block];
      const int length_Right = linkStartBlockLength_Right[block];

      /* left off-diagonal block */
      if (block != blocks_start_real) {
         const int lenght_prev_right = linkStartBlockLength_Right[block - 1];
         nnz += length_Left * lenght_prev_right;
      }

      /* diagonal block */
      nnz += length_Left * length_Right;

      /* right off-diagonal block */
      if (block != last_block) {
         const int length_next_Right = linkStartBlockLength_Right[block + 1];
         nnz += length_Left * length_next_Right;
      }
   }

   /* dense (right or lower) borders */
   assert(n_two_links_total_left <= n_rows && n_two_links_total_right <= n_cols);

   const int n_dense_links_left = n_rows - n_two_links_total_left;
   const int n_dense_links_right = n_cols - n_two_links_total_right;

   nnz += n_dense_links_left * n_two_links_local_right; /* lower left border part */
   nnz += n_two_links_local_left * n_dense_links_right; /* upper right border part */

   nnz += n_dense_links_left * n_dense_links_right;     /* bottom right corner */

   assert(nnz == getSCmixedBlocksMaxNnzDist(n_rows, n_cols, linkStartBlockLength_Left, linkStartBlockLength_Right, blocks_start, blocks_end));
   assert(getSCmixedBlocksMaxNnz(n_rows, n_cols, linkStartBlockLength_Left, linkStartBlockLength_Right) ==
          getSCmixedBlocksMaxNnzDist(n_rows, n_cols, linkStartBlockLength_Left, linkStartBlockLength_Right, 0, children.size()));

   return nnz;
}


int DistributedProblem::n2linksRows(const std::vector<int>& linkStartBlockLengths) {
   int n = 0;

   for (int linkStartBlockLength : linkStartBlockLengths)
      n += linkStartBlockLength;

   return n;
}

std::vector<int> DistributedProblem::get2LinkLengthsVec(const std::vector<int>& linkStartBlockId, const size_t nBlocks) {
   std::vector<int> linkStartBlockLengths(nBlocks, 0);

   const size_t nlinks = linkStartBlockId.size();

   for (size_t i = 0; i < nlinks; i++) {
      const int block = linkStartBlockId[i];

      if (block >= 0) {
         assert(size_t(block) < nBlocks);
         linkStartBlockLengths[block]++;
      }
   }
   assert(nBlocks == 0 || linkStartBlockLengths[nBlocks - 1] == 0);

   return linkStartBlockLengths;
}

/** Method for sparse Schur complement creation. Creates the upper symbolic pattern of the distributed Schur complement. Either, we create the
 * augmented Schur complement with C0 eliminated
 *
 *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
 *   [ 0            0              0    0    0   ]
 *   [ 0            0              0    x    x   ]
 *   [ 0            0              0    0    x   ]
 *
 * or we create the non-augmented version
 *
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *   [ 0   0    0    0    0    0   ]
 *   [ 0   0    0   Om0   0    0   ]
 *   [ 0   0    0    0    x    x   ]
 *   [ 0   0    0    0    0    x   ]
 *
 * for eliminate_c == false; Creates the Schur complement for two link blocks in [blocks_start,..,blocks_end). If blocks_start == 0 and
 * blocks_end == nChildren, creates full Schur complement.
 *
 * @note if eliminate_c == false, CTDC is ignored.
 */
std::unique_ptr<SparseSymmetricMatrix> DistributedProblem::create_sparse_upper_schur_complement(
      int blocks_start, int blocks_end, bool eliminate_c, const SparseSymmetricMatrix* CTDC) const {
   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int mz0 = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();
   assert_if_then(eliminate_c, CTDC != nullptr);
   assert(0 <= blocks_start && blocks_start < blocks_end);

   /* Compute the amount of two-links and dense linking rows that live on this process. This is given by the number of global linking rows minus the
    * number of local two links. */
   const int myl_local = myl - get_n_two_links(linkStartBlockLengthsA) + get_n_two_links<false>(linkStartBlockLengthsA, blocks_start, blocks_end);
   const int mzl_local = mzl - get_n_two_links(linkStartBlockLengthsC) + get_n_two_links<false>(linkStartBlockLengthsC, blocks_start, blocks_end);

   assert_if_then(blocks_start == 0 && blocks_end == static_cast<int>(linkStartBlockLengthsA.size()), myl_local == myl);
   assert_if_then(blocks_start == 0 && blocks_end == static_cast<int>(linkStartBlockLengthsC.size()), mzl_local == mzl);

   int size_SC;
   if (eliminate_c)
      size_SC = nx0 + my0 + myl + mzl;
   else
      size_SC = nx0 + my0 + mz0 + myl + mzl;

   const int nnz_SC = get_schur_complement_max_nnz(blocks_start, blocks_end, eliminate_c, CTDC);
   assert(nnz_SC >= 0);
   assert(getSchurCompMaxNnzDist(blocks_start, blocks_end, eliminate_c, CTDC) == nnz_SC);

   /* Allocate Schur complement arrays. */
   int* const krowM_SC = new int[size_SC + 1];
   int* const jcolM_SC = new int[nnz_SC];
   double* const M_SC = new double[nnz_SC];
   std::uninitialized_fill(M_SC, M_SC + nnz_SC, 0.0);

   krowM_SC[0] = 0;

#ifndef NDEBUG
   if (!is_hierarchy_inner_leaf) {
      const auto [bm, bn] = getLocalB().getTranspose().n_rows_columns();
      assert(bm == nx0 && bn == my0);
   }
   else {
      assert(nx0 == 0);
      assert(my0 == 0);
   }
#endif

   const int n_true_link_vars = nx0 - n0LinkVars;
   const int row_offset_eq_border = eliminate_c ? nx0 + my0 : nx0 + my0 + mz0;
   const int row_offset_ineq_border = row_offset_eq_border + myl;

   const int n2linksRowsEq = n2linkRowsEq();
   const int bordersizeEq = linkStartBlockIdA.size() - n2linksRowsEq;
   const int borderstartEq = row_offset_eq_border + n2linksRowsEq;
   const int n2linksRowsIneq = n2linkRowsIneq();
   const int bordersizeIneq = linkStartBlockIdC.size() - n2linksRowsIneq;
   const int borderstartIneq = row_offset_ineq_border + n2linksRowsIneq;

   const auto [local2linksStartEq, local2linksEndEq, local2linksStartIneq, local2linksEndIneq] =
         get_schur_complement_start_end_rows_of_local_two_links<false>(blocks_start, blocks_end, eliminate_c);

   /* Build partial sum arrays containing for each block its relative ofsett in the linking diagonal blocks. */
   std::vector<int> twoLinkBlockStartA(linkStartBlockLengthsA.size() + 1, 0);
   std::vector<int> twoLinkBlockStartC(linkStartBlockLengthsC.size() + 1, 0);

   std::partial_sum(linkStartBlockLengthsA.begin(), linkStartBlockLengthsA.end(), twoLinkBlockStartA.begin() + 1);
   std::partial_sum(linkStartBlockLengthsC.begin(), linkStartBlockLengthsC.end(), twoLinkBlockStartC.begin() + 1);

   assert(0 <= n_true_link_vars);
   assert(0 <= bordersizeEq && n2linksRowsEq <= myl);
   assert(0 <= bordersizeIneq && n2linksRowsIneq <= mzl);
   assert(row_offset_eq_border <= local2linksStartEq && local2linksEndEq <= borderstartEq);
   assert(row_offset_ineq_border <= local2linksStartIneq && local2linksEndIneq <= borderstartIneq);

   /* If all blocks are requested, then this should be the full linking part. */
   assert_if_then(blocks_start == 0 && blocks_end == static_cast<int>(children.size()),
         bordersizeEq + bordersizeIneq + (local2linksEndEq - local2linksStartEq) + (local2linksEndIneq - local2linksStartIneq) == myl + mzl);

   int64_t nnzcount = 0;

   const SparseMatrix& Btrans = getLocalB().getTranspose();
   const int* startRowBtrans = Btrans.krowM();
   const int* colidxBtrans = Btrans.jcolM();

   const SparseMatrix& Dtrans = getLocalD().getTranspose();
   const int* startRowDtrans = Dtrans.krowM();
   const int* colidxDtrans = Dtrans.jcolM();

   const SparseMatrix& Ft = getLocalF().getTranspose();
   const int* startRowFtrans = Ft.krowM();
   const int* colidxFtrans = Ft.jcolM();

   const SparseMatrix& Gt = getLocalG().getTranspose();
   const int* startRowGtrans = Gt.krowM();
   const int* colidxGtrans = Gt.jcolM();

   /* Initalize pattern of
    *   [ x  -C0T Om0^-1 C00  A0T  x  x ]
    * for eliminate_c == true or
    *   [ x  0  A0T  C0T  x  x ]
    * for eliminate_c == false.
    */
   for (int irow = 0; irow < n_true_link_vars; ++irow) {
      int col_offset = irow;
      krowM_SC[irow + 1] = krowM_SC[irow];

      /* Append the dense x. */
      appendRowDense(col_offset, n_true_link_vars, nnzcount, jcolM_SC);
      krowM_SC[irow + 1] += (n_true_link_vars - irow);
      col_offset += (n_true_link_vars - irow);

      /* If we eliminate C, append the sparsity pattern of CTDC starting from n_true_link_vars.*/
      if (eliminate_c && n0LinkVars > 0) {
         const int n_appended =
               appendRowSparseStartingFromCol(CTDC->krowM()[irow], CTDC->krowM()[irow + 1], 0, n_true_link_vars, CTDC->jcolM(), nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += n_appended;
      }
      col_offset += n0LinkVars;
      assert(col_offset == nx0);

      /* Append A0T. */
      if (my0 > 0) {
         appendRowSparse(startRowBtrans[irow], startRowBtrans[irow + 1], col_offset, colidxBtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowBtrans[irow + 1] - startRowBtrans[irow]);
         col_offset += my0;
      }

      /* If we did not eliminate C, append C0T now. */
      if (!eliminate_c && mz0 > 0) {
         appendRowSparse(startRowDtrans[irow], startRowDtrans[irow + 1], col_offset, colidxDtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowDtrans[irow + 1] - startRowDtrans[irow]);
         col_offset += mz0;
      }

      /* Dense blocks. For blocks_start == 0 && blocks_end == static_cast<int>(children.size()) this is equivalent to
       *   appendRowDense(col_offset, col_offset + myl + mzl, nnzcount, jcolM_SC);
       */
      appendRowDense(local2linksStartEq, local2linksEndEq, nnzcount, jcolM_SC);
      appendRowDense(borderstartEq, borderstartEq + bordersizeEq, nnzcount, jcolM_SC);
      appendRowDense(local2linksStartIneq, local2linksEndIneq, nnzcount, jcolM_SC);
      appendRowDense(borderstartIneq, borderstartIneq + bordersizeIneq, nnzcount, jcolM_SC);
      krowM_SC[irow + 1] += myl_local + mzl_local;

      assert(nnzcount == krowM_SC[irow + 1]);
   }

   /* Initialize the pattern of
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T  F00T  G00T ]
    * for eliminate_c == true or
    *   [ 0  Q00  A00T  C00T  F00T  G00T ]
    * for eliminate_c == false.
    */
   for (int irow = n_true_link_vars; irow < nx0; ++irow) {
      int col_offset = irow;
      krowM_SC[irow + 1] = krowM_SC[irow];

      /* If eliminate_C == true, append Q00 - C00T Om0^-1 C00T, else append only a diagonal. We are not guaranteed that CtDC contains a diagonal. So
       * we always append the diagonal element first, then, if eliminate_c == true the rest of the row. */
      jcolM_SC[nnzcount] = irow;
      ++nnzcount;
      ++krowM_SC[irow + 1];

      if (eliminate_c) {
         const int n_appended =
               appendRowSparseStartingFromCol(CTDC->krowM()[irow], CTDC->krowM()[irow + 1], 0, irow + 1, CTDC->jcolM(), nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += n_appended;
      }
      col_offset += (nx0 - irow);
      assert(col_offset == nx0);

      /* Append A00T. */
      if (my0 > 0) {
         appendRowSparse(startRowBtrans[irow], startRowBtrans[irow + 1], col_offset, colidxBtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowBtrans[irow + 1] - startRowBtrans[irow]);
         col_offset += my0;
      }

      /* If we did not eliminate it, append C00T. */
      if (!eliminate_c && mz0 > 0) {
         appendRowSparse(startRowDtrans[irow], startRowDtrans[irow + 1], col_offset, colidxDtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowDtrans[irow + 1] - startRowDtrans[irow]);
         col_offset += mz0;
      }

      /* Append F00T. */
      if (myl > 0) {
         appendRowSparse(startRowFtrans[irow], startRowFtrans[irow + 1], col_offset, colidxFtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowFtrans[irow + 1] - startRowFtrans[irow]);
         col_offset += myl;
      }

      /* Append G00T. */
      if (mzl > 0) {
         appendRowSparse(startRowGtrans[irow], startRowGtrans[irow + 1], col_offset, colidxGtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowGtrans[irow + 1] - startRowGtrans[irow]);
      }

      assert(krowM_SC[irow + 1] == nnzcount);
   }

   /* Add empty diagonal below A0; PARDISO requires this. */
   for (int irow = nx0; irow < nx0 + my0; ++irow) {
      jcolM_SC[nnzcount] = irow;
      ++nnzcount;
      krowM_SC[irow + 1] = krowM_SC[irow] + 1;
   }

   /* If we did not eliminate C0, add the diagonal Om0 for C0. */
   if (!eliminate_c) {
      for (int irow = nx0 + my0; irow < nx0 + my0 + mz0; ++irow) {
         jcolM_SC[nnzcount] = irow;
         ++nnzcount;
         krowM_SC[irow + 1] = krowM_SC[irow] + 1;
      }
   }

   /* Append the equality linking part and the mixed part. */
   for (int irow = row_offset_eq_border, ieq = 0; irow < row_offset_ineq_border; ++irow, ++ieq) {
      append_blocks_linking_row(linkStartBlockIdA, linkStartBlockLengthsA, twoLinkBlockStartA, borderstartEq, bordersizeEq, irow, ieq, blocks_start,
            blocks_end, nnzcount, jcolM_SC);

      append_blocks_mixed_linking_row(linkStartBlockIdA, linkStartBlockIdC, linkStartBlockLengthsA, linkStartBlockLengthsC, twoLinkBlockStartC,
            row_offset_ineq_border, bordersizeIneq, ieq, blocks_start, blocks_end, nnzcount, jcolM_SC);

      krowM_SC[irow + 1] = nnzcount;
   }

   /* Append the inequality linking part. */
   for (int irow = row_offset_ineq_border, iineq = 0; irow < row_offset_ineq_border + mzl; ++irow, ++iineq) {
      append_blocks_linking_row(linkStartBlockIdC, linkStartBlockLengthsC, twoLinkBlockStartC, borderstartIneq, bordersizeIneq, irow, iineq,
            blocks_start, blocks_end, nnzcount, jcolM_SC);

      krowM_SC[irow + 1] = nnzcount;
   }

   assert(krowM_SC[size_SC] == nnzcount);
   assert(nnzcount == nnz_SC);
   initDistMarker(blocks_start, blocks_end, eliminate_c);

   return std::make_unique<SparseSymmetricMatrix>(size_SC, nnzcount, krowM_SC, jcolM_SC, M_SC, 1, false);
}

/** Get a permutation vector for the linking variables that permutes all zero link variables to the back of the linking variable block. All other
 * linking variables are classified as global linking variables and will be moved into the dense layer of the hierarchical approach. Permutes
 * link_vars_n_blocks on exit. */
Permutation DistributedProblem::get0VarsLastGlobalsFirstPermutation(std::vector<int>& link_vars_n_blocks, int& n_globals) {
   const size_t n_link_vars = link_vars_n_blocks.size();
   n_globals = 0;

   if (n_link_vars == 0)
      return Permutation();

   Permutation permvec(n_link_vars, 0);

   int count = 0;
   int back_count = n_link_vars - 1;

   /* Iterate the linking variables, put zero linking variables from the back, globals from the front. */
   for (size_t i = 0; i < n_link_vars; ++i) {
      assert(count <= back_count);
      assert(link_vars_n_blocks[i] >= -1);

      /* We put global linking variables first, then linking variables that appear in 2 links and then 0link variables. */
      if (link_vars_n_blocks[i] > 0) {
         ++n_globals;
         permvec[count++] = i;
      }
      else if (link_vars_n_blocks[i] == 0) {
         permvec[back_count--] = i;
      }
   }

   /* Put linking variables that appear in 2 links after the globals. */
   for (size_t i = 0; i < n_link_vars; ++i) {
      if (link_vars_n_blocks[i] == -1) {
         assert(count <= back_count);
         permvec[count++] = i;
      }
   }

   assert(count == back_count + 1);
   permuteVector(permvec, link_vars_n_blocks);

   return permvec;
}

/** Get a permutation vector ordering all consecutive two block linking rows first, and all other linking constraints last. The two links are
 * ordered in ascending blockwise order starting with all two links linking block Bl_1 and Bl_2, and ending with all two-links linking Bl_n-1 and
 * Bl_n. Permutes linkStartBlockId and n_blocks_per_row on exit. */
Permutation DistributedProblem::getAscending2LinkFirstGlobalsLastPermutation(
      std::vector<int>& linkStartBlockId, std::vector<int>& n_blocks_per_row, size_t nBlocks, int& n_globals) {
   assert(linkStartBlockId.size() == n_blocks_per_row.size());
   const size_t n_links = linkStartBlockId.size();
   n_globals = 0;

   if (n_links == 0)
      return Permutation();

   Permutation permvec(n_links, 0);
   std::vector<int> w(nBlocks + 1, 0);

   /* Count the 2-links per block; two links with start block -1 are global linking constraints */
   for (size_t i = 0; i < n_links; ++i) {
      assert(-1 <= linkStartBlockId[i]);
      assert(linkStartBlockId[i] < int(nBlocks));

      w[linkStartBlockId[i] + 1]++;
   }

   /* Set w[i] to the amount of preceeding 2-links, so that w[i] is the start of the permuted 2-links starting in block i. */
   size_t n_two_links = 0;
   for (size_t i = 1; i <= nBlocks; ++i) {
      n_two_links += w[i];
      w[i] = n_two_links;
   }

   assert(n_two_links + w[0] == n_links);
   w[0] = 0; // former n non 2-links

   /* sort 2-links ascending to front */
   for (size_t i = 0; i < n_links; ++i) {
      /* index of 2_link_start of nBlocks if not a 2 link */
      const int two_link_start = (linkStartBlockId[i] >= 0) ? linkStartBlockId[i] : int(nBlocks);

      assert(w[two_link_start] <= int(n_links));
      assert(permvec[w[two_link_start]] == 0);

      permvec[w[two_link_start]] = i;

      /* move start of i-2-link block or the end of the global block if linkStartBlockId[i] == -1 */
      w[two_link_start]++;
   }

/* permvec now moves 2-links ascending and the rest to the end */
#ifndef NDEBUG
   for (size_t i = 1; i < n_two_links; i++)
      assert(linkStartBlockId[permvec[i - 1]] <= linkStartBlockId[permvec[i]]);
   for (size_t i = n_two_links; i < n_links; ++i)
      assert(linkStartBlockId[permvec[i]] == -1);
   assert(permutation_is_valid(permvec));
#endif

   permuteVector(permvec, n_blocks_per_row);
   permuteVector(permvec, linkStartBlockId);

   return permvec;
}

DistributedProblem::DistributedProblem(const DistributedTree* tree_, std::shared_ptr<Vector<double>> c_in,
   std::shared_ptr<SymmetricMatrix> Q_in, double objective_constant, std::shared_ptr<Vector<double>> xlow_in,
   std::shared_ptr<Vector<double>> ixlow_in, std::shared_ptr<Vector<double>> xupp_in,
   std::shared_ptr<Vector<double>> ixupp_in, std::shared_ptr<GeneralMatrix> A_in, std::shared_ptr<Vector<double>> bA_in,
   std::shared_ptr<GeneralMatrix> C_in, std::shared_ptr<Vector<double>> clow_in,
   std::shared_ptr<Vector<double>> iclow_in,
   std::shared_ptr<Vector<double>> cupp_in,
   std::shared_ptr<Vector<double>> icupp_in,
   bool add_children, bool is_hierarchy_root,
   bool is_hierarchy_inner_root, bool is_hierarchy_inner_leaf) :
   Problem(std::move(c_in), std::move(Q_in), objective_constant,
   std::move(xlow_in), std::move(ixlow_in),
   std::move(xupp_in), std::move(ixupp_in), std::move(A_in), std::move(bA_in), std::move(C_in), std::move(clow_in),
   std::move(iclow_in), std::move(cupp_in), std::move(icupp_in), nullptr), stochNode{tree_},
   is_hierarchy_root{is_hierarchy_root},
   is_hierarchy_inner_root{is_hierarchy_inner_root}, is_hierarchy_inner_leaf{is_hierarchy_inner_leaf} {

   if (add_children)
      createChildren();
}

void DistributedProblem::write_to_streamDense(std::ostream& out) const {
   const int myRank = PIPS_MPIgetRank(MPI_COMM_WORLD);

   if (myRank == 0)
      out << "A:\n";
   (*equality_jacobian).write_to_streamDense(out);
   if (myRank == 0)
      out << "C:\n";
   (*inequality_jacobian).write_to_streamDense(out);
   if (myRank == 0) {
      out << "obj:\n";
      if (objective_constant != 0.0)
         out << "const:" << objective_constant << '\n';
   }
   (*objective_gradient).write_to_stream(out);
   if (myRank == 0)
      out << "bA:\n";
   (*equality_rhs).write_to_stream(out);
   if (myRank == 0)
      out << "xupp:\n";
   (*primal_upper_bounds).write_to_stream(out);
   if (myRank == 0)
      out << "ixupp:\n";
   (*primal_upper_bound_indicators).write_to_stream(out);
   if (myRank == 0)
      out << "xlow:\n";
   (*primal_lower_bounds).write_to_stream(out);
   if (myRank == 0)
      out << "ixlow:\n";
   (*primal_lower_bound_indicators).write_to_stream(out);
   if (myRank == 0)
      out << "cupp:\n";
   (*inequality_upper_bounds).write_to_stream(out);
   if (myRank == 0)
      out << "icupp:\n";
   (*inequality_upper_bound_indicators).write_to_stream(out);
   if (myRank == 0)
      out << "clow:\n";
   (*inequality_lower_bounds).write_to_stream(out);
   if (myRank == 0)
      out << "iclow:\n";
   (*inequality_lower_bound_indicators).write_to_stream(out);
}

/** Deep clone the given problem and return an exact copy of it. For matrices with underlying SparesStorage (the lowest level spares matrix storage
 * in PIPS), if 'switch_to_dynamic_storage' is set, return a (deep) copy that uses SparseStorageDynamic instead. For dense underlying storages,
 * `switch_to_dynamic_storage` has no effect. */
std::unique_ptr<DistributedProblem> DistributedProblem::clone_full(bool switchToDynamicStorage) const {

   std::shared_ptr<SymmetricMatrix> Q_clone(dynamic_cast<const DistributedSymmetricMatrix&>(*hessian).clone_full(switchToDynamicStorage));
   std::shared_ptr<GeneralMatrix> A_clone(dynamic_cast<const DistributedMatrix&>(*equality_jacobian).clone_full(switchToDynamicStorage));
   std::shared_ptr<GeneralMatrix> C_clone(dynamic_cast<const DistributedMatrix&>(*inequality_jacobian).clone_full(switchToDynamicStorage));

   std::shared_ptr<DistributedVector<double>> c_clone(dynamic_cast<DistributedVector<double>*>(objective_gradient->clone_full()));
   std::shared_ptr<DistributedVector<double>> bA_clone(dynamic_cast<DistributedVector<double>*>(equality_rhs->clone_full()));
   std::shared_ptr<DistributedVector<double>> xupp_clone(dynamic_cast<DistributedVector<double>*>(primal_upper_bounds->clone_full()));
   std::shared_ptr<DistributedVector<double>> ixupp_clone(dynamic_cast<DistributedVector<double>*>(primal_upper_bound_indicators->clone_full()));
   std::shared_ptr<DistributedVector<double>> xlow_clone(dynamic_cast<DistributedVector<double>*>(primal_lower_bounds->clone_full()));
   std::shared_ptr<DistributedVector<double>> ixlow_clone(dynamic_cast<DistributedVector<double>*>(primal_lower_bound_indicators->clone_full()));
   std::shared_ptr<DistributedVector<double>> cupp_clone(dynamic_cast<DistributedVector<double>*>(inequality_upper_bounds->clone_full()));
   std::shared_ptr<DistributedVector<double>> icupp_clone(dynamic_cast<DistributedVector<double>*>(inequality_upper_bound_indicators->clone_full()));
   std::shared_ptr<DistributedVector<double>> clow_clone(dynamic_cast<DistributedVector<double>*>(inequality_lower_bounds->clone_full()));
   std::shared_ptr<DistributedVector<double>> iclow_clone(dynamic_cast<DistributedVector<double>*>(inequality_lower_bound_indicators->clone_full()));

   // TODO : tree is not actually cloned..
   const DistributedTree* tree_clone = stochNode;

   // TODO : proper copy ctor..
   return std::make_unique<DistributedProblem>(tree_clone, std::move(c_clone), std::move(Q_clone), objective_constant, std::move(xlow_clone),
         std::move(ixlow_clone), std::move(xupp_clone), std::move(ixupp_clone), std::move(A_clone), std::move(bA_clone), std::move(C_clone),
         std::move(clow_clone), std::move(iclow_clone), std::move(cupp_clone), std::move(icupp_clone));
}

void DistributedProblem::createChildren() {
   //follow the structure of one of the tree objects and create the same
   //structure for this class, and link this object with the corresponding
   //vectors and matrices
   auto& gSt = dynamic_cast<DistributedVector<double>&>(*objective_gradient);
   auto& QSt = dynamic_cast<DistributedSymmetricMatrix&>(*hessian);

   auto& xlowSt = dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds);
   auto& ixlowSt = dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators);
   auto& xuppSt = dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds);
   auto& ixuppSt = dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators);
   auto& ASt = dynamic_cast<DistributedMatrix&>(*equality_jacobian);
   auto& bASt = dynamic_cast<DistributedVector<double>&>(*equality_rhs);
   auto& CSt = dynamic_cast<DistributedMatrix&>(*inequality_jacobian);
   auto& clowSt = dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds);
   auto& iclowSt = dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators);
   auto& cuppSt = dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds);
   auto& icuppSt = dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators);

   for (size_t it = 0; it < gSt.children.size(); it++) {
      add_child(new DistributedProblem(stochNode->getChildren()[it].get(), gSt.children[it], QSt.children[it], objective_constant,
         xlowSt.children[it], ixlowSt.children[it],
         xuppSt.children[it], ixuppSt.children[it], ASt.children[it], bASt.children[it], CSt.children[it],
         clowSt.children[it],
         iclowSt.children[it], cuppSt.children[it], icuppSt.children[it]));
   }
}

void DistributedProblem::destroyChildren() {
   children.clear();
}

DistributedProblem* DistributedProblem::shaveBorderFromDataAndCreateNewTop(const DistributedTree& tree) {
   assert(tree.nChildren() == 1);
   std::unique_ptr<SymmetricMatrix> Q_hier(
      dynamic_cast<DistributedSymmetricMatrix&>(*hessian).raiseBorder(n_global_linking_vars));

   std::unique_ptr<BorderedMatrix> A_hier(
      dynamic_cast<DistributedMatrix&>(*equality_jacobian).raiseBorder(n_global_eq_linking_conss, n_global_linking_vars));
   if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL_MOVE_A0_TO_DENSE_LAYER")) {
      A_hier = std::make_unique<BorderedMatrixLiftedA0wrapper>(std::move(A_hier));
   }
   std::shared_ptr<GeneralMatrix> C_hier(
      dynamic_cast<DistributedMatrix&>(*inequality_jacobian).raiseBorder(n_global_ineq_linking_conss, n_global_linking_vars));

   /* we ordered global linking vars first and global linking rows to the end */
   std::shared_ptr<DistributedVector<double>> g_hier(
      dynamic_cast<DistributedVector<double>&>(*objective_gradient).raiseBorder(n_global_linking_vars, -1));
   std::shared_ptr<DistributedVector<double>> bux_hier(
      dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).raiseBorder(n_global_linking_vars, -1));
   std::shared_ptr<DistributedVector<double>> ixupp_hier(
      dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).raiseBorder(n_global_linking_vars, -1));
   std::shared_ptr<DistributedVector<double>> blx_hier(
      dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).raiseBorder(n_global_linking_vars, -1));
   std::shared_ptr<DistributedVector<double>> ixlow_hier(
      dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).raiseBorder(n_global_linking_vars, -1));

   std::shared_ptr<DistributedVector<double>> bA_hier(
      dynamic_cast<DistributedVector<double>&>(*equality_rhs).raiseBorder(-1, n_global_eq_linking_conss));
   if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL_MOVE_A0_TO_DENSE_LAYER")) {
      bA_hier->children[0]->move_first_to_parent();
   }

   std::shared_ptr<DistributedVector<double>> bu_hier(
      dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).raiseBorder(-1, n_global_ineq_linking_conss));
   std::shared_ptr<DistributedVector<double>> icupp_hier(
      dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).raiseBorder(-1, n_global_ineq_linking_conss));
   std::shared_ptr<DistributedVector<double>> bl_hier(
      dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).raiseBorder(-1, n_global_ineq_linking_conss));
   std::shared_ptr<DistributedVector<double>> iclow_hier(
      dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).raiseBorder(-1, n_global_ineq_linking_conss));

   // TODO what is this?
   //DistributedVector<double>* sc_hier = dynamic_cast<DistributedVector<double>&>(*sc).shaveBorder(-1);

   return new DistributedProblem(&tree, std::move(g_hier), std::move(Q_hier), objective_constant, std::move(blx_hier), std::move(ixlow_hier), std::move(bux_hier), std::move(ixupp_hier), std::move(A_hier), std::move(bA_hier), std::move(C_hier),
                  std::move(bl_hier), std::move(iclow_hier), std::move(bu_hier),
                  std::move(icupp_hier), false, true);
}

DistributedProblem* DistributedProblem::shaveDenseBorder(const DistributedTree& tree) {
   DistributedProblem* hierarchical_top = shaveBorderFromDataAndCreateNewTop(tree);

   const auto& ixlow = dynamic_cast<const DistributedVector<double>&>(*hierarchical_top->primal_lower_bound_indicators);
   const auto& ixupp = dynamic_cast<const DistributedVector<double>&>(*hierarchical_top->primal_upper_bound_indicators);
   assert(ixlow.first);
   assert(ixupp.first);
   number_primal_lower_bounds -= ixlow.first->number_nonzeros();
   number_primal_upper_bounds -= ixupp.first->number_nonzeros();

   const auto& iclow = dynamic_cast<const DistributedVector<double>&>(*hierarchical_top->inequality_lower_bound_indicators);
   const auto& icupp = dynamic_cast<const DistributedVector<double>&>(*hierarchical_top->inequality_upper_bound_indicators);
   assert(iclow.last);
   assert(icupp.last);
   number_inequality_lower_bounds -= iclow.last->number_nonzeros();
   number_inequality_upper_bounds -= icupp.last->number_nonzeros();

   nx = objective_gradient->length();
   my = equality_jacobian->n_rows();
   mz = inequality_jacobian->n_rows();

   /* adapt vectors and global link sizes - we pushed these up */

   /* global linking variables have been ordered to the front, global linking constraints to the end of the matrices */
   /* linking vars */
   hierarchical_top->n_blocks_per_link_var = this->n_blocks_per_link_var;
   this->n_blocks_per_link_var.erase(n_blocks_per_link_var.begin(),
      n_blocks_per_link_var.begin() + n_global_linking_vars);

   /* Amat linking cons */
   hierarchical_top->linkStartBlockIdA = this->linkStartBlockIdA;
   this->linkStartBlockIdA.erase(linkStartBlockIdA.end() - n_global_eq_linking_conss, linkStartBlockIdA.end());
   hierarchical_top->n_blocks_per_link_row_A = this->n_blocks_per_link_row_A;
   this->n_blocks_per_link_row_A.erase(n_blocks_per_link_row_A.end() - n_global_eq_linking_conss,
      n_blocks_per_link_row_A.end());

   /* Cmat linking cons */
   hierarchical_top->linkStartBlockIdC = this->linkStartBlockIdC;
   this->linkStartBlockIdC.erase(linkStartBlockIdC.end() - n_global_ineq_linking_conss, linkStartBlockIdC.end());
   hierarchical_top->n_blocks_per_link_row_C = this->n_blocks_per_link_row_C;
   this->n_blocks_per_link_row_C.erase(n_blocks_per_link_row_C.end() - n_global_ineq_linking_conss,
      n_blocks_per_link_row_C.end());

   assert(isSCrowLocal.empty());
   assert(isSCrowMyLocal.empty());

   hierarchical_top->n_global_eq_linking_conss = n_global_eq_linking_conss;
   this->n_global_eq_linking_conss = 0;

   hierarchical_top->n_global_ineq_linking_conss = n_global_ineq_linking_conss;
   this->n_global_ineq_linking_conss = 0;

   hierarchical_top->n_global_linking_vars = n_global_linking_vars;
   this->n_global_linking_vars = 0;

   hierarchical_top->useLinkStructure = false;

   hierarchical_top->children.push_back(this);
   stochNode = tree.getChildren()[0].get();

   return hierarchical_top;
}

Permutation
DistributedProblem::getChildLinkConsFirstOwnLinkConsLastPermutation(const std::vector<unsigned int>& map_block_subtree,
   const std::vector<int>& linkStartBlockId, int n_links_after_split) {
   /* assuming that global links have already been ordered last */
   Permutation perm(linkStartBlockId.size());

   assert(n_links_after_split >= 0);

#ifndef NDEBUG
   int last_map_block = -1;
#endif

   size_t pos_child_twolinks = 0;
   const auto end_child_twolinks = static_cast<size_t>(linkStartBlockId.size() - n_links_after_split);
   size_t pos_remaining_links = end_child_twolinks;

   for (size_t i = 0; i < linkStartBlockId.size(); ++i) {
      assert(last_map_block <= linkStartBlockId[i]);

      /* we arrived at the global links which will all stay at this node */
      if (linkStartBlockId[i] == -1) {
         assert(pos_child_twolinks == end_child_twolinks);
         perm[pos_remaining_links] = i;
         ++pos_remaining_links;
      } else {
         assert(0 <= linkStartBlockId[i]);
         const auto start_block_link_i = static_cast<size_t>(linkStartBlockId[i]);
         assert(start_block_link_i < map_block_subtree.size());

         if (start_block_link_i == map_block_subtree.size() - 1) {
            perm[pos_child_twolinks] = i;
            ++pos_child_twolinks;
         } else if (map_block_subtree[start_block_link_i] != map_block_subtree[start_block_link_i + 1]) {
            perm[pos_remaining_links] = i;
            ++pos_remaining_links;
         } else {
            assert(map_block_subtree[start_block_link_i] == map_block_subtree[start_block_link_i + 1]);
            perm[pos_child_twolinks] = i;
            ++pos_child_twolinks;
         }
      }
   }
   assert(pos_child_twolinks == end_child_twolinks);
   assert(pos_remaining_links == linkStartBlockId.size());
   assert(permutation_is_valid(perm));
   return perm;
}

void DistributedProblem::reorderLinkingConstraintsAccordingToSplit() {
   /* assert that distributed Schur complement has not yet been initialized */
   assert(isSCrowLocal.empty());
   assert(isSCrowMyLocal.empty());

   const std::vector<unsigned int>& map_block_subtree = dynamic_cast<const DistributedTreeCallbacks*>(stochNode)->getMapBlockSubTrees();

   Permutation perm_A = getChildLinkConsFirstOwnLinkConsLastPermutation(map_block_subtree, linkStartBlockIdA,
      stochNode->myl());
   Permutation perm_C = getChildLinkConsFirstOwnLinkConsLastPermutation(map_block_subtree, linkStartBlockIdC,
      stochNode->mzl());

   /* which blocks do the individual two-links start in */
   permuteLinkingCons(perm_A, perm_C);
   permuteLinkStructureDetection(perm_A, perm_C);
}

void DistributedProblem::addChildrenForSplit() {
   if (stochNode->isHierarchicalInnerLeaf())
      is_hierarchy_inner_leaf = true;
   else
      is_hierarchy_inner_root = true;

   assert(isSCrowLocal.empty());
   assert(isSCrowMyLocal.empty());

   const std::vector<unsigned int>& map_blocks_children = dynamic_cast<const DistributedTreeCallbacks*>(stochNode)->getMapBlockSubTrees();
   const unsigned int n_new_children = getNDistinctValues(map_blocks_children);

   const auto& tree = dynamic_cast<const DistributedTreeCallbacks&>(*stochNode);
   std::vector<DistributedProblem*> new_children(n_new_children);

   unsigned int childchild_pos{0};
   for (unsigned int i = 0; i < n_new_children; ++i) {
      std::shared_ptr<DistributedSymmetricMatrix> Q_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedSymmetricMatrix&>(*hessian).children[i]
         : dynamic_cast<DistributedSymmetricMatrix&>(*dynamic_cast<DistributedSymmetricMatrix&>(*hessian).diag).children[i];

      std::shared_ptr<DistributedMatrix> A_child = is_hierarchy_inner_root ? dynamic_cast<DistributedMatrix&>(*equality_jacobian).children[i]
         : dynamic_cast<DistributedMatrix&>(*dynamic_cast<DistributedMatrix&>(*equality_jacobian).Bmat).children[i];
      std::shared_ptr<DistributedMatrix> C_child = is_hierarchy_inner_root ? dynamic_cast<DistributedMatrix&>(*inequality_jacobian).children[i]
         : dynamic_cast<DistributedMatrix&>(*dynamic_cast<DistributedMatrix&>(*inequality_jacobian).Bmat).children[i];

      std::shared_ptr<DistributedVector<double>> g_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*objective_gradient).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*objective_gradient).first).children[i];
      std::shared_ptr<DistributedVector<double>> blx_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).first).children[i];
      std::shared_ptr<DistributedVector<double>> ixlow_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).first).children[i];
      std::shared_ptr<DistributedVector<double>> bux_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).first).children[i];
      std::shared_ptr<DistributedVector<double>> ixupp_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).first).children[i];

      std::shared_ptr<DistributedVector<double>> bA_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*equality_rhs).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*equality_rhs).first).children[i];

      std::shared_ptr<DistributedVector<double>> bl_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).first).children[i];
      std::shared_ptr<DistributedVector<double>> iclow_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).first).children[i];
      std::shared_ptr<DistributedVector<double>> bu_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).first).children[i];
      std::shared_ptr<DistributedVector<double>> icupp_child = is_hierarchy_inner_root
         ? dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).children[i]
         : dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).first).children[i];

      assert(dynamic_cast<const DistributedTreeCallbacks&>(*tree.getChildren()[i]).isHierarchicalInnerLeaf());
      const DistributedTree* tree_child = dynamic_cast<const DistributedTreeCallbacks&>(*tree.getChildren()[i]).getSubRoot();

      auto* child = new DistributedProblem(tree_child, g_child, Q_child, objective_constant, blx_child, ixlow_child, bux_child, ixupp_child,
         A_child, bA_child,
         C_child, bl_child, iclow_child, bu_child, icupp_child, false, false, false, true);
      new_children[i] = child;

      const int myl = tree_child->myl();
      const int mzl = tree_child->mzl();

      child->linkConsPermutationA.resize(myl);
      std::iota(child->linkConsPermutationA.begin(), child->linkConsPermutationA.end(), 0);

      child->linkConsPermutationC.resize(mzl);
      std::iota(child->linkConsPermutationC.begin(), child->linkConsPermutationC.end(), 0);

      /// A
      child->linkStartBlockIdA.insert(child->linkStartBlockIdA.begin(), linkStartBlockIdA.begin(),
         linkStartBlockIdA.begin() + myl);
      std::transform(child->linkStartBlockIdA.begin(), child->linkStartBlockIdA.end(), child->linkStartBlockIdA.begin(),
         [&childchild_pos](const int& a) { return a - childchild_pos; });

      child->n_blocks_per_link_row_A.insert(child->n_blocks_per_link_row_A.begin(), n_blocks_per_link_row_A.begin(),
         n_blocks_per_link_row_A.begin() + myl);
      n_blocks_per_link_row_A.erase(n_blocks_per_link_row_A.begin(), n_blocks_per_link_row_A.begin() + myl);

      /// C
      child->linkStartBlockIdC.insert(child->linkStartBlockIdC.begin(), linkStartBlockIdC.begin(),
         linkStartBlockIdC.begin() + mzl);
      std::transform(child->linkStartBlockIdC.begin(), child->linkStartBlockIdC.end(), child->linkStartBlockIdC.begin(),
         [&childchild_pos](const int& a) { return a - childchild_pos; });

      child->n_blocks_per_link_row_C.insert(child->n_blocks_per_link_row_C.begin(), n_blocks_per_link_row_C.begin(),
         n_blocks_per_link_row_C.begin() + mzl);
      n_blocks_per_link_row_C.erase(n_blocks_per_link_row_C.begin(), n_blocks_per_link_row_C.begin() + mzl);

      const int first_child = childchild_pos;
      while (childchild_pos < map_blocks_children.size() && map_blocks_children[childchild_pos] == i) {
         children[childchild_pos]->has_RAC = false;
         child->add_child(children[childchild_pos]);

         if (childchild_pos + 1 == map_blocks_children.size() || map_blocks_children[childchild_pos + 1] != i) {
            child->linkStartBlockLengthsA.push_back(0);
            child->linkStartBlockLengthsC.push_back(0);
         } else {
            child->linkStartBlockLengthsA.push_back(linkStartBlockLengthsA[childchild_pos]);
            linkStartBlockLengthsA[childchild_pos] = -20;

            child->linkStartBlockLengthsC.push_back(linkStartBlockLengthsC[childchild_pos]);
            linkStartBlockLengthsC[childchild_pos] = -20;
         }
         ++childchild_pos;
      }
      const int last_child = childchild_pos;

      int eq_to_erase{0};
      if (!linkStartBlockIdA.empty())
         while (first_child <= *(linkStartBlockIdA.begin() + eq_to_erase) &&
            *(linkStartBlockIdA.begin() + eq_to_erase) < last_child)
            ++eq_to_erase;

      int ineq_to_erase{0};
      if (!linkStartBlockIdC.empty())
         while (first_child <= *(linkStartBlockIdC.begin() + ineq_to_erase) &&
            *(linkStartBlockIdC.begin() + ineq_to_erase) < last_child)
            ++ineq_to_erase;
      assert(myl == 0 || myl == eq_to_erase);
      assert(mzl == 0 || mzl == ineq_to_erase);

      linkStartBlockIdA.erase(linkStartBlockIdA.begin(), linkStartBlockIdA.begin() + eq_to_erase);
      linkStartBlockIdC.erase(linkStartBlockIdC.begin(), linkStartBlockIdC.begin() + ineq_to_erase);

      assert(child->linkStartBlockLengthsA.size() == child->children.size());
      assert(child->linkStartBlockLengthsA.back() == 0);

      // Leaving child->linkVarsPermutation, child->n_blocks_per_link_var empty for now - not sure if ever needed

      child->useLinkStructure = true;
   }

   linkStartBlockLengthsA.erase(
      std::remove_if(linkStartBlockLengthsA.begin(), linkStartBlockLengthsA.end(), [](int a) { return a == -20; }),
      linkStartBlockLengthsA.end());

   linkStartBlockLengthsC.erase(
      std::remove_if(linkStartBlockLengthsC.begin(), linkStartBlockLengthsC.end(), [](int a) { return a == -20; }),
      linkStartBlockLengthsC.end());

   for (int& i : linkStartBlockIdA)
      if (i >= 0)
         i = map_blocks_children[i];

   for (int& i : linkStartBlockIdC)
      if (i >= 0)
         i = map_blocks_children[i];

   children.clear();
   children.insert(children.begin(), new_children.begin(), new_children.end());

   assert(linkStartBlockLengthsA.size() == linkStartBlockLengthsC.size());
   assert(linkStartBlockLengthsA.size() == new_children.size());
}

void DistributedProblem::splitData() {
   const std::vector<unsigned int>& map_block_subtree = dynamic_cast<const DistributedTreeCallbacks*>(stochNode)->getMapBlockSubTrees();
   const std::vector<MPI_Comm> child_comms = dynamic_cast<const DistributedTreeCallbacks*>(stochNode)->getChildComms();
   assert(child_comms.size() == getNDistinctValues(map_block_subtree));

   if (stochNode->isHierarchicalInnerLeaf()) {
      dynamic_cast<DistributedSymmetricMatrix&>(*dynamic_cast<DistributedSymmetricMatrix&>(*hessian).diag).splitMatrix(
         map_block_subtree, child_comms);
      dynamic_cast<DistributedMatrix&>(*dynamic_cast<DistributedMatrix&>(*equality_jacobian).Bmat).splitMatrix(linkStartBlockLengthsA,
         map_block_subtree, stochNode->myl(),
         child_comms);
      dynamic_cast<DistributedMatrix&>(*dynamic_cast<DistributedMatrix&>(*inequality_jacobian).Bmat).splitMatrix(linkStartBlockLengthsC,
         map_block_subtree, stochNode->mzl(),
         child_comms);

      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*objective_gradient).first).split(
         map_block_subtree, child_comms);

      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).first).split(
         map_block_subtree, child_comms);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).first).split(
         map_block_subtree, child_comms);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).first).split(
         map_block_subtree, child_comms);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).first).split(
         map_block_subtree, child_comms);

      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*equality_rhs).first).split(
         map_block_subtree, child_comms,
         linkStartBlockLengthsA, stochNode->myl());

      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).first).split(
         map_block_subtree, child_comms,
         linkStartBlockLengthsC, stochNode->mzl());
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).first).split(
         map_block_subtree, child_comms,
         linkStartBlockLengthsC, stochNode->mzl());
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).first).split(
         map_block_subtree, child_comms,
         linkStartBlockLengthsC, stochNode->mzl());
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).first).split(
         map_block_subtree, child_comms,
         linkStartBlockLengthsC, stochNode->mzl());
   } else {
      dynamic_cast<DistributedSymmetricMatrix&>(*hessian).splitMatrix(map_block_subtree, child_comms);
      dynamic_cast<DistributedMatrix&>(*equality_jacobian).splitMatrix(linkStartBlockLengthsA, map_block_subtree, stochNode->myl(),
         child_comms);
      dynamic_cast<DistributedMatrix&>(*inequality_jacobian).splitMatrix(linkStartBlockLengthsC, map_block_subtree, stochNode->mzl(),
         child_comms);

      dynamic_cast<DistributedVector<double>&>(*objective_gradient).split(map_block_subtree, child_comms);

      dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).split(map_block_subtree, child_comms);
      dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).split(map_block_subtree, child_comms);
      dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).split(map_block_subtree, child_comms);
      dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).split(map_block_subtree, child_comms);

      dynamic_cast<DistributedVector<double>&>(*equality_rhs).split(map_block_subtree, child_comms, linkStartBlockLengthsA,
         stochNode->myl());

      dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).split(map_block_subtree, child_comms, linkStartBlockLengthsC,
         stochNode->mzl());
      dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).split(map_block_subtree, child_comms, linkStartBlockLengthsC,
         stochNode->mzl());
      dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).split(map_block_subtree, child_comms, linkStartBlockLengthsC,
         stochNode->mzl());
      dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).split(map_block_subtree, child_comms, linkStartBlockLengthsC,
         stochNode->mzl());
   }
}

void DistributedProblem::recomputeSize() {
   dynamic_cast<DistributedSymmetricMatrix&>(*hessian).recomputeSize();
   dynamic_cast<DistributedMatrix&>(*equality_jacobian).recomputeSize();
   dynamic_cast<DistributedMatrix&>(*inequality_jacobian).recomputeSize();

   dynamic_cast<DistributedVector<double>&>(*objective_gradient).recomputeSize();

   dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).recomputeSize();
   dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).recomputeSize();
   dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).recomputeSize();
   dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).recomputeSize();

   dynamic_cast<DistributedVector<double>&>(*equality_rhs).recomputeSize();

   dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).recomputeSize();
   dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).recomputeSize();
   dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).recomputeSize();
   dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).recomputeSize();
}

void DistributedProblem::splitStringMatricesAccordingToSubtreeStructure() {
   assert(dynamic_cast<DistributedMatrix&>(*equality_jacobian).Blmat->is_a(kStripMatrix));
   assert(dynamic_cast<DistributedMatrix&>(*inequality_jacobian).Blmat->is_a(kStripMatrix));
   auto& Blmat = dynamic_cast<StripMatrix&>(*dynamic_cast<DistributedMatrix&>(*equality_jacobian).Blmat);
   auto& Dlmat = dynamic_cast<StripMatrix&>(*dynamic_cast<DistributedMatrix&>(*inequality_jacobian).Blmat);

   if (stochNode->getCommWorkers() == MPI_COMM_NULL) {
      assert(Blmat.is_a(kStringGenDummyMatrix));
      assert(Dlmat.is_a(kStringGenDummyMatrix));
      return;
   }

   Blmat.splitAlongTree(dynamic_cast<const DistributedTreeCallbacks&>(*stochNode));
   Dlmat.splitAlongTree(dynamic_cast<const DistributedTreeCallbacks&>(*stochNode));

   assert(children.size() == Blmat.children.size());
   assert(children.size() == Dlmat.children.size());
}


void DistributedProblem::splitDataAndAddAsChildLayer() {
   splitData();
   addChildrenForSplit();
}

void DistributedProblem::splitDataAccordingToTree() {
   /* we came to a leaf and stop here */
   if (!stochNode->isHierarchicalInnerRoot() && !stochNode->isHierarchicalInnerLeaf())
      return;

   reorderLinkingConstraintsAccordingToSplit();
   splitDataAndAddAsChildLayer();
}

void DistributedProblem::permuteLinkStructureDetection(const Permutation& perm_A, const Permutation& perm_C) {
   assert(isSCrowLocal.empty());
   assert(isSCrowMyLocal.empty());

   permuteVector(perm_A, linkStartBlockIdA);
   permuteVector(perm_A, n_blocks_per_link_row_A);

   permuteVector(perm_C, linkStartBlockIdC);
   permuteVector(perm_C, n_blocks_per_link_row_C);

   permuteVector(perm_A, linkConsPermutationA);
   permuteVector(perm_C, linkConsPermutationC);
}

void DistributedProblem::permuteLinkingCons(const Permutation& permA, const Permutation& permC) {
   assert(permutation_is_valid(permA));
   assert(permutation_is_valid(permC));
   assert(!is_hierarchy_root);

   if (stochNode->isHierarchicalInnerLeaf()) {
      dynamic_cast<DistributedMatrix&>(*dynamic_cast<DistributedMatrix&>(*equality_jacobian).Bmat).permuteLinkingCons(permA);
      dynamic_cast<DistributedMatrix&>(*dynamic_cast<DistributedMatrix&>(*inequality_jacobian).Bmat).permuteLinkingCons(permC);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*equality_rhs).first).permuteLinkingEntries(
         permA);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).first).permuteLinkingEntries(
         permC);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).first).permuteLinkingEntries(
         permC);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).first).permuteLinkingEntries(
         permC);
      dynamic_cast<DistributedVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).first).permuteLinkingEntries(
         permC);
   } else {
      dynamic_cast<DistributedMatrix&>(*equality_jacobian).permuteLinkingCons(permA);
      dynamic_cast<DistributedMatrix&>(*inequality_jacobian).permuteLinkingCons(permC);
      dynamic_cast<DistributedVector<double>&>(*equality_rhs).permuteLinkingEntries(permA);
      dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds).permuteLinkingEntries(permC);
      dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds).permuteLinkingEntries(permC);
      dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators).permuteLinkingEntries(permC);
      dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators).permuteLinkingEntries(permC);
   }
}

void DistributedProblem::permuteLinkingVars(const Permutation& perm) {
   assert(permutation_is_valid(linkVarsPermutation));
   assert(!is_hierarchy_root);

   dynamic_cast<DistributedMatrix&>(*equality_jacobian).permuteLinkingVars(perm);
   dynamic_cast<DistributedMatrix&>(*inequality_jacobian).permuteLinkingVars(perm);
   dynamic_cast<DistributedVector<double>&>(*objective_gradient).permuteVec0Entries(perm);
   dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds).permuteVec0Entries(perm);
   dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds).permuteVec0Entries(perm);
   dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators).permuteVec0Entries(perm);
   dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators).permuteVec0Entries(perm);
}

DistributedVariables*
DistributedProblem::getVarsUnperm(const Variables& vars, const Problem& unpermData_in) const {
   auto* unperm_vars = new DistributedVariables(dynamic_cast<const DistributedVariables&>(vars));
   const auto& unpermData = dynamic_cast<const DistributedProblem&>(unpermData_in);

   if (is_hierarchy_root)
      unperm_vars->collapseHierarchicalStructure(*this, unpermData.stochNode);

   unperm_vars->update_indicators(unpermData.primal_lower_bound_indicators, unpermData.primal_upper_bound_indicators,
      unpermData.inequality_lower_bound_indicators, unpermData.inequality_upper_bound_indicators);

   const Permutation perm_inv_link_vars = getLinkVarsPermInv();
   const Permutation perm_inv_link_cons_eq = getLinkConsEqPermInv();
   const Permutation perm_inv_link_cons_ineq = getLinkConsIneqPermInv();

   if (!perm_inv_link_vars.empty())
      unperm_vars->permuteVec0Entries(perm_inv_link_vars, true);

   if (!perm_inv_link_cons_eq.empty())
      unperm_vars->permuteEqLinkingEntries(perm_inv_link_cons_eq);

   if (!perm_inv_link_cons_ineq.empty())
      unperm_vars->permuteIneqLinkingEntries(perm_inv_link_cons_ineq, true);

   return unperm_vars;
}

DistributedResiduals*
DistributedProblem::getResidsUnperm(const Residuals& resids, const Problem& unpermData_in) const {
   auto* unperm_resids = new DistributedResiduals(dynamic_cast<const DistributedResiduals&>(resids));
   const auto& unpermData = dynamic_cast<const DistributedProblem&>(unpermData_in);

   if (is_hierarchy_root)
      unperm_resids->collapse_hierarchical_structure(*this, stochNode);

   unperm_resids->update_indicators(unpermData.primal_lower_bound_indicators, unpermData.primal_upper_bound_indicators,
      unpermData.inequality_lower_bound_indicators, unpermData.inequality_upper_bound_indicators);

   const Permutation perm_inv_link_vars = this->getLinkVarsPermInv();
   const Permutation perm_inv_link_cons_eq = this->getLinkConsEqPermInv();
   const Permutation perm_inv_link_cons_ineq = this->getLinkConsIneqPermInv();

   /* when using the hierarchical approach the unpermute is done in collapsHierarchicalStructure already */
   const bool do_not_permut_bounds = true;

   if (!perm_inv_link_vars.empty())
      unperm_resids->permute_vec_0_entries(perm_inv_link_vars, do_not_permut_bounds);

   if (!perm_inv_link_cons_eq.empty())
      unperm_resids->permute_eq_linking_entries(perm_inv_link_cons_eq);

   if (!perm_inv_link_cons_ineq.empty())
      unperm_resids->permute_ineq_linking_entries(perm_inv_link_cons_ineq, do_not_permut_bounds);

   return unperm_resids;
}

void DistributedProblem::removeN0LinkVarsIn2Links() {
   const auto& Astoch = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
   const auto& Cstoch = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);

   assert(static_cast<int>(n_blocks_per_link_var.size()) == getLocalnx());

   for (size_t i = 0; i < n_blocks_per_link_var.size(); ++i) {
      /* variable is n0LinkVar */
      if (n_blocks_per_link_var[i] == 0) {
         /// Blmat
         {
            const SparseMatrix& Blmat = dynamic_cast<SparseMatrix&>(*Astoch.Blmat).getTranspose();
            const int col_start_A = Blmat.krowM()[i];
            const int col_end_A = Blmat.krowM()[i + 1];

            for (int k = col_start_A; k < col_end_A; ++k) {
               const int row_for_col = Blmat.jcolM()[k];

               /* variable appears in a 2link */
               if (linkStartBlockIdA[row_for_col] >= 0) {
                  n_blocks_per_link_var[i] = -1;
                  --n0LinkVars;
                  break;
               }
            }
         }

         if (n_blocks_per_link_var[i] == -1)
            continue;

         /// Dlmat
         {
            const SparseMatrix& Dlmat = dynamic_cast<SparseMatrix&>(*Cstoch.Blmat).getTranspose();
            const int col_start_C = Dlmat.krowM()[i];
            const int col_end_C = Dlmat.krowM()[i + 1];

            for (int k = col_start_C; k < col_end_C; ++k) {
               const int row_for_col = Dlmat.jcolM()[k];

               /* variable appears in a 2link */
               if (linkStartBlockIdC[row_for_col] >= 0) {
                  n_blocks_per_link_var[i] = -1;
                  --n0LinkVars;
                  break;
               }
            }
         }
      }
   }

#ifndef NDEBUG
      int n0LinkVars_cpy = 0;
      for (int i : n_blocks_per_link_var) {
         if (i == 0)
            n0LinkVars_cpy++;
      }
      assert(n0LinkVars_cpy == n0LinkVars);
#endif
}

/* Initializes n_blocks_per_link_var. Counts for each linking variable the amount of blocks it appears in and stores this in n_blocks_per_link_var[i].
 */
void DistributedProblem::detect_zero_link_structure() {
   const auto& Astoch = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
   const auto& Cstoch = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);
   const int nx0 = getLocalnx();

   n_blocks_per_link_var = std::vector<int>(nx0, 0);
   Astoch.updateKLinkVarsCount(n_blocks_per_link_var);

   std::vector<int> tmp = std::vector<int>(nx0, 0);
   Cstoch.updateKLinkVarsCount(tmp);

   /* Add the two counts. */
   std::transform(n_blocks_per_link_var.begin(), n_blocks_per_link_var.end(), tmp.begin(),
      n_blocks_per_link_var.begin(), std::plus<int>());

   n0LinkVars = std::count_if(n_blocks_per_link_var.begin(), n_blocks_per_link_var.end(), [](int blocks) {
      return (blocks == 0);
   });

#ifndef NDEBUG
   int n0LinkVars_cpy = 0;
   for (int i : n_blocks_per_link_var) {
      if (i == 0)
         n0LinkVars_cpy++;
   }
   assert(n0LinkVars_cpy == n0LinkVars);
#endif
}

/* Detect the two link row structure of the problem. */
void DistributedProblem::detect_two_link_structure () {
   const auto& Astoch = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
   const auto& Cstoch = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);

   /* Initialize the linkStartBlock and n_blocks_per_link_row arrays. Get the start block for each consecutive two-link. Get the number of blocks for
    * each linking row. */
   Astoch.get_two_link_start_blocks_and_block_counts(linkStartBlockIdA, n_blocks_per_link_row_A);
   Cstoch.get_two_link_start_blocks_and_block_counts(linkStartBlockIdC, n_blocks_per_link_row_C);

   /* Initialize the linkStartBlock arrays. Count how many 2 link rows start in which block. */
   linkStartBlockLengthsA = get2LinkLengthsVec(linkStartBlockIdA, stochNode->nChildren());
   linkStartBlockLengthsC = get2LinkLengthsVec(linkStartBlockIdC, stochNode->nChildren());

   /* When using the hierarchical approach, we do not classify zero linking variables as zero links if they appear in a two link row as these two-link
    * rows might get permuted 'into' the problem. */
   if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL")) {
      removeN0LinkVarsIn2Links();
   }

#ifndef NDEBUG
   int n2LinksEq = std::count_if(linkStartBlockIdA.begin(), linkStartBlockIdA.end(), [](int blocks) {
      return (blocks >= 0);
   });

   int n2LinksIneq = std::count_if(linkStartBlockIdC.begin(), linkStartBlockIdC.end(), [](int blocks) {
      return (blocks >= 0);
   });
   assert(n2LinksEq == n2linkRowsEq());
   assert(n2LinksIneq == n2linkRowsIneq());
#endif
}

/** Detect structure in the Schur complement. This will determine whether or not the Schur complement can be treated as a dense or sparse matrix.
 *
 * Detects zero link variables, e.g., variables that only appear in B/D_0 and B/Dl_0 and two links, e.g.,
 * linking rows that are non-zero in Bl_i, Bl_i+1 and Bl_0 (or Dl) for exactly one i.
 *
 * Zero link variables will always be permuted to the back of the linking variable block. These appear sparse in the global Schur complement. If we
 * find sufficient 2-link structure, the Schur complement is assembled as a sparse matrix. */
void DistributedProblem::activateLinkStructureExploitation() {
   /* This detection must happen before the hierarchical splitting procedure is applied. */
   assert(!stochNode->isHierarchicalRoot());

   if (useLinkStructure)
      return;
   useLinkStructure = true;

   const int myrank = PIPS_MPIgetRank(MPI_COMM_WORLD);

   /* First, detect zero linking variables. This is needed for the hierarchical approach and its two-link permutation. */
   detect_zero_link_structure();

   /* Don't attempt to use linking structure when there actually is no linking constraints */
   if (stochNode->myl() == 0 && stochNode->mzl() == 0) {
      if (pipsipmpp_options::get_bool_parameter("HIERARCHICAL")) {
         if (myrank == 0)
            std::cout << "No linking constraints found - hierarchical approach cannot be used.\n";
         MPI_Abort(MPI_COMM_WORLD, -1);
      }

      if (n0LinkVars == 0) {
         useLinkStructure = false;
         if (myrank == 0)
            std::cout << "No linking constraints and no zero linking variables detected; will not exploit linking structure for a sparse Schur "
                         "complement.\n";
         return;
      }
   }

   detect_two_link_structure();
   assert(linkStartBlockIdA.size() == unsigned(stochNode->myl()));
   assert(linkStartBlockIdC.size() == unsigned(stochNode->mzl()));

   printLinkConsStats();
   /* Print the linking variable stats after the two link detection as this might change the number of zero link variables when running the
   * hierarchical appraoch. */
   printLinkVarsStats();

   /** Decide whether or not it is worth it to treat the Schur complement as a sparse matrix. */
   // TODO: improve this criterion and compute the expected number of nonzeros in the Schur complement?
   const int nx0 = getLocalnx();
   const int n2LinksEq = n2linkRowsEq();
   const int n2LinksIneq = n2linkRowsIneq();

   const double ratio =
         (n2LinksEq + n2LinksIneq + n0LinkVars) / double(linkStartBlockIdA.size() + linkStartBlockIdC.size() + n_blocks_per_link_var.size());
   if (myrank == 0) {
      std::cout << "number of 0-link variables: " << n0LinkVars << " (out of " << nx0 << " link variables)\n";
      std::cout << "number of equality 2-links: " << n2LinksEq << " (out of " << linkStartBlockIdA.size() << " equalities)\n";
      std::cout << "number of inequality 2-links: " << n2LinksIneq << " (out of " << linkStartBlockIdC.size() << " inequalities)\n";
      std::cout << "ratio: " << ratio << "\n";
   }

   if (!pipsipmpp_options::get_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS") &&
         !pipsipmpp_options::get_bool_parameter("HIERARCHICAL")) {
      if (ratio < minStructuredLinksRatio) {
         if (myrank == 0)
            std::cout << "not enough linking structure found ( required ratio : " << minStructuredLinksRatio << ")\n";
         useLinkStructure = false;
      }
   }

   /* Build the variable and linking row permutations and permute the problem. */
   if (useLinkStructure) {
      assert(linkConsPermutationA.empty());
      assert(linkConsPermutationC.empty());
      linkConsPermutationA =
            getAscending2LinkFirstGlobalsLastPermutation(linkStartBlockIdA, n_blocks_per_link_row_A, children.size(), n_global_eq_linking_conss);
      linkConsPermutationC =
            getAscending2LinkFirstGlobalsLastPermutation(linkStartBlockIdC, n_blocks_per_link_row_C, children.size(), n_global_ineq_linking_conss);

      permuteLinkingCons(linkConsPermutationA, linkConsPermutationC);
   }

   assert(linkVarsPermutation.empty());
   linkVarsPermutation = get0VarsLastGlobalsFirstPermutation(n_blocks_per_link_var, n_global_linking_vars);

   permuteLinkingVars(linkVarsPermutation);
}

void DistributedProblem::add_child(DistributedProblem* child) {
   children.push_back(child);
}

double DistributedProblem::evaluate_objective(const Variables& variables) const {
   std::unique_ptr<Vector<double> > temp(objective_gradient->clone_full());

   this->hessian_multiplication(1.0, *temp, 0.5, *variables.primals);
   return temp->dotProductWith(*variables.primals) + objective_constant;
}

void DistributedProblem::printLinkVarsStats() {
   assert(!is_hierarchy_inner_leaf && !is_hierarchy_inner_root && !is_hierarchy_root);
   int n = getLocalnx();

   std::vector<int> linkCountA(n, 0);
   std::vector<int> linkCountC(n, 0);
   std::vector<int> linkCount0(n, 0);
   std::vector<int> linkCountLC(n, 0);

   auto& Astoch = dynamic_cast<DistributedMatrix&>(*equality_jacobian);
   auto& Cstoch = dynamic_cast<DistributedMatrix&>(*inequality_jacobian);

   Astoch.updateKLinkVarsCount(linkCountA);
   Cstoch.updateKLinkVarsCount(linkCountC);

   dynamic_cast<SparseMatrix&>(*Astoch.Bmat).getTranspose().updateNonEmptyRowsCount(linkCount0);
   dynamic_cast<SparseMatrix&>(*Astoch.Bmat).deleteTransposed();
   dynamic_cast<SparseMatrix&>(*Cstoch.Bmat).getTranspose().updateNonEmptyRowsCount(linkCount0);
   dynamic_cast<SparseMatrix&>(*Cstoch.Bmat).deleteTransposed();

   if (Astoch.Blmat) {
      dynamic_cast<SparseMatrix&>(*Astoch.Blmat).getTranspose().updateNonEmptyRowsCount(linkCountLC);
      dynamic_cast<SparseMatrix&>(*Astoch.Blmat).deleteTransposed();
   }

   if (Cstoch.Blmat) {
      dynamic_cast<SparseMatrix&>(*Cstoch.Blmat).getTranspose().updateNonEmptyRowsCount(linkCountLC);
      dynamic_cast<SparseMatrix&>(*Cstoch.Blmat).deleteTransposed();
   }

   const int rank = PIPS_MPIgetRank();

   if (rank == 0) {
      std::vector<int> linkSizes(nLinkStats, 0);

      int count0 = 0;
      int countLC = 0;
      int count0LC = 0;

      for (int i = 0; i < n; i++) {
         const int linkCountAB = linkCountA[i] + linkCountC[i];
         assert(linkCountAB >= 0 && linkCount0[i] >= 0 && linkCountLC[i] >= 0);
         assert(linkCount0[i] <= 2 && linkCountLC[i] <= 2);

         if (linkCountAB < nLinkStats)
            linkSizes[size_t(linkCountAB)]++;

         if (linkCountAB == 0 && linkCountLC[i] == 0 && linkCount0[i] != 0)
            count0++;

         if (linkCountAB == 0 && linkCount0[i] == 0 && linkCountLC[i] != 0)
            countLC++;

         if (linkCountAB == 0 && (linkCount0[i] != 0 || linkCountLC[i] != 0))
            count0LC++;
      }


      int nlocal = 0;
      for (int i = 0; i < nLinkStats; i++)
         if (linkSizes[i] != 0) {
            nlocal += linkSizes[i];
            std::cout << "---" << i << "-link vars: " << linkSizes[i] << "\n";
         }

      assert(n - nlocal >= 0);
      std::cout << "---total linking variables: " << n << " (global: " << n - nlocal << ")\n";

      std::cout << "   Block0 exclusive vars " << count0 << "\n";
      std::cout << "   LC exclusive vars " << countLC << "\n";
      std::cout << "   Block0 or LC vars " << count0LC << "\n";
   }
}

void DistributedProblem::printLinkConsStats() {
   int myl = getLocalmyl();
   int mzl = getLocalmzl();

   int rank;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);

   if (myl > 0) {
      if (rank == 0) {
         std::vector<int> linkSizes(nLinkStats, 0);

         for (int i = 0; i < myl; i++)
            if (n_blocks_per_link_row_A[i] < nLinkStats) {
               assert(n_blocks_per_link_row_A[i] >= 0);
               linkSizes[size_t(n_blocks_per_link_row_A[i])]++;
            }

         int nlocal = 0;
         for (int i = 0; i < nLinkStats; i++)
            if (linkSizes[i] != 0) {
               nlocal += linkSizes[i];
               std::cout << "---equality " << i << "-link cons: " << linkSizes[i] << "\n";
            }
         std::cout << "---total equality linking constraints: " << myl << " (global: " << myl - nlocal << ")\n";

      }
   } else if (rank == 0)
      std::cout << "---total equality linking constraints: 0\n";


   if (mzl > 0) {
      if (rank == 0) {
         std::vector<int> linkSizes(nLinkStats, 0);

         for (int i = 0; i < mzl; i++)
            if (n_blocks_per_link_row_C[i] < nLinkStats) {
               assert(n_blocks_per_link_row_C[i] >= 0);
               linkSizes[size_t(n_blocks_per_link_row_C[i])]++;
            }

         int nlocal = 0;
         for (int i = 0; i < nLinkStats; i++)
            if (linkSizes[i] != 0) {
               nlocal += linkSizes[i];
               std::cout << "inequality " << i << "-link cons: " << linkSizes[i] << "\n";
            }
         std::cout << "---total inequality linking constraints: " << mzl << " (global: " << mzl - nlocal << ")\n";
      }
   } else if (rank == 0)
      std::cout << "---total inequality linking constraints: 0\n";
}

DistributedProblem::~DistributedProblem() {
   for (auto& it : children)
      delete it;
}

Permutation DistributedProblem::getLinkVarsPermInv() const {
   if (is_hierarchy_root)
      return this->children[0]->getLinkVarsPermInv();
   else
      return getInversePermutation(linkVarsPermutation);
}

Permutation DistributedProblem::getLinkConsEqPermInv() const {
   if (is_hierarchy_root)
      return this->children[0]->getLinkConsEqPermInv();
   else
      return getInversePermutation(linkConsPermutationA);
}

Permutation DistributedProblem::getLinkConsIneqPermInv() const {
   if (is_hierarchy_root)
      return this->children[0]->getLinkConsIneqPermInv();
   else
      return getInversePermutation(linkConsPermutationC);
}

int DistributedProblem::getLocalnx() const {
   return std::max(0, stochNode->nx());
}

int DistributedProblem::getLocalmy() const {
   return std::max(0, stochNode->my());
}

int DistributedProblem::getLocalmyl() const {
   return std::max(0, stochNode->myl());
}

int DistributedProblem::getLocalmz() const {
   return std::max(0, stochNode->mz());
}

int DistributedProblem::getLocalmzl() const {
   return std::max(0, stochNode->mzl());
}

void DistributedProblem::getLocalSizes(int& nx, int& my, int& mz, int& myl, int& mzl) const {
   nx = std::max(stochNode->nx(), 0);
   my = std::max(stochNode->my(), 0);
   mz = std::max(stochNode->mz(), 0);
   mzl = std::max(stochNode->mzl(), 0);
   myl = std::max(stochNode->myl(), 0);
}

void DistributedProblem::getLocalNnz(int& nnzQ, int& nnzB, int& nnzD) const {
   if (is_hierarchy_root || is_hierarchy_inner_root || is_hierarchy_inner_leaf)
      assert(0 && "TODO : implement");
   const auto& Qst = dynamic_cast<const DistributedSymmetricMatrix&>(*hessian);
   const auto& Ast = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
   const auto& Cst = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);

   nnzQ = dynamic_cast<const SparseSymmetricMatrix&>(*Qst.diag).getStorage().len + dynamic_cast<const SparseMatrix&>(*Qst.border).getStorage().len;
   nnzB = dynamic_cast<const SparseMatrix&>(*Ast.Bmat).getStorage().len;
   nnzD = dynamic_cast<const SparseMatrix&>(*Cst.Bmat).getStorage().len;
}

/** Returns the number of non-zeros allocated in the distributed Schur complement for the two-link blocks specified by blocksStart,..,blocksEnd. If
 * blocks_start == 0 and blocks_end == n_blocks, return the total allocated non-zero count of the (non-distributed) Schur complement.
 *
 *The system matrices are of the form
 *
 *  [ A0 A00                   ]    [ C0 C00                   ]
 *  [ A1  0  B1                ]    [ C1  0  D1                ]
 *  [ A2  0     B2             ]    [ C2  0     D2             ]
 *  [  .  .        .           ]    [  .  .        .           ]
 *  [  .  .           .        ]    [  .  .           .        ]
 *  [  .  .              .     ]    [  .  .              .     ]
 *  [ AN  0                 BN ]    [ CN  0                 DN ]
 *  [ F0 F00 F1 F2 .  .  .  FN ]    [ G0 G00 G1 G2 .  .  .  GN ]
 *
 *               [ Q0   0   A0T  C0T  F0T  G0T   ]
 *               [ 0   Q00  A00T C00T F00T G00T  ]
 * We set K_0 := [ A0  A00   0    0    0    0    ]
 *               [ C0  C00   0   Om0   0    0    ]
 *               [ F0  F00   0    0    0    0    ]
 *               [ G0  G00   0    0    0   OmN+1 ]
 *
 * Q00 and Q0 being diagonal matrices containing the primal diagonal (and, should we ever allow quadratic objectives again, the Q matrix).
 * The i-the Schur complement contribution of the i-th block can be computed using
 *
 *         [ Qi BiT DiT ]            [ Ki11 Ki12 Ki13 ]         [ 0  0 0 0 FiT GiT ]
 *  K_i := [ Bi  0   0  ], K_i^-1 := [ Ki21 Ki22 Ki23 ], L_i := [ Ai 0 0 0  0   0  ]
 *         [ Di  0  Omi ]            [ Ki31 Ki32 Ki33 ]         [ Ci 0 0 0  0   0  ]
 *
 * via
 *        [ 0  AiT CiT ]                                           [ 0  AiT CiT ]
 *        [ 0   0   0  ] [ Ki11 Ki12 Ki13 ] [ 0  0 0 0 FiT GiT ]   [ 0   0   0  ] [ Ki12 Ai + K13 Ci  0  0  0  Ki11 FiT  Ki11 GiT ]
 *        [ 0   0   0  ] [ Ki21 Ki22 Ki23 ] [ Ai 0 0 0  0   0  ] = [ 0   0   0  ] [ Ki22 Ai + K23 Ci  0  0  0  Ki21 FiT  Ki21 GiT ]
 *  Si := [ 0   0   0  ] [ Ki31 Ki32 Ki33 ] [ Ci 0 0 0  0   0  ]   [ 0   0   0  ] [ Ki32 Ai + K33 Ci  0  0  0  Ki31 FiT  Ki31 GiT ]
 *        [ Fi  0   0  ]                                           [ Fi  0   0  ]
 *        [ Gi  0   0  ]                                           [ Gi  0   0  ]
 *
 *        [ Xsymi  0  0  0    XiT FiT      XiT GiT   ]
 *        [   0    0  0  0       0            0      ]
 *        [   0    0  0  0       0            0      ]
 *      = [   0    0  0  0       0            0      ]
 *        [ Fi Xi  0  0  0  Fi Ki11 FiT  Fi Ki11 GiT ]
 *        [ Gi Xi  0  0  0  Gi Ki11 FiT  Gi Ki11 GiT ]
 *
 * with Xsymi := AiT Ki22 Ai + AiT Ki23 Ci + CiT Ki32 Ai + CiT Ki33 Ci (symmetric as Ki23 = Ki32)
 *         Xi := Ki12 Ai + Ki13 Ci
 *
 * Thus, the final Schur complement looks like
 *
 * [ Q0   0   A0T  C0T  F0T  G0T   ]       [ Xsymi  0  0  0    XiT FiT      XiT GiT   ]   [ x   0   A0T  C0T   x    x   ]
 * [ 0   Q00  A00T C00T F00T G00T  ]       [   0    0  0  0       0            0      ]   [ 0  Q00  A00T C00T F00T G00T ]
 * [ A0  A00   0    0    0    0    ]       [   0    0  0  0       0            0      ]   [ A0 A00   0    0    0    0   ]
 * [ C0  C00   0   Om0   0    0    ] - sum [   0    0  0  0       0            0      ] = [ C0 C00   0   Om0   0    0   ]
 * [ F0  F00   0    0    0    0    ]       [ Fi Xi  0  0  0  Fi Ki11 FiT  Fi Ki11 GiT ]   [ x  F00   0    0    x    x   ]
 * [ G0  G00   0    0    0   OmN+1 ]       [ Gi Xi  0  0  0  Gi Ki11 FiT  Gi Ki11 GiT ]   [ x  G00   0    0    x    x   ]
 *
 * where 'x' are nonempty (possibly dense) matrix blocks.
 *
 * For the (distributed) computation of the Schur Complement we only need to communicate
 *
 *       [ Xsymi    XiT FiT      XiT GiT   ]     [ Q0  F0T  G0T  ]   [  x   x   x ]
 * SUM_i [ Fi Xi  Fi Ki11 FiT  Fi Ki11 GiT ]  +  [ F0   0    0   ] = [  x   x   x ]
 *       [ Gi Xi  Gi Ki11 FiT  Gi Ki11 GiT ]     [ G0   0  OmN+1 ]   [  x   x   x ]
 *
 * The two link structure of the problem will be present in the x blocks. First, we observe that Fi are not completely dense everywhere. Rather, we
 * have permuted Fi to obtain
 *
 *   F1     F2        Fn-1    Fn
 *
 *  [Fl1] [Fl1']    [   0  ] [   0  ]    1
 *  [ 0 ] [Fl2 ] .. [   0  ] [   0  ]    2
 *  [ 0 ] [  0 ]    [   0  ] [   0  ]    3
 *    .      .         .         .       .
 *  [ 0 ] [  0 ]    [Fln-2'] [   0  ]   n-2
 *  [ 0 ] [  0 ] .. [ Fln-1] [Fln-1']   n-1
 *  [Fg1] [ Fg2]    [ Fgn-1] [  Fgn ]    n
 *
 *  Looking at F0T - sum_i=1..n XiT FiT (XiT GiT is treated analogously) where XiT is a dense matrix we get
 *
 *    X1T [Fl1T 0 0 .. 0 0 Fg1T] + X2T [Fl1'T Fl2T 0 .. 0 0 Fg2T] + .. + Xn-1T [0 0 0 .. Fln-2'T Fln-1T Fgn-1T] + XnT [0 0 0 .. 0 Fln-1'T FgnT]
 *
 *  = [x 0 0 .. 0 0 x] + [x x 0 .. 0 0 x ] + [0 0 0 .. x x x] + [0 0 0 .. 0 x x]
 *
 *  = [x x x .. x x x]
 *
 * which again is a fully dense matrix in the final Schur complement. However, when computing the Schur complement distributedly, each process only
 * computes its local linking structure leading to a partially dense system for a process owning Fi,..,Fj:
 *
 *    XiT [.. 0 Fli-1'T FliT 0 .. 0 Fgi] + .. + XjT [.. 0 Flj-1'T FljT 0 .. 0 Fgj]
 *
 *  = [.. 0 x x x x x x x x 0 .. 0 x ]
 *          ^             ^
 *         i-1            j
 * So, in the distributed case, we only allocate this subset of the (1,5) and (1,6) blocks. Looking at the (5,5) or (6,6) blocks, we can detect the
 * following structure:
 *
 *               [   .  ]                                         [  .            .                   .          . .          .        ]
 *               [   0  ]                                         [ .. 0          0                   0          0 ..         0        ]
 *               [Fli-1']                                         [ .. 0  Fli-1' Ki11 Fli-1'T  Fli-1' Ki11 FliT  0 .. Fli-1' Ki11 FgiT ] < i-1
 * Fi Ki11 FiT = [  Fli ] Ki11 [.. 0 Fli-1'T FliT 0 .. 0 FgiT ] = [ .. 0   Fli Ki11 Fli-1'T      Fli K11 FliT    0 ..   Fli Ki11 FgiT  ] < i
 *               [   0  ]                                         [ .. 0          0                   0          0 ..         0        ]
 *               [   .  ]                                         [  . .          .                   .          . .          .        ]
 *               [   0  ]                                         [ .  .          .                   .          . .  .       .        ]
 *               [  Fgi ]                                         [.   0     Fgi Ki11 Fli-1'T    Fgi Kii FliT    0 .    Fgi Ki11 FgiT  ]
 *                                                                                ^                   ^
 *                                                                               i-1                  i
 * The non-zero pattern associated with the local 2 links of block i, 0 < i < n-1 thus looks like
 *
 * [ 0  0                    0 ]
 * [ 0  0  0                 0 ]
 * [    0  x  x              x ]
 * [       x  x  x           x ]
 * [          x  x  0        x ]
 * [             0  0  0     0 ]
 * [                0  0  0  0 ]
 * [ 0  0  x  x  x  0  0  0  0 ]
 *            ^
 *            i
 *
 * So for the full sum_i Fi Ki11 FiT we get the following non-zero pattern:
 *
 *  [ x  x              x ]
 *  [ x  x  x           x ]
 *  [    x  x  x        x ]
 *  [       x  x  x     x ]
 *  [          x  x  x  x ]
 *  [             x  x  x ]
 *  [ x  x  x  x  x  x  x ]
 *    ^              ^  ^
 *    1             n-1 n
 *
 * Each diagonal block i has size rows(Fli) x rows(Fli), so is the square of the amount of local linking rows starting or ending in block i (this
 * includes block 1 which only has a starting contribution and block n-1 which only has a ending contribution). Each off diagonal block i (with i > 0)
 * has size rows(Fli-1') x rows(Fli) = rows(Fli-1) x rows(Fli).
 *
 * This structure also extends to the mixed block sum_i Fi Ki11 GiT, however here the sizes are given by rows(Fli) x rows(Gli) and rows(Fli-1) x
 * rows(Gli). In distributed mode again, we only store the subset of diagonal blocks associated with our process. For a process owning Fi,..,Fj we
 * get:
 *
 *    [ 0  0                          0 ]
 *    [ 0  .  .                       0 ]
 *    [    .  .  0                    0 ]
 *    [       .  x  x                 0 ]
 *    [          0  x  x              x ]
 *    [             x  x  x           x ]
 *    [                x  x  0        x ]
 *    [                   x  0  .     0 ]
 *    [                      0  .  .  0 ]
 *    [                         .  .  0 ]
 *    [ 0  0  0  0  x  x  x  0  0  0  0 ]
 *                  ^     ^
 *                  i     j
 *
 * Note that we only store the upper triangular half of the two diagonal structures.
 *
 * Apart from the extended linking structure detection, the final Schur complement system can be potentially shrunk by eliminating x4 via
 *
 *   x_4 = Om0^-1 ( b_4 - C0 x0 - C00 x00)
 *
 * and transforming
 *
 * [ Q0   0   A0T  C0T  F0T  G0T   ]
 * [ 0   Q00  A00T C00T F00T G00T  ]    [ Q0 - C0T Om0^-1 C0     -C0T Om0^-1 C00      A0T  F0T  G0T   ]
 * [ A0  A00   0    0    0    0    ]    [ -C00T Om0^-1 C0     Q00 - C00T Om0^-1 C00T  A00T F00T G00T  ]
 * [ C0  C00   0   Om0   0    0    ] to [        A0                   A00              0    0    0    ]
 * [ F0  F00   0    0    0    0    ]    [        F0                   F00              0    0    0    ]
 * [ G0  G00   0    0    0   OmN+1 ]    [        G0                   G00              0    0   OmN+1 ]
 *
 * in this system. For this elimination, we need to compute the sparsity pattern of C0T C00 and C00T C0; we dont care about the pattern of C0T C0 as
 * this gets added to the dense part of the Schur complement.
 */
int DistributedProblem::get_schur_complement_max_nnz(int blocks_start, int blocks_end, bool eliminate_c, const SparseSymmetricMatrix* CTDC) const {
   assert(!children.empty());
   assert(!is_hierarchy_root);

   const int n0 = getLocalnx();
   const int my = getLocalmy();
   const int mz = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();

   /* Compute the amount of two-links and dense linking rows that live on this process. This is given by the number of global linking rows minus the
    * number of local two links */
   const int myl_local = myl - get_n_two_links(linkStartBlockLengthsA) + get_n_two_links<false>(linkStartBlockLengthsA, blocks_start, blocks_end);
   const int mzl_local = mzl - get_n_two_links(linkStartBlockLengthsC) + get_n_two_links<false>(linkStartBlockLengthsC, blocks_start, blocks_end);

   assert_if_then(blocks_start == 0 && blocks_end == static_cast<int>(linkStartBlockLengthsA.size()), myl_local == myl);
   assert_if_then(blocks_start == 0 && blocks_end == static_cast<int>(linkStartBlockLengthsC.size()), mzl_local == mzl);

#ifndef NDEBUG
 if (!is_hierarchy_inner_leaf) {
      const auto [mB, nB] = getLocalB().n_rows_columns();
      assert((mB == my || my == 0) && nB == n0);
   }
   else {
      assert(my == 0);
      assert(n0 == 0);
   }
#endif

   const int n_true_link_vars = n0 - n0LinkVars;
   int64_t nnz = 0;

   assert(n0 >= n0LinkVars);

   /* For eliminate_c we have
    *
    *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
    *   [ 0            0              0    0    0   ]
    *   [ 0            0              0    x    x   ]
    *   [ 0            0              0    0    x   ]
    *
    * or we create the non-augmented version
    *
    *   [ x   0   A0T  C0T   x    x   ]
    *   [ 0  Q00  A00T C00T F00T G00T ]
    *   [ 0   0    0    0    0    0   ]
    *   [ 0   0    0   Om0   0    0   ]
    *   [ 0   0    0    0    x    x   ]
    *   [ 0   0    0    0    0    x   ]
    *
    */

   /* x and diagonal Q00; the diagonal will be added in either case, we skip diagonal entries when adding the CTDC part as we cannot assume that CTDC
    * has its diagonal set. */
   nnz += nnzTriangular(n_true_link_vars);
   nnz += n0LinkVars;

   if (eliminate_c) {
      /* -C0T Om0^-1 C00 */
      for (int irow = 0; irow < n_true_link_vars; ++irow) {
         const int irow_beg = CTDC->krowM()[irow];
         const int irow_end = CTDC->krowM()[irow + 1];

         /* We need to find the first entry in each row with column index >= n_true_link_vars. */
         const int len = get_nnz_row_sparse_starting_from_col(irow_beg, irow_end, n_true_link_vars, CTDC->jcolM());
         nnz += len;
      }

      /* Q00 - C00T Om0^-1 C00T; we already added the diagonal , so we skip it in the loop below. */
      for (int irow = n_true_link_vars; irow < n0; ++irow) {
         const int irow_beg = CTDC->krowM()[irow];
         const int irow_end = CTDC->krowM()[irow + 1];

         /* We need to find the first entry in each row with column index >= irow + 1 (we already added the diagonal). */
         const int len = get_nnz_row_sparse_starting_from_col(irow_beg, irow_end, irow + 1, CTDC->jcolM());
         nnz += len;
      }
   }

   /* Add B_0 (or A_0, depending on the notation). */
   if (my > 0) {
      nnz += getLocalB().numberOfNonZeros();

      /* (empty) diagonal */
      nnz += my;
   }

   /* Add D_0 (or C_0, depending on the notation). */
   if (!eliminate_c && mz > 0) {
      nnz += getLocalD().numberOfNonZeros();
      /* diagonal */
      nnz += mz;
   }

   /* X1iT FiT */
   nnz += myl_local * n_true_link_vars;
   /* X1iT GiT */
   nnz += mzl_local * n_true_link_vars;

   // add linking equality parts
   nnz += get_nonzeros_in_linking_part(linkStartBlockIdA.size(), linkStartBlockLengthsA, blocks_start, blocks_end);

   // add linking inequality parts
   nnz += get_nonzeros_in_linking_part(linkStartBlockIdC.size(), linkStartBlockLengthsC, blocks_start, blocks_end);

   // add linking mixed parts
   nnz += get_nonzeros_in_mixed_linking_part(
         linkStartBlockIdA.size(), linkStartBlockIdC.size(), linkStartBlockLengthsA, linkStartBlockLengthsC, blocks_start, blocks_end);

   /* Add nonzeros for F00 and G00. */
   if (myl > 0) {
      const SparseMatrix& Ft = getLocalF().getTranspose();
      const int* startRowFtrans = Ft.krowM();
      nnz += startRowFtrans[n0] - startRowFtrans[n_true_link_vars];
   }

   if (mzl > 0) {
      const SparseMatrix& Gt = getLocalG().getTranspose();
      const int* startRowGtrans = Gt.krowM();
      nnz += startRowGtrans[n0] - startRowGtrans[n_true_link_vars];
   }

   return nnz;
}

const SparseSymmetricMatrix& DistributedProblem::getLocalQ() const {
   if(is_hierarchy_root) {
      const auto& Q_bordered = dynamic_cast<const BorderedSymmetricMatrix&>(*hessian);
      return dynamic_cast<const SparseSymmetricMatrix&>(*Q_bordered.top_left_block);
   } else if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      const auto& Q_distributed = dynamic_cast<const DistributedSymmetricMatrix&>(*hessian);
      assert(Q_distributed.diag->is_a(kStochSymMatrix));
      return dynamic_cast<SparseSymmetricMatrix&>(*dynamic_cast<DistributedSymmetricMatrix&>(*Q_distributed.diag).diag);
   } else {
      const auto& Q_distributed = dynamic_cast<const DistributedSymmetricMatrix&>(*hessian);
      assert(Q_distributed.diag->is_a(kSparseSymMatrix));
      return dynamic_cast<SparseSymmetricMatrix&>(*Q_distributed.diag);
   }
}

const SparseMatrix& DistributedProblem::getLocalCrossHessian() const {
   auto& Qst = dynamic_cast<const DistributedSymmetricMatrix&>(*hessian);
   assert(!is_hierarchy_inner_root && !is_hierarchy_root && !is_hierarchy_inner_leaf);

   return dynamic_cast<const SparseMatrix&>(*Qst.border);
}

// T_i x_0 + W_i x_i = b_i

// This is T_i
const SparseMatrix& DistributedProblem::getLocalA() const {
   assert(!is_hierarchy_root);

   if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      const auto& A_distributed = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
      assert(A_distributed.Amat->is_a(kDistributedMatrix));
      return dynamic_cast<const SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*A_distributed.Amat).Amat);
   } else {
      const auto& A_distributed = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
      assert(A_distributed.Amat->is_a(kSparseGenMatrix));
      return dynamic_cast<const SparseMatrix&>(*A_distributed.Amat);
   }
}

// This is W_i:
const SparseMatrix& DistributedProblem::getLocalB() const {
   if (is_hierarchy_root) {
      const auto& A_bordered = dynamic_cast<const BorderedMatrix&>(*equality_jacobian);
      return dynamic_cast<const SparseMatrix&>(*A_bordered.border_left->first);
   } else if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      auto& A_distributed = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
      assert(A_distributed.Bmat->is_a(kDistributedMatrix));
      return dynamic_cast<const SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*A_distributed.Bmat).Bmat);
   } else {
      auto& A_distributed = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
      assert(A_distributed.Bmat->is_a(kSparseGenMatrix));
      return dynamic_cast<const SparseMatrix&>(*A_distributed.Bmat);
   }
}

// This is F_i (linking equality matrix):
const SparseMatrix& DistributedProblem::getLocalF() const {
   if (is_hierarchy_root) {
      const auto& A_bordered = dynamic_cast<const BorderedMatrix&>(*equality_jacobian);
      return dynamic_cast<const SparseMatrix&>(*A_bordered.bottom_left_block);
   } else if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      const auto& A_distributed = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
      assert(A_distributed.Bmat->is_a(kDistributedMatrix));
      return dynamic_cast<const SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*A_distributed.Bmat).Blmat);
   } else {
      const auto& A_distributed = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);
      assert(A_distributed.Blmat->is_a(kSparseGenMatrix));
      return dynamic_cast<const SparseMatrix&>(*A_distributed.Blmat);
   }
}

const StripMatrix& DistributedProblem::getLocalFBorder() const {
   assert(is_hierarchy_inner_leaf);
   auto& Ast = dynamic_cast<const DistributedMatrix&>(*equality_jacobian);

   assert(Ast.Blmat->is_a(kStripMatrix));
   return dynamic_cast<const StripMatrix&>(*Ast.Blmat);
}

const StripMatrix& DistributedProblem::getLocalGBorder() const {
   assert(is_hierarchy_inner_leaf);
   auto& Cst = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);

   assert(Cst.Blmat->is_a(kStripMatrix));
   return dynamic_cast<const StripMatrix&>(*Cst.Blmat);
}

// low_i <= C_i x_0 + D_i x_i <= upp_i

// This is C_i
const SparseMatrix& DistributedProblem::getLocalC() const {
   assert(!is_hierarchy_root);
   auto& Cst = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);

   if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      assert(Cst.Amat->is_a(kDistributedMatrix));
      return dynamic_cast<const SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*Cst.Amat).Amat);
   } else {
      assert(Cst.Amat->is_a(kSparseGenMatrix));
      return dynamic_cast<const SparseMatrix&>(*Cst.Amat);
   }
}

// This is D_i
const SparseMatrix& DistributedProblem::getLocalD() const {
   assert(!is_hierarchy_root);
   auto& Cst = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);

   if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      assert(Cst.Bmat->is_a(kDistributedMatrix));
      return dynamic_cast<const SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*Cst.Bmat).Bmat);
   } else {
      assert(Cst.Bmat->is_a(kSparseGenMatrix));
      return dynamic_cast<const SparseMatrix&>(*Cst.Bmat);
   }

}

// This is G_i (linking inequality matrix):
const SparseMatrix& DistributedProblem::getLocalG() const {
   if (is_hierarchy_root) {
      const auto& C_bordered = dynamic_cast<const BorderedMatrix&>(*inequality_jacobian);
      return dynamic_cast<const SparseMatrix&>(*C_bordered.bottom_left_block);
   } else if (is_hierarchy_inner_leaf && stochNode->getCommWorkers() != MPI_COMM_NULL) {
      const auto& C_distributed = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);
      assert(C_distributed.Bmat->is_a(kDistributedMatrix));
      return dynamic_cast<const SparseMatrix&>(*dynamic_cast<const DistributedMatrix&>(*C_distributed.Bmat).Blmat);
   } else {
      const auto& C_distributed = dynamic_cast<const DistributedMatrix&>(*inequality_jacobian);
      assert(C_distributed.Blmat->is_a(kSparseGenMatrix));
      return dynamic_cast<const SparseMatrix&>(*C_distributed.Blmat);
   }
}

void
DistributedProblem::cleanUpPresolvedData(const DistributedVector<int>& rowNnzVecA, const DistributedVector<int>& rowNnzVecC,
   const DistributedVector<int>& colNnzVec) {
   auto& Q_stoch = dynamic_cast<DistributedSymmetricMatrix&>(*hessian);

   Q_stoch.init_static_storage_from_dynamic(colNnzVec);
   Q_stoch.free_dynamic_storage();
   Q_stoch.recomputeSize();

   // clean up equality system
   auto& A_stoch = dynamic_cast<DistributedMatrix&>(*equality_jacobian);
   auto& b_Astoch = dynamic_cast<DistributedVector<double>&>(*equality_rhs);

   A_stoch.initStaticStorageFromDynamic(rowNnzVecA, colNnzVec);
   A_stoch.freeDynamicStorage();
   A_stoch.recomputeSize();

   b_Astoch.removeEntries(rowNnzVecA);

   // clean up inequality system and x
   auto& C_stoch = dynamic_cast<DistributedMatrix&>(*inequality_jacobian);
   auto& g_stoch = dynamic_cast<DistributedVector<double>&>(*objective_gradient);

   auto& blx_stoch = dynamic_cast<DistributedVector<double>&>(*primal_lower_bounds);
   auto& ixlow_stoch = dynamic_cast<DistributedVector<double>&>(*primal_lower_bound_indicators);
   auto& bux_stoch = dynamic_cast<DistributedVector<double>&>(*primal_upper_bounds);
   auto& ixupp_stoch = dynamic_cast<DistributedVector<double>&>(*primal_upper_bound_indicators);

   auto& bl_stoch = dynamic_cast<DistributedVector<double>&>(*inequality_lower_bounds);
   auto& iclow_stoch = dynamic_cast<DistributedVector<double>&>(*inequality_lower_bound_indicators);
   auto& bu_stoch = dynamic_cast<DistributedVector<double>&>(*inequality_upper_bounds);
   auto& icupp_stoch = dynamic_cast<DistributedVector<double>&>(*inequality_upper_bound_indicators);

   C_stoch.initStaticStorageFromDynamic(rowNnzVecC, colNnzVec);
   C_stoch.freeDynamicStorage();
   C_stoch.recomputeSize();

   g_stoch.removeEntries(colNnzVec);

   blx_stoch.removeEntries(colNnzVec);
   ixlow_stoch.removeEntries(colNnzVec);
   bux_stoch.removeEntries(colNnzVec);
   ixupp_stoch.removeEntries(colNnzVec);

   bl_stoch.removeEntries(rowNnzVecC);
   iclow_stoch.removeEntries(rowNnzVecC);
   bu_stoch.removeEntries(rowNnzVecC);
   icupp_stoch.removeEntries(rowNnzVecC);

   nx = g_stoch.length();
   my = A_stoch.n_rows();
   mz = C_stoch.n_rows();

   number_primal_lower_bounds = ixlow_stoch.number_nonzeros();
   number_primal_upper_bounds = ixupp_stoch.number_nonzeros();
   number_inequality_lower_bounds = iclow_stoch.number_nonzeros();
   number_inequality_upper_bounds = icupp_stoch.number_nonzeros();
}

void DistributedProblem::initDistMarker(int blocksStart, int blocksEnd, bool eliminate_c) const {
   assert(isSCrowLocal.empty());
   assert(isSCrowMyLocal.empty());

   assert(blocksStart >= 0 && blocksStart < blocksEnd && blocksEnd <= int(linkStartBlockLengthsA.size()));

   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int mz0 = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();
   const int sizeSC = eliminate_c ? nx0 + my0 + myl + mzl : nx0 + my0 + mz0 + myl + mzl;

   assert(sizeSC > 0);

   isSCrowLocal.resize(sizeSC);
   isSCrowMyLocal.resize(sizeSC);

   for (int i = 0; i < nx0; i++) {
      isSCrowLocal[i] = false;
      isSCrowMyLocal[i] = false;
   }

   for (int i = nx0; i < nx0 + my0; i++) {
      isSCrowLocal[i] = false;
      isSCrowMyLocal[i] = false;
   }

   // equality linking
   const int offset_eq_link = eliminate_c ? nx0 + my0 : nx0 + my0 + mz0;
   for (int i = offset_eq_link, j = 0; i < offset_eq_link + myl; i++, j++) {
      assert(unsigned(j) < linkStartBlockIdA.size());
      const int block = linkStartBlockIdA[j];
      isSCrowLocal[i] = (block != -1);
      isSCrowMyLocal[i] = (block >= blocksStart && block < blocksEnd);
   }

   // inequality linking
   for (int i = offset_eq_link + myl, j = 0; i < offset_eq_link + myl + mzl; i++, j++) {
      assert(unsigned(j) < linkStartBlockIdC.size());
      const int block = linkStartBlockIdC[j];
      isSCrowLocal[i] = (block != -1);
      isSCrowMyLocal[i] = (block >= blocksStart && block < blocksEnd);
   }
}

const std::vector<bool>& DistributedProblem::getSCrowMarkerLocal() const {
   assert(!isSCrowLocal.empty());

   return isSCrowLocal;
}

const std::vector<bool>& DistributedProblem::getSCrowMarkerMyLocal() const {
   assert(!isSCrowMyLocal.empty());

   return isSCrowMyLocal;
}

int DistributedProblem::n2linkRowsEq() const {
   return n2linksRows(linkStartBlockLengthsA);
}

int DistributedProblem::n2linkRowsIneq() const {
   return n2linksRows(linkStartBlockLengthsC);
}

// is root node data of DistributedQP object same on all procs?
bool DistributedProblem::isRootNodeInSync() const {
   bool in_sync = true;

   /* matrix Q */
   // todo

   /* matrix A */
   if (!dynamic_cast<const DistributedMatrix&>(*equality_jacobian).isRootNodeInSync()) {
      std::cout << "ERROR: matrix A corrupted!\n";
      in_sync = false;
   }

   /* matrix C */
   if (!dynamic_cast<const DistributedMatrix&>(*inequality_jacobian).isRootNodeInSync()) {
      std::cout << "ERROR: matrix C corrupted!\n";
      in_sync = false;
   }

   /* objective g */
   if (!dynamic_cast<const DistributedVector<double>&>(*objective_gradient).isRootNodeInSync()) {
      std::cout << "ERROR: objective vector corrupted!\n";
      in_sync = false;
   }

   /* rhs equality bA */
   if (!dynamic_cast<const DistributedVector<double>&>(*equality_rhs).isRootNodeInSync()) {
      std::cout << "ERROR: rhs of A corrupted!\n";
      in_sync = false;
   }

   /* upper bounds x bux */
   if (!dynamic_cast<const DistributedVector<double>&>(*primal_upper_bounds).isRootNodeInSync()) {
      std::cout << "ERROR: upper bounds x corrupted!\n";
      in_sync = false;
   }

   /* index for upper bounds x ixupp */
   if (!dynamic_cast<const DistributedVector<double>&>(*primal_upper_bound_indicators).isRootNodeInSync()) {
      std::cout << "ERROR: index upper bounds x corrupted!\n";
      in_sync = false;
   }

   /* lower bounds x blx */
   if (!dynamic_cast<const DistributedVector<double>&>(*primal_lower_bounds).isRootNodeInSync()) {
      std::cout << "ERROR: lower bounds x corrupted!\n";
      in_sync = false;
   }

   /* index for lower bounds x ixlow */
   if (!dynamic_cast<const DistributedVector<double>&>(*primal_lower_bound_indicators).isRootNodeInSync()) {
      std::cout << "ERROR: index lower bounds x corrupted!\n";
      in_sync = false;
   }

   /* upper bounds C bu */
   if (!dynamic_cast<const DistributedVector<double>&>(*inequality_upper_bounds).isRootNodeInSync()) {
      std::cout << "ERROR: rhs C corrupted!\n";
      in_sync = false;
   }

   /* index upper bounds C icupp */
   if (!dynamic_cast<const DistributedVector<double>&>(*inequality_upper_bound_indicators).isRootNodeInSync()) {
      std::cout << "ERROR: index rhs C corrupted!\n";
      in_sync = false;
   }

   /* lower bounds C bl */
   if (!dynamic_cast<const DistributedVector<double>&>(*inequality_lower_bounds).isRootNodeInSync()) {
      std::cout << "ERROR: lower bounds C corrupted!\n";
      in_sync = false;
   }

   /* index for lower bounds C iclow */
   if (!dynamic_cast<const DistributedVector<double>&>(*inequality_lower_bound_indicators).isRootNodeInSync()) {
      std::cout << "ERROR: index lower bounds C corrupted!\n";
      in_sync = false;
   }

   /* scale sc */
   // todo

   return in_sync;
}

/** Write out the given distributed problem in .lp format. */
void DistributedProblem::write_lp_format(const std::string& out_file_name) const {
   if (PIPS_MPIgetDistributed()) {

      if (PIPS_MPIgetRank() == 0)
         printf("LP writer only available using one MPI process!\n");
      return;
   }

   std::ofstream out(out_file_name);

   if (!out.is_open()) {
      printf("Failed to open %s; not writing\n", out_file_name.c_str());
      return;
   }

   printf("Writing %s...\n", out_file_name.c_str());

   out << std::setprecision(15);
   out << "Minimize\n";

   write_lp_objective(out);

   out << "Subject To\n";

   dynamic_cast<const DistributedMatrix&>(*equality_jacobian)
         .write_lp_format(out, "=", dynamic_cast<const DistributedVector<double>*>(equality_rhs.get()), nullptr);
   dynamic_cast<const DistributedMatrix&>(*inequality_jacobian)
         .write_lp_format(out, "<=", dynamic_cast<const DistributedVector<double>*>(inequality_upper_bounds.get()),
               dynamic_cast<const DistributedVector<double>*>(inequality_upper_bound_indicators.get()));
   dynamic_cast<const DistributedMatrix&>(*inequality_jacobian)
         .write_lp_format(out, ">=", dynamic_cast<const DistributedVector<double>*>(inequality_lower_bounds.get()),
               dynamic_cast<const DistributedVector<double>*>(inequality_lower_bound_indicators.get()));
   out << "Bounds\n";

   write_lp_bounds(out);

   out << "End" << std::endl;
}

/** Write the objective vector to ostream out. */
void DistributedProblem::write_lp_objective(std::ostream& out) const {
   const auto& obj = dynamic_cast<const DistributedVector<double>&>(*objective_gradient);

   /* linking variable part */
   {
      const auto& obj_0 = dynamic_cast<const DenseVector<double>&>(*obj.first);

      for (int j_col = 0; j_col < obj_0.length(); ++j_col) {
         double coef = obj_0[j_col];

         if (coef != 0.0) {
            out << std::showpos << coef << std::noshowpos << " x_" << 0 << "_" << j_col << " ";
         }
      }
   }

   /* child variables */
   for (size_t child = 0; child < obj.children.size(); ++child) {
      const auto& obj_i = dynamic_cast<const DenseVector<double>&>(*(obj.children[child]->first));

      for (int j_col = 0; j_col < obj_i.length(); ++j_col) {
         double coef = obj_i[j_col];

         if (coef != 0.0) {
            out << std::showpos << coef << std::noshowpos << " x_" << child + 1 << "_" << j_col << " ";
         }
      }
   }

   /* Objective constant. */
   if (objective_constant != 0.0)
      out << std::showpos << objective_constant << std::noshowpos;
   out << "\n";
}

/** Write LP bounds section to out. */
void DistributedProblem::write_lp_bounds(std::ostream& out) const {
   const auto& i_low = dynamic_cast<const DistributedVector<double>&>(*primal_lower_bound_indicators);
   const auto& x_low = dynamic_cast<const DistributedVector<double>&>(*primal_lower_bounds);
   const auto& i_upp = dynamic_cast<const DistributedVector<double>&>(*primal_upper_bound_indicators);
   const auto& x_upp = dynamic_cast<const DistributedVector<double>&>(*primal_upper_bounds);

   /* linking variable part */
   {
      const auto& i_low_0 = dynamic_cast<const DenseVector<double>&>(*i_low.first);
      const auto& x_low_0 = dynamic_cast<const DenseVector<double>&>(*x_low.first);
      const auto& i_upp_0 = dynamic_cast<const DenseVector<double>&>(*i_upp.first);
      const auto& x_upp_0 = dynamic_cast<const DenseVector<double>&>(*x_upp.first);

      for (int j_col = 0; j_col < i_low_0.length(); ++j_col) {
         if (i_low_0[j_col] != 0.0 && x_low_0[j_col] == 0.0 && i_upp_0[j_col] == 0.0) // .lp-default lower and upper bounds
            continue;

         if (i_low_0[j_col] != 0.0)
            out << x_low_0[j_col] << " <= ";
         else
            out << "-Inf <= ";

         out << "x_" << 0 << "_" << j_col;

         if (i_upp_0[j_col] != 0.0)
            out << " <= " << x_upp_0[j_col];

         out << "\n";
      }
   }

   /* child variables */
   for (size_t child = 0; child < i_low.children.size(); ++child) {
      const auto& i_low_i = dynamic_cast<const DenseVector<double>&>(*i_low.children[child]->first);
      const auto& x_low_i = dynamic_cast<const DenseVector<double>&>(*x_low.children[child]->first);
      const auto& i_upp_i = dynamic_cast<const DenseVector<double>&>(*i_upp.children[child]->first);
      const auto& x_upp_i = dynamic_cast<const DenseVector<double>&>(*x_upp.children[child]->first);

      for (int j_col = 0; j_col < i_low_i.length(); ++j_col) {
         if (i_low_i[j_col] != 0.0 && x_low_i[j_col] == 0.0 && i_upp_i[j_col] == 0.0) // .lp-default lower and upper bounds
            continue;

         if (i_low_i[j_col] != 0.0)
            out << x_low_i[j_col] << " <= ";
         else
            out << "-Inf <= ";

         out << "x_" << child + 1 << "_" << j_col;

         if (i_upp_i[j_col] != 0.0)
            out << " <= " << x_upp_i[j_col];

         out << "\n";
      }
   }
}

// Stuff I will delete:

int DistributedProblem::getSCdiagBlocksNRows(const std::vector<int>& linkStartBlockLengths) {
   return (getSCdiagBlocksNRows(linkStartBlockLengths, 0, int(linkStartBlockLengths.size())));
}

int DistributedProblem::getSCdiagBlocksNRows(const std::vector<int>& linkStartBlockLengths, int blocksStart, int blocksEnd) {
   assert(blocksStart >= 0 && blocksStart < blocksEnd);
   assert(blocksEnd <= int(linkStartBlockLengths.size()));

   int nRowsRange = 0;
   const int blocksStartReal = (blocksStart > 0) ? (blocksStart - 1) : blocksStart;

   // main loop, going over specified 2-link blocks
   for (int block = blocksStartReal; block < blocksEnd; ++block) {
      const int length = linkStartBlockLengths[block];
      assert(length >= 0);

      nRowsRange += length;
   }
   return nRowsRange;
}

int
DistributedProblem::getSCdiagBlocksNRowsMy(const std::vector<int>& linkStartBlockLengths, int blocksStart, int blocksEnd) {
   assert(blocksStart >= 0 && blocksStart < blocksEnd);
   assert(blocksEnd <= int(linkStartBlockLengths.size()));

   int nRowsRange = 0;

   // main loop, going over specified 2-link blocks
   for (int block = blocksStart; block < blocksEnd; ++block) {
      const int length = linkStartBlockLengths[block];
      assert(length >= 0);

      nRowsRange += length;
   }
   return nRowsRange;
}

int DistributedProblem::getSCdiagBlocksMaxNnz(size_t nRows, const std::vector<int>& linkStartBlockLengths) {
   const size_t nBlocks = linkStartBlockLengths.size();
   size_t nRowsSparse = 0;

   int nnz = 0;

   // main loop, going over all 2-link blocks
   for (size_t block = 0; block < nBlocks; ++block) {
      if (linkStartBlockLengths[block] == 0)
         continue;

      const int length = linkStartBlockLengths[block];
      const int nextlength = linkStartBlockLengths[block + 1];

      assert(length > 0);
      assert(nextlength >= 0);
      assert(block != linkStartBlockLengths.size() - 2 || nextlength == 0);

      nRowsSparse += size_t(length);

      // diagonal block
      nnz += nnzTriangular(length);

      // (one) off-diagonal block
      nnz += length * nextlength;
   }

   // any rows left?
   if (nRowsSparse < nRows) {
      const size_t nRowsDense = nRows - nRowsSparse;
      nnz += nnzTriangular(nRowsDense) + nRowsDense * nRowsSparse;
   }

   return nnz;
}

int
DistributedProblem::getSCdiagBlocksMaxNnzDist(size_t nRows, const std::vector<int>& linkStartBlockLengths, int blocksStart,
   int blocksEnd) {
#ifndef NDEBUG
   const int nblocks = int(linkStartBlockLengths.size());
#endif
   assert(blocksStart >= 0);
   assert(blocksStart < blocksEnd);
   assert(blocksEnd <= nblocks);
   assert(nblocks >= 2);

   const int nRowsSparse = getSCdiagBlocksNRows(linkStartBlockLengths);
   const int nRowsSparseRange = getSCdiagBlocksNRows(linkStartBlockLengths, blocksStart, blocksEnd);

   int nnz = 0;

   // main loop, going over specified 2-link blocks
   for (int block = blocksStart; block < blocksEnd; ++block) {
      const int length = linkStartBlockLengths[block];

      if (length == 0)
         continue;

      const int prevlength = (block == 0) ? 0 : linkStartBlockLengths[block - 1];

      assert(length > 0);
      assert(prevlength >= 0);
      assert(block != nblocks - 1); // length should be 0 for last block

      // diagonal block
      nnz += nnzTriangular(length);

      // above off-diagonal block
      nnz += prevlength * length;
   }

   if (blocksStart > 0) {
      const int prevlength = linkStartBlockLengths[blocksStart - 1];

      nnz += nnzTriangular(prevlength);
   }

   // any rows left?
   if (nRowsSparse < int(nRows)) {
      const int nRowsDense = int(nRows) - nRowsSparse;
      nnz += nnzTriangular(nRowsDense);
      nnz += nRowsDense * nRowsSparseRange;
   }

   return nnz;
}

int DistributedProblem::getSCmixedBlocksMaxNnz(size_t nRows, size_t nCols, const std::vector<int>& linkStartBlockLength_Left,
   const std::vector<int>& linkStartBlockLength_Right) {
   assert(linkStartBlockLength_Left.size() == linkStartBlockLength_Right.size());

   const size_t nBlocks = linkStartBlockLength_Left.size();
   size_t nRowsSparse = 0;
   size_t nColsSparse = 0;

   int nnz = 0;

   // main loop, going over all 2-link blocks
   for (size_t block = 0; block < nBlocks; ++block) {
      const int length_Left = linkStartBlockLength_Left[block];
      const int length_Right = linkStartBlockLength_Right[block];
      assert(length_Left >= 0 && length_Right >= 0);

      nRowsSparse += size_t(length_Left);
      nColsSparse += size_t(length_Right);

      // diagonal block
      nnz += length_Left * length_Right;

      if (block == 0)
         continue;

      const int prevlength_Left = linkStartBlockLength_Left[block - 1];
      const int prevlength_Right = linkStartBlockLength_Right[block - 1];

      assert(prevlength_Left >= 0 && prevlength_Right >= 0);

      // left off-diagonal block
      nnz += length_Left * prevlength_Right;

      // upper off-diagonal block
      nnz += prevlength_Left * length_Right;
   }

   // dense border?
   if (nRowsSparse < nRows || nColsSparse < nCols) {
      assert(nRowsSparse <= nRows && nColsSparse <= nCols);

      const size_t nRowsDense = nRows - nRowsSparse;
      const size_t nColsDense = nCols - nColsSparse;

      nnz += nRowsDense * nColsSparse; // lower border part without right border
      nnz += nColsDense * nRows;       // complete right border
   }

   return nnz;
}

int
DistributedProblem::getSCmixedBlocksMaxNnzDist(size_t nRows, size_t nCols, const std::vector<int>& linkStartBlockLength_Left,
   const std::vector<int>& linkStartBlockLength_Right, int blocksStart, int blocksEnd) {
   assert(linkStartBlockLength_Left.size() == linkStartBlockLength_Right.size());
   assert(blocksStart >= 0);
   assert(blocksStart < blocksEnd);

#ifndef NDEBUG
   const int nBlocks = int(linkStartBlockLength_Left.size());
#endif
   const int blockLast = blocksEnd - 1;
   const int blocksStartReal = (blocksStart > 0) ? (blocksStart - 1) : 0;
   const int nRowsSparse = getSCdiagBlocksNRows(linkStartBlockLength_Left);
   const int nColsSparse = getSCdiagBlocksNRows(linkStartBlockLength_Right);
   const int nRowsSparseRange = getSCdiagBlocksNRows(linkStartBlockLength_Left, blocksStart, blocksEnd);
   const int nColsSparseRange = getSCdiagBlocksNRows(linkStartBlockLength_Right, blocksStart, blocksEnd);

   assert(nBlocks > 1 && blocksEnd <= nBlocks);
   assert(linkStartBlockLength_Left[nBlocks - 1] == 0 && linkStartBlockLength_Right[nBlocks - 1] == 0);

   int nnz = 0;

   // main loop, going over all 2-link blocks
   for (int block = blocksStartReal; block < blocksEnd; ++block) {
      const int length_Left = linkStartBlockLength_Left[block];
      const int length_Right = linkStartBlockLength_Right[block];

      // left off-diagonal block
      if (block != blocksStartReal) {
         assert(block >= 1);
         assert(linkStartBlockLength_Right[block - 1] >= 0);

         const int lastlenght_right = linkStartBlockLength_Right[block - 1];
         nnz += length_Left * lastlenght_right;
      }

      // diagonal block
      nnz += length_Left * length_Right;

      // right off-diagonal block
      if (block != blockLast) {
         assert(block < nBlocks - 1);

         const int nextlength_Right = linkStartBlockLength_Right[block + 1];

         assert(nextlength_Right >= 0);

         nnz += length_Left * nextlength_Right;
      }
   }

   // dense (right or lower) border?
   if (nRowsSparse < int(nRows) || nColsSparse < int(nCols)) {
      assert(nRowsSparse <= int(nRows) && nColsSparse <= int(nCols));

      const int nRowsDense = int(nRows) - nRowsSparse;
      const int nColsDense = int(nCols) - nColsSparse;

      nnz += nRowsDense * nColsSparseRange;  // lower left border part (without right border)
      nnz += nRowsSparseRange * nColsDense;  // upper right border
      nnz += nRowsDense * nColsDense;        // lower right border

   }

   return nnz;
}

int DistributedProblem::getSchurCompMaxNnz(bool eliminate_c, const SparseSymmetricMatrix* CTDC) const {
   assert(!children.empty());
   if (is_hierarchy_root)
      assert(0 && "not available in hierarchy root");

   const int n0 = getLocalnx();
   const int my = getLocalmy();
   const int mz = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();

#ifndef NDEBUG
   if (!is_hierarchy_inner_leaf) {
      const auto [mB, nB] = getLocalB().n_rows_columns();
      assert((mB == my || my == 0) && nB == n0);
   }
   else {
      assert(my == 0);
      assert(n0 == 0);
   }
#endif

   const int n_true_link_vars = n0 - n0LinkVars;
   int64_t nnz = 0;

   assert(n0 >= n0LinkVars);

   /* For eliminate_c we have
    *
    *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
    *   [ 0            0              0    0    0   ]
    *   [ 0            0              0    x    x   ]
    *   [ 0            0              0    0    x   ]
    *
    * or we create the non-augmented version
    *
    *   [ x   0   A0T  C0T   x    x   ]
    *   [ 0  Q00  A00T C00T F00T G00T ]
    *   [ 0   0    0    0    0    0   ]
    *   [ 0   0    0   Om0   0    0   ]
    *   [ 0   0    0    0    x    x   ]
    *   [ 0   0    0    0    0    x   ]
    *
    */


   /* x and diagonal Q00; the diagonal will be added in either case, we skip diagonal entries when adding the CTDC part as we cannot assume that CTDC has its diagonal set. */
   nnz += nnzTriangular(n_true_link_vars);
   nnz += n0LinkVars;

   if (eliminate_c) {
      /* -C0T Om0^-1 C00 */
      for (int irow = 0; irow < n_true_link_vars; ++irow) {
         const int irow_beg = CTDC->krowM()[irow];
         const int irow_end = CTDC->krowM()[irow + 1];

         /* We need to find the first entry in each row with column index >= n_true_link_vars. */
         const int len = get_nnz_row_sparse_starting_from_col(irow_beg, irow_end, n_true_link_vars, CTDC->jcolM());
         nnz += len;
      }

      /* Q00 - C00T Om0^-1 C00T; we already added the diagonal, so we skip it in the loop below. */
      for (int irow = n_true_link_vars; irow < n0; ++irow) {
         const int irow_beg = CTDC->krowM()[irow];
         const int irow_end = CTDC->krowM()[irow + 1];

         /* We need to find the first entry in each row with column index >= irow + 1 (we already added the diagonal). */
         const int len = get_nnz_row_sparse_starting_from_col(irow_beg, irow_end, irow + 1, CTDC->jcolM());
         nnz += len;
      }
   }

   /* Add B_0 (or A_0, depending on the notation). */
   if (my > 0) {
      nnz += getLocalB().numberOfNonZeros();

      /* (empty) diagonal */
      nnz += my;
   }

   /* Add D_0 (or C_0, depending on the notation). */
   if (!eliminate_c && mz > 0) {
      nnz += getLocalD().numberOfNonZeros();
      /* diagonal */
      nnz += mz;
   }

   /* add borders; dense */

   /* X1iT FiT */
   nnz += myl * n_true_link_vars;
   /* X1iT GiT */
   nnz += mzl * n_true_link_vars;

   /* Add nonzeros fo F00 and G00. */
   if (myl > 0) {
      const SparseMatrix& Ft = getLocalF().getTranspose();
      const int* startRowFtrans = Ft.krowM();
      nnz += startRowFtrans[n0] - startRowFtrans[n_true_link_vars];
   }

   if (mzl > 0) {
      const SparseMatrix& Gt = getLocalG().getTranspose();
      const int* startRowGtrans = Gt.krowM();
      nnz += startRowGtrans[n0] - startRowGtrans[n_true_link_vars];
   }

   // add linking equality parts
   nnz += getSCdiagBlocksMaxNnz(linkStartBlockIdA.size(), linkStartBlockLengthsA);

   // add linking inequality parts
   nnz += getSCdiagBlocksMaxNnz(linkStartBlockIdC.size(), linkStartBlockLengthsC);

   // add linking mixed parts
   nnz += getSCmixedBlocksMaxNnz(linkStartBlockIdA.size(), linkStartBlockIdC.size(), linkStartBlockLengthsA, linkStartBlockLengthsC);


   return nnz;
}

int DistributedProblem::getSchurCompMaxNnzDist(int blocksStart, int blocksEnd, bool eliminate_c, const SparseSymmetricMatrix* CTDC) const {
   assert(!children.empty());

   const int n0 = getLocalnx();
   const int my = getLocalmy();
   const int mz = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();

   const int mylLocal = myl - getSCdiagBlocksNRows(linkStartBlockLengthsA) + getSCdiagBlocksNRows(linkStartBlockLengthsA, blocksStart, blocksEnd);
   const int mzlLocal = mzl - getSCdiagBlocksNRows(linkStartBlockLengthsC) + getSCdiagBlocksNRows(linkStartBlockLengthsC, blocksStart, blocksEnd);

#ifndef NDEBUG
   if (!is_hierarchy_inner_leaf) {
      const auto [bm, bn] = getLocalB().getTranspose().n_rows_columns();
      assert(bm == n0 && bn == my);
   }
   else {
      assert(n0 == 0);
      assert(my == 0);
   }
#endif

   const int n_true_link_vars = n0 - n0LinkVars;
   int64_t nnz = 0;

   assert(n0 >= n0LinkVars);

   /* For eliminate_c we have
    *
    *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
    *   [ 0            0              0    0    0   ]
    *   [ 0            0              0    x    x   ]
    *   [ 0            0              0    0    x   ]
    *
    * or we create the non-augmented version
    *
    *   [ x   0   A0T  C0T   x    x   ]
    *   [ 0  Q00  A00T C00T F00T G00T ]
    *   [ 0   0    0    0    0    0   ]
    *   [ 0   0    0   Om0   0    0   ]
    *   [ 0   0    0    0    x    x   ]
    *   [ 0   0    0    0    0    x   ]
    *
    */

   /* x and diagonal Q00; the diagonal will be added in either case, we skip diagonal entries when adding the CTDC part as we cannot assume that CTDC
    * has its diagonal set. */
   nnz += nnzTriangular(n_true_link_vars);
   nnz += n0LinkVars;

   if (eliminate_c) {
      /* -C0T Om0^-1 C00 */
      for (int irow = 0; irow < n_true_link_vars; ++irow) {
         const int irow_beg = CTDC->krowM()[irow];
         const int irow_end = CTDC->krowM()[irow + 1];

         /* We need to find the first entry in each row with column index >= n_true_link_vars. */
         const int len = get_nnz_row_sparse_starting_from_col(irow_beg, irow_end, n_true_link_vars, CTDC->jcolM());
         nnz += len;
      }

      /* Q00 - C00T Om0^-1 C00T; we already added the diagonal , so we skip it in the loop below. */
      for (int irow = n_true_link_vars; irow < n0; ++irow) {
         const int irow_beg = CTDC->krowM()[irow];
         const int irow_end = CTDC->krowM()[irow + 1];

         /* We need to find the first entry in each row with column index >= irow + 1 (we already added the diagonal). */
         const int len = get_nnz_row_sparse_starting_from_col(irow_beg, irow_end, irow + 1, CTDC->jcolM());
         nnz += len;
      }
   }

   /* Add B_0 (or A_0, depending on the notation). */
   if (my > 0) {
      nnz += getLocalB().numberOfNonZeros();

      /* (empty) diagonal */
      nnz += my;
   }

   /* Add D_0 (or C_0, depending on the notation). */
   if (!eliminate_c && mz > 0) {
      nnz += getLocalD().numberOfNonZeros();
      /* diagonal */
      nnz += mz;
   }

   /* X1iT FiT */
   nnz += mylLocal * n_true_link_vars;
   /* X1iT GiT */
   nnz += mzlLocal * n_true_link_vars;

   // add linking equality parts
   nnz += getSCdiagBlocksMaxNnzDist(linkStartBlockIdA.size(), linkStartBlockLengthsA, blocksStart, blocksEnd);

   // add linking inequality parts
   nnz += getSCdiagBlocksMaxNnzDist(linkStartBlockIdC.size(), linkStartBlockLengthsC, blocksStart, blocksEnd);

   // add linking mixed parts
   nnz += getSCmixedBlocksMaxNnzDist(linkStartBlockIdA.size(), linkStartBlockIdC.size(), linkStartBlockLengthsA,
      linkStartBlockLengthsC, blocksStart,
      blocksEnd);

   /* Add nonzeros fo F00 and G00. */
   if (myl > 0) {
      const SparseMatrix& Ft = getLocalF().getTranspose();
      const int* startRowFtrans = Ft.krowM();
      nnz += startRowFtrans[n0] - startRowFtrans[n_true_link_vars];
   }

   if (mzl > 0) {
      const SparseMatrix& Gt = getLocalG().getTranspose();
      const int* startRowGtrans = Gt.krowM();
      nnz += startRowGtrans[n0] - startRowGtrans[n_true_link_vars];
   }

   return nnz;
}


void DistributedProblem::getSCrangeMarkers(int blocksStart, int blocksEnd, bool eliminate_c, int& local2linksStartEq, int& local2linksEndEq,
   int& local2linksStartIneq,
   int& local2linksEndIneq) const {
   const int blocksStartReal = (blocksStart > 0) ? (blocksStart - 1) : blocksStart;
   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int myl = getLocalmyl();
   local2linksStartEq = nx0 + my0;
   local2linksStartIneq = nx0 + my0 + myl;

   if (!eliminate_c) {
      const int mz0 = getLocalmz();
      local2linksStartEq += mz0;
      local2linksStartIneq += mz0;
   }

   for (int block = 0; block < blocksStartReal; ++block) {
      const int lengthEq = linkStartBlockLengthsA[block];
      const int lengthIneq = linkStartBlockLengthsC[block];

      assert(lengthEq >= 0 && lengthIneq >= 0);

      local2linksStartEq += lengthEq;
      local2linksStartIneq += lengthIneq;
   }

   local2linksEndEq = local2linksStartEq + get_n_two_links<false>(linkStartBlockLengthsA, blocksStart, blocksEnd);
   local2linksEndIneq = local2linksStartIneq + get_n_two_links<false>(linkStartBlockLengthsC, blocksStart, blocksEnd);
}

void DistributedProblem::getSCrangeMarkersMy(int blocksStart, int blocksEnd, bool eliminate_c, int& local2linksStartEq, int& local2linksEndEq,
   int& local2linksStartIneq,
   int& local2linksEndIneq) const {
   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int myl = getLocalmyl();
   local2linksStartEq = nx0 + my0;
   local2linksStartIneq = nx0 + my0 + myl;

   if (!eliminate_c) {
      const int mz0 = getLocalmz();
      local2linksStartEq += mz0;
      local2linksStartIneq += mz0;
   }

   for (int block = 0; block < blocksStart; ++block) {
      const int lengthEq = linkStartBlockLengthsA[block];
      const int lengthIneq = linkStartBlockLengthsC[block];

      assert(lengthEq >= 0 && lengthIneq >= 0);

      local2linksStartEq += lengthEq;
      local2linksStartIneq += lengthIneq;
   }

   local2linksEndEq = local2linksStartEq + get_n_two_links<true>(linkStartBlockLengthsA, blocksStart, blocksEnd);
   local2linksEndIneq = local2linksStartIneq + get_n_two_links<true>(linkStartBlockLengthsC, blocksStart, blocksEnd);
}

static int appendDiagBlocks(const std::vector<int>& linkStartBlockId, const std::vector<int>& linkStartBlockLengths, int borderstart, int bordersize,
      int rowSC, int rowBlock, int& blockStartrow, int64_t& nnz, int* jcolM) {
   assert(rowBlock >= blockStartrow && blockStartrow >= 0 && borderstart >= 0 && bordersize >= 0 && nnz >= 0);

   const int block = linkStartBlockId[rowBlock];
   const int currlength = (block >= 0) ? linkStartBlockLengths[block] : bordersize;

   assert(currlength >= 1);

   // add diagonal block (possibly up to the border)

   int rownnz = currlength - (rowBlock - blockStartrow);

   for (int i = 0; i < rownnz; ++i)
      jcolM[nnz++] = rowSC + i;

   // with offdiagonal blocks?
   if (block >= 0) {
      // add right off-diagonal block and border part

      const int nextlength = linkStartBlockLengths[block + 1];

      assert(nextlength >= 0);
      assert(block != int(linkStartBlockLengths.size()) - 2 || nextlength == 0);

      for (int i = rownnz; i < rownnz + nextlength; ++i)
         jcolM[nnz++] = rowSC + i;

      rownnz += nextlength + bordersize;

      for (int i = borderstart; i < borderstart + bordersize; ++i)
         jcolM[nnz++] = i;

      // last row of current block?
      if (rowBlock + 1 == blockStartrow + currlength)
         blockStartrow = rowBlock + 1;
   }

   return rownnz;
}

/** Append a row in the local Schur complement part of this process
 *
 *    [ 0  0                             0 ]
 *    [ 0  .  .                          0 ]
 *    [    .  .  0                       0 ]
 *    [       .  x  x                    0 ]
 *    [          o  x  x                 x ]  <- i
 *    [             o  x  x              x ]
 *    [                o  x  0           x ]  <- j
 *    [                   0  0  0        0 ]
 *    [                      0  0  .     0 ]
 *    [                         .  .  .  0 ]
 *    [                            .  .  0 ]
 *    [ 0  0  0  0  o  o  o  0  0  0  0  0 ]
 *                  ^     ^
 *                  i     j
 * (x are dense blocks, o are dense blocks in the full system that are not part of the upper triangular half)
 *
 * We allocate block (i-1, i-1) for reduction with the previous process and block (j, j+1) is reduced to the next process.
 */
static void appendDiagBlocksDist(const std::vector<int>& linkStartBlockId, const std::vector<int>& linkStartBlockLengths, int borderstart,
      int bordersize, int rowSC, int rowBlock, int blocksStart, int blocksEnd, int& blockStartrow, int64_t& nnz, int* jcolM) {
   assert(rowBlock >= blockStartrow && blockStartrow >= 0 && borderstart >= 0 && bordersize >= 0 && nnz >= 0);

   const int block = linkStartBlockId[rowBlock];
   const int last_block = blocksEnd - 1;

   /* The blocks residing on this process are [blocksStart,..,blocksEnd). block_in_allocation_range returns true for blocks in [blocksStart-1,..,blocksEnd-1] or
    * if block == -1; block == -1 implies that this is a linking row associated with the global linking constraints and we add the bottom border.*/
   if (block_in_allocation_range(block, blocksStart, blocksEnd)) {
      /* For block == -1, add the bottom right x block. Else, add the diagonal, and off-diagonal x in the current block row as well as the border
       * part. */
      const int irow_block = rowBlock - blockStartrow;

      if (block == -1) {
         const int diag_length = bordersize - irow_block;

         /* Add the diagonal block; for block == -1, this is the bottom right block. */
         for (int jcol_diag = 0; jcol_diag < diag_length; ++jcol_diag) {
            jcolM[nnz] = rowSC + jcol_diag;
            ++nnz;
         }
      }
      else {
         const int diag_length = linkStartBlockLengths[block] - irow_block;
         assert(diag_length >= 1);

         /* Add the diagonal block; for block == -1, this is the bottom right block */
         for (int jcol_diag = 0; jcol_diag < diag_length; ++jcol_diag) {
            jcolM[nnz] = rowSC + jcol_diag;
            ++nnz;
         }

         /* Add right off-diagonal block and border part. We do not append the off-diagonal block for the last block in the range. See (j, j+1) in the schematic. */
         const int diag_next_length = (block == last_block) ? 0 : linkStartBlockLengths[block + 1];
         assert_if_then(block == int(linkStartBlockLengths.size()) - 1, diag_next_length == 0);

         assert(diag_next_length >= 0);
         assert(block != int(linkStartBlockLengths.size()) - 1 || diag_next_length == 0);

         for (int jcol_offdiag = diag_length; jcol_offdiag < diag_length + diag_next_length; ++jcol_offdiag)
            jcolM[nnz++] = rowSC + jcol_offdiag;

         for (int jcol_border = borderstart; jcol_border < borderstart + bordersize; ++jcol_border)
            jcolM[nnz++] = jcol_border;
      }
   }

   /* Update the blockStartrow if this was the last row of this block. We do this also row rows not owned by this process! */
   if (block >= 0 && rowBlock + 1 == blockStartrow + linkStartBlockLengths[block])
      blockStartrow = rowBlock + 1;
}

static int appendMixedBlocks(const std::vector<int>& linkStartBlockId_Left, const std::vector<int>& linkStartBlockId_Right,
      const std::vector<int>& linkStartBlockLengths_Left, const std::vector<int>& linkStartBlockLengths_Right, int colStartIdxSC, int bordersize_cols,
      int rowIdx, int& colIdxOffset, int& rowBlockStartIdx, int64_t& nnz, int* jcolM) {
   assert(rowIdx >= rowBlockStartIdx && rowBlockStartIdx >= 0 && colStartIdxSC >= 0 && nnz >= 0);
   assert(bordersize_cols >= 0 && colIdxOffset >= 0);
   assert(linkStartBlockLengths_Left.size() == linkStartBlockLengths_Right.size());

   const int nCols = int(linkStartBlockId_Right.size());
   const int block = linkStartBlockId_Left[rowIdx];

   assert(nCols >= bordersize_cols);

   int rownnz;

   // sparse row?
   if (block >= 0) {
      const int length_Right = linkStartBlockLengths_Right[block];
      const int colStartIdxBorderSC = colStartIdxSC + nCols - bordersize_cols;
      int colStartIdx = colStartIdxSC + colIdxOffset;
      rownnz = 0;

      assert(length_Right >= 0);

      // 1) left off-diagonal block (not for first block)
      if (block >= 1) {
         const int prevlength_Right = linkStartBlockLengths_Right[block - 1];
         assert(prevlength_Right >= 0);

         for (int i = 0; i < prevlength_Right; ++i)
            jcolM[nnz++] = (colStartIdx + i);

         rownnz += prevlength_Right;
         colStartIdx += prevlength_Right;
      }

      // 2) diagonal block
      for (int i = 0; i < length_Right; ++i)
         jcolM[nnz++] = (colStartIdx + i);

      rownnz += length_Right;
      colStartIdx += length_Right;

      // 3) right off-diagonal block (not for last block)
      if (int(linkStartBlockLengths_Left.size()) != block + 1) {
         const int nextlength_Right = linkStartBlockLengths_Right[block + 1];

         for (int i = 0; i < nextlength_Right; ++i)
            jcolM[nnz++] = (colStartIdx + i);

         rownnz += nextlength_Right;
         colStartIdx += nextlength_Right;
      }

      assert(colStartIdx <= colStartIdxBorderSC);

      // 4) right border
      for (int i = 0; i < bordersize_cols; ++i)
         jcolM[nnz++] = colStartIdxBorderSC + i;

      rownnz += bordersize_cols;

      // last row of current block?
      if (rowIdx + 1 == rowBlockStartIdx + linkStartBlockLengths_Left[block]) {
         rowBlockStartIdx = rowIdx + 1;

         if (block >= 1)
            colIdxOffset += linkStartBlockLengths_Right[block - 1];
      } else {
         assert(block == linkStartBlockId_Left[rowIdx + 1]);
      }
   } else {
      // append fully dense row
      for (int i = 0; i < nCols; ++i)
         jcolM[nnz++] = colStartIdxSC + i;

      rownnz = nCols;
   }

   return rownnz;
}

static void appendMixedBlocksDist(const std::vector<int>& linkStartBlockId_Left, const std::vector<int>& linkStartBlockId_Right,
      const std::vector<int>& linkStartBlockLengths_Left, const std::vector<int>& linkStartBlockLengths_Right, int colStartIdxSC, int bordersize_cols,
      int rowIdx, int blocksStart, int blocksEnd, int& colIdxOffset, int& rowBlockStartIdx, int64_t& nnz, int* jcolM) {
   assert(rowIdx >= rowBlockStartIdx && rowBlockStartIdx >= 0 && colStartIdxSC >= 0 && nnz >= 0);
   assert(bordersize_cols >= 0 && colIdxOffset >= 0);
   assert(linkStartBlockLengths_Left.size() == linkStartBlockLengths_Right.size());

   const int block = linkStartBlockId_Left[rowIdx];
   const bool blockInRange = block_in_allocation_range(block, blocksStart, blocksEnd);
   const int nCols = int(linkStartBlockId_Right.size());

   assert(nCols >= bordersize_cols);

   // sparse row?
   if (block >= 0) {
      if (blockInRange) {
         const int length_Right = linkStartBlockLengths_Right[block];
         const int colStartIdxBorderSC = colStartIdxSC + nCols - bordersize_cols;
         int colStartIdx = colStartIdxSC + colIdxOffset;

         assert(length_Right >= 0);

         // 1) left off-diagonal block (not for first block)
         if (block >= 1 && block != blocksStart - 1) {
            const int prevlength_Right = linkStartBlockLengths_Right[block - 1];
            assert(prevlength_Right >= 0);

            for (int i = 0; i < prevlength_Right; ++i)
               jcolM[nnz++] = (colStartIdx + i);
         }

         if (block >= 1) {
            const int prevlength_Right = linkStartBlockLengths_Right[block - 1];
            assert(prevlength_Right >= 0);

            colStartIdx += prevlength_Right;
         }

         // 2) diagonal block
         for (int i = 0; i < length_Right; ++i)
            jcolM[nnz++] = (colStartIdx + i);

         colStartIdx += length_Right;

         // 3) right off-diagonal block (not for last block)
         if (block != blocksEnd - 1) {
            const int nextlength_Right = linkStartBlockLengths_Right[block + 1];

            for (int i = 0; i < nextlength_Right; ++i)
               jcolM[nnz++] = (colStartIdx + i);

            colStartIdx += nextlength_Right;
         }

         assert(colStartIdx <= colStartIdxBorderSC);

         // 4) right border
         for (int i = 0; i < bordersize_cols; ++i)
            jcolM[nnz++] = colStartIdxBorderSC + i;
      }

      // last row of current block?
      if (rowIdx + 1 == rowBlockStartIdx + linkStartBlockLengths_Left[block]) {
         rowBlockStartIdx = rowIdx + 1;

         if (block >= 1)
            colIdxOffset += linkStartBlockLengths_Right[block - 1];
      } else {
         assert(block == linkStartBlockId_Left[rowIdx + 1]);
      }
   } else if (blockInRange) {
      assert(block == -1);

      // append dense row, but skip entries not in range
      for (int i = 0; i < nCols; ++i) {
         const int blockRight = linkStartBlockId_Right[i];
         const bool blockRightInRange = block_in_allocation_range(blockRight, blocksStart, blocksEnd);

         if (blockRightInRange)
            jcolM[nnz++] = colStartIdxSC + i;
      }
   }
}

/** Method for sparse Schur complement creation. Creates the upper symbolic pattern of the distributed Schur complement. Either, we create the
 * augmented Schur complement with C0 eliminated
 *
 *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
 *   [ 0            0              0    0    0   ]
 *   [ 0            0              0    x    x   ]
 *   [ 0            0              0    0    x   ]
 *
 * or we create the non-augmented version
 *
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *   [ 0   0    0    0    0    0   ]
 *   [ 0   0    0   Om0   0    0   ]
 *   [ 0   0    0    0    x    x   ]
 *   [ 0   0    0    0    0    x   ]
 *
 * for eliminate_c == false; Creates the Schur complement for two link blocks in [blocks_start,..,blocks_end). If blocks_start == 0 and
 * blocks_end == nChildren, creates full Schur complement.
 *
 * @note if eliminate_c == false, CTDC is ignored.
 */
std::unique_ptr<SparseSymmetricMatrix> DistributedProblem::create_sparse_upper_SC_distributed(
      int blocksStart, int blocksEnd, bool eliminate_c, const SparseSymmetricMatrix* CTDC) const {
   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int mz0 = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();
   assert_if_then(eliminate_c, CTDC != nullptr);
   assert(0 <= blocksStart && blocksStart < blocksEnd);

   /* Compute the amount of two-links and dense linking rows that live on this process. This is given by the number of global linking rows minus the
    * number of local two links. */
   const int myl_local = myl - get_n_two_links(linkStartBlockLengthsA) + get_n_two_links<false>(linkStartBlockLengthsA, blocksStart, blocksEnd);
   const int mzl_local = mzl - get_n_two_links(linkStartBlockLengthsC) + get_n_two_links<false>(linkStartBlockLengthsC, blocksStart, blocksEnd);

   assert_if_then(blocksStart == 0 && blocksEnd == static_cast<int>(linkStartBlockLengthsA.size()), myl_local == myl);
   assert_if_then(blocksStart == 0 && blocksEnd == static_cast<int>(linkStartBlockLengthsC.size()), mzl_local == mzl);

   int size_SC;
   if (eliminate_c)
      size_SC = nx0 + my0 + myl + mzl;
   else
      size_SC = nx0 + my0 + mz0 + myl + mzl;

   const int nnz_SC = get_schur_complement_max_nnz(blocksStart, blocksEnd, eliminate_c, CTDC);
   assert(nnz_SC >= 0);
   assert(getSchurCompMaxNnzDist(blocksStart, blocksEnd, eliminate_c, CTDC) == nnz_SC);

   /* Allocate Schur complement arrays. */
   int* const krowM_SC = new int[size_SC + 1];
   int* const jcolM_SC = new int[nnz_SC];
   double* const M_SC = new double[nnz_SC];
   std::uninitialized_fill(M_SC, M_SC + nnz_SC, 0.0);

   krowM_SC[0] = 0;

#ifndef NDEBUG
   const auto [bm, bn] = getLocalB().getTranspose().n_rows_columns();
   assert(bm == nx0 && bn == my0);
#endif

   const int n_true_link_vars = nx0 - n0LinkVars;
   const int row_offset_eq_border = eliminate_c ? nx0 + my0 : nx0 + my0 + mz0;
   const int row_offset_ineq_border = row_offset_eq_border + myl;

   const int n2linksRowsEq = n2linkRowsEq();
   const int bordersizeEq = linkStartBlockIdA.size() - n2linksRowsEq;
   const int borderstartEq = row_offset_eq_border + n2linksRowsEq;
   const int n2linksRowsIneq = n2linkRowsIneq();
   const int bordersizeIneq = linkStartBlockIdC.size() - n2linksRowsIneq;
   const int borderstartIneq = row_offset_ineq_border + n2linksRowsIneq;

   const auto [local2linksStartEq, local2linksEndEq, local2linksStartIneq, local2linksEndIneq] =
         get_schur_complement_start_end_rows_of_local_two_links<false>(blocksStart, blocksEnd, eliminate_c);

   assert(0 <= n_true_link_vars);
   assert(0 <= bordersizeEq && n2linksRowsEq <= myl);
   assert(0 <= bordersizeIneq && n2linksRowsIneq <= mzl);
   assert(row_offset_eq_border <= local2linksStartEq && local2linksEndEq <= borderstartEq);
   assert(row_offset_ineq_border <= local2linksStartIneq && local2linksEndIneq <= borderstartIneq);

   /* If all blocks are requested, then this should be the full linking part. */
   assert_if_then(blocksStart == 0 && blocksEnd == static_cast<int>(children.size()),
         bordersizeEq + bordersizeIneq + (local2linksEndEq - local2linksStartEq) + (local2linksEndIneq - local2linksStartIneq) == myl + mzl);

   int64_t nnzcount = 0;

   const SparseMatrix& Btrans = getLocalB().getTranspose();
   const int* startRowBtrans = Btrans.krowM();
   const int* colidxBtrans = Btrans.jcolM();

   const SparseMatrix& Dtrans = getLocalD().getTranspose();
   const int* startRowDtrans = Dtrans.krowM();
   const int* colidxDtrans = Dtrans.jcolM();

   const SparseMatrix& Ft = getLocalF().getTranspose();
   const int* startRowFtrans = Ft.krowM();
   const int* colidxFtrans = Ft.jcolM();

   const SparseMatrix& Gt = getLocalG().getTranspose();
   const int* startRowGtrans = Gt.krowM();
   const int* colidxGtrans = Gt.jcolM();

   /* Initalize pattern of
    *   [ x  -C0T Om0^-1 C00  A0T  x  x ]
    * for eliminate_c == true or
    *   [ x  0  A0T  C0T  x  x ]
    * for eliminate_c == false.
    */
   for (int irow = 0; irow < n_true_link_vars; ++irow) {
      int col_offset = irow;
      krowM_SC[irow + 1] = krowM_SC[irow];

      /* Append the dense x. */
      appendRowDense(col_offset, n_true_link_vars, nnzcount, jcolM_SC);
      krowM_SC[irow + 1] += (n_true_link_vars - irow);
      col_offset += (n_true_link_vars - irow);

      /* If we eliminate C, append the sparsity pattern of CTDC starting from n_true_link_vars.*/
      if (eliminate_c && n0LinkVars > 0) {
         const int n_appended =
               appendRowSparseStartingFromCol(CTDC->krowM()[irow], CTDC->krowM()[irow + 1], 0, n_true_link_vars, CTDC->jcolM(), nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += n_appended;
      }
      col_offset += n0LinkVars;
      assert(col_offset == nx0);

      /* Append A0T. */
      if (my0 > 0) {
         appendRowSparse(startRowBtrans[irow], startRowBtrans[irow + 1], col_offset, colidxBtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowBtrans[irow + 1] - startRowBtrans[irow]);
         col_offset += my0;
      }

      /* If we did not eliminate C, append C0T now. */
      if (!eliminate_c && mz0 > 0) {
         appendRowSparse(startRowDtrans[irow], startRowDtrans[irow + 1], col_offset, colidxDtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowDtrans[irow + 1] - startRowDtrans[irow]);
         col_offset += mz0;
      }

      /* Dense blocks. For blocksStart == 0 && blocksEnd == static_cast<int>(children.size()) this is equivalent to
       *   appendRowDense(col_offset, col_offset + myl + mzl, nnzcount, jcolM_SC);
       */
      appendRowDense(local2linksStartEq, local2linksEndEq, nnzcount, jcolM_SC);
      appendRowDense(borderstartEq, borderstartEq + bordersizeEq, nnzcount, jcolM_SC);
      appendRowDense(local2linksStartIneq, local2linksEndIneq, nnzcount, jcolM_SC);
      appendRowDense(borderstartIneq, borderstartIneq + bordersizeIneq, nnzcount, jcolM_SC);
      krowM_SC[irow + 1] += myl_local + mzl_local;

      assert(nnzcount == krowM_SC[irow + 1]);
   }

   /* Initialize the pattern of
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T  F00T  G00T ]
    * for eliminate_c == true or
    *   [ 0  Q00  A00T  C00T  F00T  G00T ]
    * for eliminate_c == false.
    */
   for (int irow = n_true_link_vars; irow < nx0; ++irow) {
      int col_offset = irow;
      krowM_SC[irow + 1] = krowM_SC[irow];

      /* If eliminate_C == true, append Q00 - C00T Om0^-1 C00T, else append only a diagonal. We are not guaranteed that CtDC contains a diagonal. So
       * we always append the diagonal element first, then, if eliminate_c == true the rest of the row. */
      jcolM_SC[nnzcount] = irow;
      ++nnzcount;
      ++krowM_SC[irow + 1];

      if (eliminate_c) {
         const int n_appended =
               appendRowSparseStartingFromCol(CTDC->krowM()[irow], CTDC->krowM()[irow + 1], 0, irow + 1, CTDC->jcolM(), nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += n_appended;
      }
      col_offset += (nx0 - irow);
      assert(col_offset == nx0);

      /* Append A00T. */
      if (my0 > 0) {
         appendRowSparse(startRowBtrans[irow], startRowBtrans[irow + 1], col_offset, colidxBtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowBtrans[irow + 1] - startRowBtrans[irow]);
         col_offset += my0;
      }

      /* If we did not eliminate it, append C00T. */
      if (!eliminate_c && mz0 > 0) {
         appendRowSparse(startRowDtrans[irow], startRowDtrans[irow + 1], col_offset, colidxDtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowDtrans[irow + 1] - startRowDtrans[irow]);
         col_offset += mz0;
      }

      /* Append F00T. */
      if (myl > 0) {
         appendRowSparse(startRowFtrans[irow], startRowFtrans[irow + 1], col_offset, colidxFtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowFtrans[irow + 1] - startRowFtrans[irow]);
         col_offset += myl;
      }

      /* Append G00T. */
      if (mzl > 0) {
         appendRowSparse(startRowGtrans[irow], startRowGtrans[irow + 1], col_offset, colidxGtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowGtrans[irow + 1] - startRowGtrans[irow]);
      }

      assert(krowM_SC[irow + 1] == nnzcount);
   }

   /* Add empty diagonal below A0; PARDISO requires this. */
   for (int irow = nx0; irow < nx0 + my0; ++irow) {
      jcolM_SC[nnzcount] = irow;
      ++nnzcount;
      krowM_SC[irow + 1] = krowM_SC[irow] + 1;
   }

   /* If we did not eliminate C0, add the diagonal Om0 for C0. */
   if (!eliminate_c) {
      for (int irow = nx0 + my0; irow < nx0 + my0 + mz0; ++irow) {
         jcolM_SC[nnzcount] = irow;
         ++nnzcount;
         krowM_SC[irow + 1] = krowM_SC[irow] + 1;
      }
   }

   /* Now put the linking blocks with inner two-link sparsity structure. Put only the two-link structure associated with blocks_start,..,blocks_end.
    */
   int blockStartrow = 0;

   /* Append the equality linking part and the mixed part. */
   for (int irow = row_offset_eq_border, ieq = 0, colIdxOffset = 0, blockStartrowMix = 0; irow < row_offset_ineq_border; ++irow, ++ieq) {
      appendDiagBlocksDist(linkStartBlockIdA, linkStartBlockLengthsA, borderstartEq, bordersizeEq, irow, ieq, blocksStart, blocksEnd, blockStartrow,
            nnzcount, jcolM_SC);

      appendMixedBlocksDist(linkStartBlockIdA, linkStartBlockIdC, linkStartBlockLengthsA, linkStartBlockLengthsC, row_offset_ineq_border,
            bordersizeIneq, ieq, blocksStart, blocksEnd, colIdxOffset, blockStartrowMix, nnzcount, jcolM_SC);

      assert(blockStartrowMix == blockStartrow);
      krowM_SC[irow + 1] = nnzcount;
   }

   /* Append the inequality linking part. */
   blockStartrow = 0;
   for (int irow = row_offset_ineq_border, iineq = 0; irow < row_offset_ineq_border + mzl; ++irow, ++iineq) {
      appendDiagBlocksDist(linkStartBlockIdC, linkStartBlockLengthsC, borderstartIneq, bordersizeIneq, irow, iineq, blocksStart, blocksEnd,
            blockStartrow, nnzcount, jcolM_SC);

      krowM_SC[irow + 1] = nnzcount;
   }

   assert(krowM_SC[size_SC] == nnzcount);
   assert(nnzcount == nnz_SC);
   initDistMarker(blocksStart, blocksEnd, eliminate_c);

   return std::make_unique<SparseSymmetricMatrix>(size_SC, nnzcount, krowM_SC, jcolM_SC, M_SC, 1, false);
}

/** Method for sparse Schur complement creation. Creates the upper symbolic pattern of the Schur complement. Either, we create the
 * augmented Schur complement with C0 eliminated
 *
 *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
 *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
 *   [ 0            0              0    0    0   ]
 *   [ 0            0              0    x    x   ]
 *   [ 0            0              0    0    x   ]
 * or we create the non-augmented version
 *
 *   [ x   0   A0T  C0T   x    x   ]
 *   [ 0  Q00  A00T C00T F00T G00T ]
 *   [ 0   0    0    0    0    0   ]
 *   [ 0   0    0   Om0   0    0   ]
 *   [ 0   0    0    0    x    x   ]
 *   [ 0   0    0    0    0    x   ]
 *
 * for eliminate_c == false.
 *
 * @note if eliminate_c == false, CTDC is ignored.
 *
 */
std::unique_ptr<SparseSymmetricMatrix> DistributedProblem::create_sparse_upper_SC(bool eliminate_c, const SparseSymmetricMatrix* CTDC) const {
   const int nx0 = getLocalnx();
   const int my0 = getLocalmy();
   const int mz0 = getLocalmz();
   const int myl = getLocalmyl();
   const int mzl = getLocalmzl();
   assert_if_then(eliminate_c, CTDC != nullptr);

   int size_SC;
   if (eliminate_c)
      size_SC = nx0 + my0 + myl + mzl;
   else
      size_SC = nx0 + my0 + mz0 + myl + mzl;

   const int nnz_SC = get_schur_complement_max_nnz(0, linkStartBlockLengthsA.size(), eliminate_c, CTDC);

   assert(nnz_SC >= 0);
   assert(nnz_SC == getSchurCompMaxNnz(eliminate_c, CTDC));

   /* Allocate Schur complement arrays. */
   int* const krowM_SC = new int[size_SC + 1];
   int* const jcolM_SC = new int[nnz_SC];
   double* const M_SC = new double[nnz_SC];
   std::uninitialized_fill(M_SC, M_SC + nnz_SC, 0.0);

   krowM_SC[0] = 0;

#ifndef NDEBUG
   if (!is_hierarchy_inner_leaf) {
      const auto [bm, bn] = getLocalB().getTranspose().n_rows_columns();
      assert(bm == nx0 && (bn == my0 || my0 == 0));
   }
   else {
      assert(nx0 == 0);
      assert(my0 == 0);
   }
#endif

   const int n_true_link_vars = nx0 - n0LinkVars;
   int64_t nnzcount = 0;

   assert(n_true_link_vars >= 0);

   const SparseMatrix& Btrans = getLocalB().getTranspose();
   const int* startRowBtrans = Btrans.krowM();
   const int* colidxBtrans = Btrans.jcolM();

   const SparseMatrix& Dtrans = getLocalD().getTranspose();
   const int* startRowDtrans = Dtrans.krowM();
   const int* colidxDtrans = Dtrans.jcolM();

   const SparseMatrix& Ft = getLocalF().getTranspose();
   const int* startRowFtrans = Ft.krowM();
   const int* colidxFtrans = Ft.jcolM();

   const SparseMatrix& Gt = getLocalG().getTranspose();
   const int* startRowGtrans = Gt.krowM();
   const int* colidxGtrans = Gt.jcolM();

   /* Initialize the pattern of
    *   [ x  -C0T Om0^-1 C00  A0T  x  x  ]
    * for eliminate_c == true or
    *   [ x  0  A0T  C0T  x  x  ]
    * for eliminate_c == false.
    */
   for (int irow = 0; irow < n_true_link_vars; ++irow) {
      int col_offset = irow;
      krowM_SC[irow + 1] = krowM_SC[irow];

      /* Append the dense x. */
      appendRowDense(col_offset, n_true_link_vars, nnzcount, jcolM_SC);
      krowM_SC[irow + 1] += (n_true_link_vars - irow);
      col_offset += (n_true_link_vars - irow);

      /* If we eliminate C, append the sparsity pattern of CTDC starting from column n_true_link_vars. */
      if (eliminate_c && n0LinkVars > 0) {
         const int n_appended = appendRowSparseStartingFromCol(
               CTDC->krowM()[irow], CTDC->krowM()[irow + 1], 0, n_true_link_vars, CTDC->jcolM(), nnzcount, jcolM_SC);
         ;
         krowM_SC[irow + 1] += n_appended;
      }
      col_offset += n0LinkVars;
      assert(col_offset == nx0);

      /* Append A0T. */
      if (my0 > 0) {
         appendRowSparse(startRowBtrans[irow], startRowBtrans[irow + 1], col_offset, colidxBtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowBtrans[irow + 1] - startRowBtrans[irow]);
         col_offset += my0;
      }

      /* If we did not eliminate C, append C0T now. */
      if (!eliminate_c && mz0 > 0) {
         appendRowSparse(startRowDtrans[irow], startRowDtrans[irow + 1], col_offset, colidxDtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowDtrans[irow + 1] - startRowDtrans[irow]);
         col_offset += mz0;
      }

      /* Append the last two dense blocks sum X1^T Fi^T and X1^T Gi^T. */
      assert_if_then_else(eliminate_c, col_offset == nx0 + my0, col_offset == nx0 + my0 + mz0);
      appendRowDense(col_offset, col_offset + myl + mzl, nnzcount, jcolM_SC);
      krowM_SC[irow + 1] += myl + mzl;

      assert(nnzcount == krowM_SC[irow + 1]);
   }

   /* Initialize the pattern of
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T  F00T  G00T ]
    * for eliminate_c == true or
    *   [ 0  Q00  A00T  C00T  F00T  G00T ]
    * for eliminate_c == false.
    */
   for (int irow = n_true_link_vars; irow < nx0; ++irow) {
      int col_offset = irow;
      krowM_SC[irow + 1] = krowM_SC[irow];

      /* If eliminate_C == true, append Q00 - C00T Om0^-1 C00T, else append only a diagonal. We are not guaranteed that CtDC contains a diagonal. So
       * we always append the diagonal element first, then, if eliminate_c == true the rest of the row. */
      jcolM_SC[nnzcount] = irow;
      ++nnzcount;
      ++krowM_SC[irow + 1];

      if (eliminate_c) {
         const int n_appended =
               appendRowSparseStartingFromCol(CTDC->krowM()[irow], CTDC->krowM()[irow + 1], 0, irow + 1, CTDC->jcolM(), nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += n_appended;
      }
      col_offset += (nx0 - irow);
      assert(col_offset == nx0);

      /* Append A00T. */
      if (my0 > 0) {
         appendRowSparse(startRowBtrans[irow], startRowBtrans[irow + 1], col_offset, colidxBtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowBtrans[irow + 1] - startRowBtrans[irow]);
         col_offset += my0;
      }

      /* If we did not eliminate it, append C00T. */
      if (!eliminate_c && mz0 > 0) {
         appendRowSparse(startRowDtrans[irow], startRowDtrans[irow + 1], col_offset, colidxDtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowDtrans[irow + 1] - startRowDtrans[irow]);
         col_offset += mz0;
      }

      /* Append F00T. */
      if (myl > 0) {
         appendRowSparse(startRowFtrans[irow], startRowFtrans[irow + 1], col_offset, colidxFtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowFtrans[irow + 1] - startRowFtrans[irow]);
         col_offset += myl;
      }

      /* Append G00T. */
      if (mzl > 0) {
         appendRowSparse(startRowGtrans[irow], startRowGtrans[irow + 1], col_offset, colidxGtrans, nnzcount, jcolM_SC);
         krowM_SC[irow + 1] += (startRowGtrans[irow + 1] - startRowGtrans[irow]);
      }

      assert(krowM_SC[irow + 1] == nnzcount);
   }

   /* Add empty diagonal below A0; PARDISO requires this. */
   for (int irow = nx0; irow < nx0 + my0; ++irow) {
      jcolM_SC[nnzcount] = irow;
      ++nnzcount;
      krowM_SC[irow + 1] = krowM_SC[irow] + 1;
   }

   /* If we did not eliminate C0, add the diagonal Om0 for C0. */
   if (!eliminate_c) {
      for (int irow = nx0 + my0; irow < nx0 + my0 + mz0; ++irow) {
         jcolM_SC[nnzcount] = irow;
         ++nnzcount;
         krowM_SC[irow + 1] = krowM_SC[irow] + 1;
      }
   }

   /* Now put the linking blocks with inner two-link sparsity structure. */
   int blockStartrow = 0;
   const int row_offset_eq_border = eliminate_c ? nx0 + my0 : nx0 + my0 + mz0;
   const int row_offset_ineq_border = row_offset_eq_border + myl;

   const int n2linksRowsEq = n2linkRowsEq();
   const int bordersizeEq = linkStartBlockIdA.size() - n2linksRowsEq;
   const int borderstartEq = row_offset_eq_border + n2linksRowsEq;
   const int n2linksRowsIneq = n2linkRowsIneq();
   const int bordersizeIneq = linkStartBlockIdC.size() - n2linksRowsIneq;
   const int borderstartIneq = row_offset_ineq_border + n2linksRowsIneq;

   assert(bordersizeEq >= 0 && n2linksRowsEq <= myl);
   assert(bordersizeIneq >= 0 && n2linksRowsIneq <= mzl);

   /* Append the equality linking part and the mixed part. */
   for (int irow = row_offset_eq_border, ieq = 0, colIdxOffset = 0, blockStartrowMix = 0; irow < row_offset_ineq_border; ++irow, ++ieq) {
      int blockrownnz =
            appendDiagBlocks(linkStartBlockIdA, linkStartBlockLengthsA, borderstartEq, bordersizeEq, irow, ieq, blockStartrow, nnzcount, jcolM_SC);

      blockrownnz += appendMixedBlocks(linkStartBlockIdA, linkStartBlockIdC, linkStartBlockLengthsA, linkStartBlockLengthsC, row_offset_ineq_border,
            bordersizeIneq, ieq, colIdxOffset, blockStartrowMix, nnzcount, jcolM_SC);

      assert(blockStartrowMix == blockStartrow);
      krowM_SC[irow + 1] = krowM_SC[irow] + blockrownnz;
   }

   blockStartrow = 0;
   /* Append the inequality linking part. */
   for (int irow = row_offset_ineq_border, iineq = 0; irow < row_offset_ineq_border + mzl; ++irow, ++iineq) {
      const int blockrownnz = appendDiagBlocks(
            linkStartBlockIdC, linkStartBlockLengthsC, borderstartIneq, bordersizeIneq, irow, iineq, blockStartrow, nnzcount, jcolM_SC);

      krowM_SC[irow + 1] = krowM_SC[irow] + blockrownnz;
   }

   assert(nnzcount == krowM_SC[size_SC]);
   assert(nnzcount == nnz_SC);

   return std::make_unique<SparseSymmetricMatrix>(size_SC, nnzcount, krowM_SC, jcolM_SC, M_SC, 1, false);
}
