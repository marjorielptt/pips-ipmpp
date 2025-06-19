#pragma once

#include "StochPresolverBase.h"

/** Permutation presolver.
 *
 * Moves rows in [A/C_i B/D_i] to B/D_0.
 *
 * Moves linking rows in [BL/DL_0 BL/DL_1 .. BL/DL_N] to [A/C_i B/D_i] or B/D_0.
 *
 * Moving rows required communication among the MPI processes.
 *
 * TODO: also move columns. Make linking columns local if possible.
 */
class StochPresolverPermutation : public StochPresolverBase {
public:
   StochPresolverPermutation(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverPermutation() override = default;

   PresolveStatus applyPresolving(int& num_fixed_cols, int& num_aggr_cols, int& num_chg_bounds,
      int& num_rows_removed, int& num_rows_tightened) override;

private:
   /** Collect rows k in [A/C_i B/D_i] with (B/D_i)k. is empty (and which can be permuted into B/D_0). */
   void collect_nonlink_rows_with_empty_bmat(SystemType system, std::vector<ROW_INDEX>& rows_with_empty_bmat, int& nnz_rows);

   /** Collect linking rows k which can either be permuted to B/D_0, e.g., all (BL_i/DL_i)k. are empty for i > 0. Or, collect linking rows k which can
    * be permuted to a local linking row. This would mean that for (BL_i/DL_i)k. are empty for all but one i, i > 0. For these, we also remember the
    * node they can be permuted to. */
   void collect_permutable_linking_rows(
         SystemType system, std::vector<int>& linking_to_b0, std::vector<int>& linking_to_local, std::vector<int>& linking_to_local_node);

   /** Append row which is non-zero only in A_MAT to the given arrays. If row is an equality, lhs and rhs will be equal. */
   void append_local_amat_row_to_arrays(const ROW_INDEX& row, std::vector<double>& val, std::vector<int>& idx, std::vector<double>& lhs,
         std::vector<double>& rhs, std::vector<int>& nnz);

   /** Given on each MPI process the local_rows array, consisting of rows local to this MPI process and only non-zero in A_i, allreduce these rows and
    * append them to the B/D_0 block. Returns number of moved rows. */
   size_t allreduce_and_append_to_b0(SystemType system, const std::vector<ROW_INDEX>& local_rows, int nnz_local_rows);

   /** Given a set of linking rows that can become local rows, notify all other MPI processes and move the rows from the linking part to the local
    * [A_i B_i]. Returns number of moved rows. */
   size_t allreduce_and_append_to_local_rows(
         SystemType system, const std::vector<int>& linking_to_local, const std::vector<int>& linking_to_local_node);

   /** Given a set of linking rows, move them to B/D_0. The linking rows need to be non-zero only in BL_0. Executed by all processes in sync. */
   void move_linking_rows_to_b0(SystemType system, const std::vector<int>& rows);
};
