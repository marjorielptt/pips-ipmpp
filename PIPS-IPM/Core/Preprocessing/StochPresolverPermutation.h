#pragma once

#include "StochPresolverBase.h"

/** Permutation presolver.
 *
 * Given PIPS problem (only equalities for simplification)
 *
 * [ ]
 * [ ] [ ]
 * [ ]     [ ]
 * [ ]         [ ]
 * [ ] [ ] [ ] [ ]
 *
 * we apply the following permutations:
 *
 * Column permutations:
 *
 *  - Move linking columns that appear in B/Dl_0 and A/C_i for exactly one i to B/Dl_i and B/D_i.
 *
 *    [ ]                 [ ]
 *    [ ] [ ]             [ ] [ ]
 *    [|]     [ ]     ->  [ ]     [|]
 *    [ ]         [ ]     [ ]         [ ]
 *    [|] [ ] [ ] [ ]     [ ] [ ] [|] [ ]
 *             ^
 *     |_______|
 *
 *  - Move local columns that appear only in B/Dl_i to B/Dl_0. These are treated special by PIPS (0-link variables).
 *
 *    [ ]                 [ ]
 *    [ ] [ ]             [ ] [ ]
 *    [ ]     [ ]     ->  [ ]     [ ]
 *    [ ]         [ ]     [ ]         [ ]
 *    [ ] [ ] [ ] [|]     [|] [ ] [ ] [ ]
 *     ^
 *     |___________|
 *
 * Row permutations:
 *
 *  - Moves rows in [A/C_i B/D_i] to B/D_0.
 *
 *    -> [ ]                 [-]
 *    |  [ ] [ ]             [ ] [ ]
 *    -- [-]     [ ]     ->  [ ]     [ ]
 *       [ ]         [ ]     [ ]         [ ]
 *       [ ] [ ] [ ] [ ]     [ ] [ ] [ ] [ ]
 *
 *  - Move linking rows in only B/Dl_0 to B/D_0
 *
 *    -> [ ]                 [-]
 *    |  [ ] [ ]             [ ] [ ]
 *    |  [ ]     [ ]     ->  [ ]     [ ]
 *    |  [ ]         [ ]     [ ]         [ ]
 *    -- [-] [ ] [ ] [ ]     [ ] [ ] [ ] [ ]
 *
 *  - Move linking rows in only B/Dl_0 and B/Dl_i for exactly one i to A/C_i and B/D_i
 *
 *       [ ]                 [ ]
 *       [ ] [ ]             [ ] [ ]
 *    -> [ ]     [ ]     ->  [-]     [-]
 *    |  [ ]         [ ]     [ ]         [ ]
 *    -- [-] [ ] [-] [ ]     [ ] [ ] [ ] [ ]
 *
 */
class StochPresolverPermutation : public StochPresolverBase {
public:
   StochPresolverPermutation(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverPermutation() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "Permutation"; }

protected:
   void run(bool& is_infeasible, bool& is_unbounded) override;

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
    * append them to the B/D_0 block. */
   void allreduce_and_append_to_b0(SystemType system, const std::vector<ROW_INDEX>& local_rows, int nnz_local_rows);

   /** Given a set of linking rows that can become local rows, notify all other MPI processes and move the rows from the linking part to the local
    * [A_i B_i]. */
   void allreduce_and_append_to_local_rows(
         SystemType system, const std::vector<int>& linking_to_local, const std::vector<int>& linking_to_local_node);

   /** Given a set of linking rows, move them to B/D_0. The linking rows need to be non-zero only in BL_0. Executed by all processes in sync. */
   void move_linking_rows_to_b0(SystemType system, const std::vector<int>& rows);

   /** Iterate all linking columns. If the linking column j appears in B/D0 for node 0 or A/Ci for node i, add one to column_in_node[j] and
    * set last_node[j] = node. */
   void count_nonempty_columns(int node, std::vector<int>& column_in_node, std::vector<int>& last_node) const;

   /** Columns are movable if they appear in exactly one set of A_i/C_i/Bl_i/Dl_i (and have not become 0-link variables during row permutation).
    *
    * For each linking column:
    *  - On each process, in block_per_column, count the number of non-root blocks pairs A/C_i a column appears in. This is done in
    * count_nonempty_columns. Simultaneously, remember the last block a column appeared in in linking_to_local.
    *  - Sum block_per_column for each linking column over all MPI processes. This gives, on each process, the number of non-root block pairs (e.g.
    * A/C_i) a column appears in.
    *  - Count whether the column appears in the root node B/D_0. This will set linking_to_local to -1 if a column appears non-empty in the root node.
    * As the root node is the same on all processes, we do not allreduce this result.
    *  - Set linking_to_local[i] to -1 if a column appears in more than one block, e.g. block_per_column[i] > 1;
    *  - Now, each process has linking_to_local[i] == -1 if either the column appears in the root node (and) or the column appears in more than two
    * blocks; linking_to_local[i] = j > -1 only if the column appears on this process in exactly one block pair A/C_j.
    *  - We max linking_to_local over all processes and obtain for each linking column the node j this column can be moved to (not necessarily on this
    * process!) or -1 if the column cannot be moved.
    *
    * On exit:
    *   linking_to_local[i] == -1 if the column cannot be moved
    *   linking_to_local[i] == j > -1 if the column can be moved to a local column in A/C_j.
    */
   void collect_permutable_linking_columns(std::vector<int>& linking_to_local) const;

   /** For each linking column, if linking_to_local >= 0, move the column to a local column in that node.
    *
    * During postsolve, we move the local column back into the linking columns. This requires communication of the local column's values from the
    * owning process to all other processes. We thus put a postsolve event on the stack of every MPI process for each moved column. Non-owning
    * processes put an EMTPY_COL() as target on the poststack signalling, that they are about to reintroduce a linking column they do not own.
    */
   void move_linking_columns_to_local(const std::vector<int>& linking_to_local);

   /** Append column which is non-zero only in BL_MAT to the given arrays. If row is an equality, lhs and rhs will be equal. */
   void append_local_linking_only_column_to_arrays(const COL_INDEX& col, std::vector<double>& col_val_eq, std::vector<int>& col_idx_eq,
         std::vector<double>& col_val_ineq, std::vector<int>& col_idx_ineq, std::vector<double>& col_lb, std::vector<double>& col_ub,
         std::vector<double>& col_obj, std::vector<int>& col_nnz_eq, std::vector<int>& col_nnz_ineq);

   /** Collect local columns that appear only in B/Dl_i and should be moved to B/Dl_0 (become 0-link variables). */
   void collect_permutable_local_columns(std::vector<COL_INDEX>& local_columns, int& nnz_eq_local_columns, int& nnz_ineq_local_columns) const;

   /** Given on each process the columns that can be moved to B/Dl_0, move the columns. */
   void move_local_columns_to_linking(const std::vector<COL_INDEX>& local_to_linking, int nnz_eq_local_columns, int nnz_ineq_local_columns);

   /** Applies the row permutation.
    *
    * We
    *  - move linking rows that only appear in B/Dl0 to B/D0.
    *  - move linking rows that appear in only one B/Dli to a local row [A/C_i | B/D_i].
    *  - move local rows that appear only in A/C_i to B/D0.
    */
   void permute_rows();

   /** Applies the column permutation.
    *
    * We
    *  - move columns that appear in only one set of A_i/C_i and Bl_0/Dl_0 (so for exactly one i) to B_i/Bl_i/D_i/Dl_i (they become local) if the
    * column is non-empty in A_i/C_i.
    *  - move columns that appear only in B/Bl_i to B/Dl_0.
    */
   void permute_columns();
};
