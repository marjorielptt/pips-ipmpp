// #define PIPS_DEBUG
#include "pips_debug_message.h"

#include "StochPresolverBase.h"
#include "StochPresolverPermutation.h"

StochPresolverPermutation::StochPresolverPermutation(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

/** Collect rows k in [A/C_i B/D_i] with (B/D_i)k. is empty (and which can be permuted into B/D_0). */
void StochPresolverPermutation::collect_nonlink_rows_with_empty_bmat(SystemType system, std::vector<ROW_INDEX>& rows_with_empty_bmat, int& nnz_rows) {
   nnz_rows = 0;
   for (int child = 0; child < nChildren; ++child) {
      if (presolve_data.nodeIsDummy(child))
         continue;

      updatePointersForCurrentNode(child, system);

      /* Iterate B_MAT and collect rows for which B_MAT is empty. */
      for (int i_row = 0; i_row < currBmat->n_rows(); ++i_row) {
         ROW_INDEX row(system, child, i_row, false);

         /* We skip singleton rows and leave them to the singleton presolver. */
         if (presolve_data.was_removed(row) || presolve_data.get_nnz(row) <= 1)
            continue;

         /* If B_MAT is empty, remember this row. */
         if (currBmat->get_nnz(i_row) == 0) {
            assert(currAmat->get_nnz(i_row) != 0);

            rows_with_empty_bmat.emplace_back(std::move(row));
            nnz_rows += currAmat->get_nnz(i_row);
         }
      }
   }
}

/** Collect linking rows k which can either be permuted to B/D_0, e.g., all (BL_i/DL_i)k. are empty for i > 0. Or, collect linking rows k which can be
 * permuted to a local linking row. This would mean that for (BL_i/DL_i)k. are empty for all but one i, i > 0. For these, we also remember the node
 * they can be permuted to. */
void StochPresolverPermutation::collect_permutable_linking_rows(
      SystemType system, std::vector<int>& linking_to_b0, std::vector<int>& linking_to_local, std::vector<int>& linking_to_local_node) {

   const int n_linking = presolve_data.n_linking_rows(system);

   std::vector<int> nnz_without_bl0(n_linking, 0);
   std::vector<bool> is_candidate(n_linking, true);

   /* Start with BL_0 and collect all rows which can be moved to B/D_0. Remember how many non-zeros are in each row when removing BL_0. We then
    * iterate all children and check whether the leftover non-zeros in the current BL_i make up the rest of the rows total non-zeros. If so, the row
    * can become a local row. If not and the current BL_i is none-empty, we mark the row as skippable. */
   updatePointersForCurrentNode(-1, system);

   for (int i_row = 0; i_row < n_linking; ++i_row) {
      ROW_INDEX row(system, -1, i_row, true);

      /* We skip singleton rows and leave them to the singleton presolver. */
      if (presolve_data.was_removed(row) || presolve_data.get_nnz(row) <= 1) {
         is_candidate[i_row] = false;
         continue;
      }

      nnz_without_bl0[i_row] = presolve_data.get_nnz(row) - currBlmat->get_nnz(i_row);
      assert(nnz_without_bl0[i_row] >= 0);

      /* All the rows non-zeros are in BL_0, move it to B0. */
      if (nnz_without_bl0[i_row] == 0) {
         is_candidate[i_row] = false;
         linking_to_b0.emplace_back(i_row);
      }
   }

   /* Now, iterate the remaining children and check whether any of them can become a local row. */
   for (int child = 0; child < nChildren; ++child) {
      if (presolve_data.nodeIsDummy(child))
         continue;
      updatePointersForCurrentNode(child, system);

      for (int i_row = 0; i_row < currBlmat->n_rows(); ++i_row) {
         if (!is_candidate[i_row])
            continue;
         int row_nnz = currBlmat->get_nnz(i_row);

         if (row_nnz == 0)
            continue;

         if (nnz_without_bl0[i_row] == currBlmat->get_nnz(i_row)) {
            /* If all remaining non-zeros are in this matrix, the row can become a local row. */
            is_candidate[i_row] = false;
            linking_to_local.emplace_back(i_row);
            linking_to_local_node.emplace_back(child);
         }
         else {
            /* This is a proper linking row and cannot be moved.*/
            assert(row_nnz > 0 && nnz_without_bl0[i_row] > row_nnz);
            is_candidate[i_row] = false;
         }
      }
   }
}

/** Given a set of linking rows, move them to B/D_0. The linking rows need to be non-zero only in BL_0. Executed by all processes in sync. */
void StochPresolverPermutation::move_linking_rows_to_b0(SystemType system, const std::vector<int>& rows) {
   BLOCK_INDEX block(system, BlockType::BL_MAT, -1);
   const auto& mat = presolve_data.getSparseGenMatrix(block)->getStorageDynamic();

   const auto* val = mat.get_coef();
   const auto* idx = mat.get_idx();
   const auto* row_ptr = mat.getRowPtrs();

   const auto& lhs = presolve_data.get_left_hand_sides({system, BlockType::BL_MAT, -1});
   const auto& rhs = presolve_data.get_right_hand_sides({system, BlockType::BL_MAT, -1});

   for (const auto& row : rows) {
      const ROW_INDEX old_row(system, -1, row, true);
      const int64_t row_start = row_ptr[row].start;

      assert(PIPS_MPIisValueEqual(row));
      assert(presolve_data.get_nnz(ROW_INDEX(system, -1, row, true)) == mat.get_nnz(row));

      auto new_row =
            presolve_data.append_row(system, -1, val + row_start, idx + row_start, mat.get_nnz(row), nullptr, nullptr, 0, lhs[row], rhs[row]);

      // TODO: is the order important here?
      presolve_data.postsolver->notifyRowMoved(old_row, new_row);
      presolve_data.remove_row(old_row);
   }
}

/** Append row which is non-zero only in A_MAT to the given arrays. If row is an equality, lhs and rhs will be equal. */
void StochPresolverPermutation::append_local_amat_row_to_arrays(const ROW_INDEX& row, std::vector<double>& val, std::vector<int>& idx,
      std::vector<double>& lhs, std::vector<double>& rhs, std::vector<int>& nnz) {
   assert(row.node() != -1);

   updatePointersForCurrentNode(row.node(), row.system_type());

   int i_row = row.index();
   auto row_ptr = currAmat->getRowPtr(i_row);

   /* arrays must be pre-allocated properly */
   assert(val.capacity() >= val.size() + (row_ptr.end - row_ptr.start));

   val.insert(val.end(), currAmat->get_coef() + row_ptr.start, currAmat->get_coef() + row_ptr.end);
   idx.insert(idx.end(), currAmat->get_idx() + row_ptr.start, currAmat->get_idx() + row_ptr.end);
   nnz.push_back(row_ptr.end - row_ptr.start);

   if (row.is_equality()) {
      lhs.push_back((*currEqRhs)[i_row]);
      rhs.push_back((*currEqRhs)[i_row]);
   }
   else {
      lhs.push_back((*currIneqLhs)[i_row]);
      rhs.push_back((*currIneqRhs)[i_row]);
   }
}

/** Given on each MPI process the local_rows array, consisting of rows local to this MPI process and only non-zero in A_i, allreduce these rows and
 * append them to the B/D_0 block. Returns number of moved rows. */
size_t StochPresolverPermutation::allreduce_and_append_to_b0(SystemType system, const std::vector<ROW_INDEX>& local_rows, int nnz_local_rows) {
   /* Don't do anything if there are no local_rows to move. */
   if (PIPS_MPIgetSum(local_rows.size()) == 0)
      return 0;

   std::vector<double> row_val;
   std::vector<int> row_idx;
   std::vector<double> row_lhs;
   std::vector<double> row_rhs;
   std::vector<int> row_nnz;

   row_val.reserve(nnz_local_rows);
   row_idx.reserve(nnz_local_rows);
   row_lhs.reserve(local_rows.size());
   row_rhs.reserve(local_rows.size());
   row_nnz.reserve(local_rows.size());

   /* First, gather values, indices, and lhs/rhs of all local rows into long arrays. */
   for (auto& row : local_rows) {
      assert(row.system_type() == system);
      append_local_amat_row_to_arrays(row, row_val, row_idx, row_lhs, row_rhs, row_nnz);
   }

   /* Allreduce the gathered rows. Remember, which ones are 'our' rows. */
   int my_nnz_beg, my_nnz_end;
   auto row_val_gathered = PIPS_MPIallgather(row_val);
   auto row_idx_gathered = PIPS_MPIallgather(row_idx);
   auto row_lhs_gathered = PIPS_MPIallgather(row_lhs);
   auto row_rhs_gathered = PIPS_MPIallgather(row_rhs);
   auto row_nnz_gathered = PIPS_MPIallgather(row_nnz, my_nnz_beg, my_nnz_end);

   if (my_rank == 0) {
      PIPSdebugMessage("Gathered %zu new %s A0 rows.", row_nnz_gathered.size(), to_string(system).c_str());
   }

   /* Append the rows to A_0/D_0. */
   updatePointersForCurrentNode(-1, system);

   int row_pos = 0;
   for (int i_row_gathered = 0; i_row_gathered < static_cast<int>(row_nnz_gathered.size()); ++i_row_gathered) {
      ROW_INDEX old_row;
      if (my_nnz_beg <= i_row_gathered && i_row_gathered < my_nnz_end)
         old_row = local_rows[i_row_gathered - my_nnz_beg];
      else
         old_row = ROW_INDEX::EMPTY_ROW();

      auto new_row = presolve_data.append_row(system, -1, row_val_gathered.data() + row_pos, row_idx_gathered.data() + row_pos,
            row_nnz_gathered[i_row_gathered], nullptr, nullptr, 0, row_lhs_gathered[i_row_gathered], row_rhs_gathered[i_row_gathered]);

      row_pos += row_nnz_gathered[i_row_gathered];

      // TODO: is the order important here?
      presolve_data.postsolver->notifyRowMoved(old_row, new_row);

      if (old_row != ROW_INDEX::EMPTY_ROW())
         presolve_data.remove_row(old_row);
   }

   return row_nnz_gathered.size();
}

/** Given a set of linking rows that can become local rows, notify all other MPI processes and move the rows from the linking part to the local
 * [A_i B_i]. Returns number of moved rows. */
size_t StochPresolverPermutation::allreduce_and_append_to_local_rows(
      SystemType system, const std::vector<int>& linking_to_local, const std::vector<int>& linking_to_local_node) {

   size_t n_moved = PIPS_MPIgetSum(linking_to_local.size());
   if (n_moved == 0)
      return n_moved;

   /* Allreduce the linking rows that can become local rows. Remember the postion of rows that this process will need to move. */
   int my_linking_beg, my_linking_end;
   const auto linking_to_local_gathered = PIPS_MPIallgather(linking_to_local, my_linking_beg, my_linking_end);

   if (my_rank == 0) {
      PIPSdebugMessage("Moving %zu linking rows to local rows.", n_moved);
   }

   /* We will need BL0 when moving rows to local rows. */
   updatePointersForCurrentNode(-1, system);
   const auto& bl0_mat = *currBlmat;

   /* Remove all linking rows and append ours to the nodes specified in linking_to_local_node. */
   for (int i_row_gathered = 0; i_row_gathered < static_cast<int>(linking_to_local_gathered.size()); ++i_row_gathered) {
      ROW_INDEX old_row(system, -1, linking_to_local_gathered[i_row_gathered], true);
      ROW_INDEX new_row;
      int i_link_row = linking_to_local_gathered[i_row_gathered];

      if (my_linking_beg <= i_row_gathered && i_row_gathered < my_linking_end) {
         const int new_node = linking_to_local_node[i_row_gathered - my_linking_beg];
         updatePointersForCurrentNode(new_node, system);

         const auto row_ptr_bli = currBlmat->getRowPtr(i_link_row);
         const auto row_ptr_bl0 = bl0_mat.getRowPtr(i_link_row);

         const double lhs = (system == SystemType::EQUALITY_SYSTEM) ? (*currEqRhsLink)[i_link_row] : (*currIneqLhsLink)[i_link_row];
         const double rhs = (system == SystemType::EQUALITY_SYSTEM) ? (*currEqRhsLink)[i_link_row] : (*currIneqRhsLink)[i_link_row];

         /* Our row, append it to the local B_MAT. */
         new_row = presolve_data.append_row(system, new_node, currBlmat->get_coef() + row_ptr_bli.start, currBlmat->get_idx() + row_ptr_bli.start,
               row_ptr_bli.end - row_ptr_bli.start, bl0_mat.get_coef() + row_ptr_bl0.start, bl0_mat.get_idx() + row_ptr_bl0.start,
               row_ptr_bl0.end - row_ptr_bl0.start, lhs, rhs);
      }
      else
         new_row = ROW_INDEX::EMPTY_ROW();

      // TODO: is the order important here?
      presolve_data.postsolver->notifyRowMoved(old_row, new_row);
      presolve_data.remove_row(old_row);
   }
   return n_moved;
}

/** Applies the row permutation and returns number of moved rows.
 *
 * We
 *  - move linking rows that only appear in B/Dl0 to B/D0.
 *  - move linking rows that appear in only one B/Dli to a local row [A/C_i | B/D_i].
 *  - move local rows that appear only in A/C_i to B/D0.
 *
 * We should not touch columns that can become local/enable the column permutation presolver:
 * TODO: for the last point, move only rows that contain columns appearing in more than one block. Rows [A/C_i B/D_i] where
 * any column in A/C_i only appears in A_i/C_i/Bl_0/Dl_0 should be moved to B/D_i completely instead.
 * TODO: rows in B/D0 which columns only appear in B/D0, Bl_0/Dl_0 and A/C_i for exactly one i should be moved to A/C_i. The column permutation
 * presolve will move them to B/D_i and Bl/Dl_i then. The rows and their columns become fully local.
 */
int StochPresolverPermutation::permute_rows() {
   int n_rows_moved = 0;

   /* Detect rows in [A/C_i B/D_i] which this process wants to move to B/D_0. */
   std::vector<ROW_INDEX> local_rows_to_b0;
   int nnz_local_rows_to_b0;
   collect_nonlink_rows_with_empty_bmat(SystemType::EQUALITY_SYSTEM, local_rows_to_b0, nnz_local_rows_to_b0);

   std::vector<ROW_INDEX> local_rows_to_d0;
   int nnz_local_rows_to_d0;
   collect_nonlink_rows_with_empty_bmat(SystemType::INEQUALITY_SYSTEM, local_rows_to_d0, nnz_local_rows_to_d0);

   /* Detect rows in [BL/DL_0 BL/DL_1 .. BL/DL_N] which go into B/D_0 or [A/C_i B/D_i].
    * Rows that go into B/D_0 are detected by all processes at once and don't require any MPI communication later one.
    * Rows that are local linking rows only need to be communicated to the other processes as 'moved'. */
   std::vector<int> linking_to_b0;
   std::vector<int> linking_to_local_eq;
   std::vector<int> linking_to_local_node_eq;
   collect_permutable_linking_rows(SystemType::EQUALITY_SYSTEM, linking_to_b0, linking_to_local_eq, linking_to_local_node_eq);

   std::vector<int> linking_to_d0;
   std::vector<int> linking_to_local_ineq;
   std::vector<int> linking_to_local_node_ineq;
   collect_permutable_linking_rows(SystemType::INEQUALITY_SYSTEM, linking_to_d0, linking_to_local_ineq, linking_to_local_node_ineq);

   /* Now, communicate the findings. Linking rows going into B/D_0 can be moved right away. Linking rows becoming local rows need to be communicated
    * to the other processes, before they actually get moved. Finally, local rows that go into B/D_0 need to be communicated and all their data needs
    * to be allgathered to all processes. */
   move_linking_rows_to_b0(SystemType::EQUALITY_SYSTEM, linking_to_b0);
   move_linking_rows_to_b0(SystemType::INEQUALITY_SYSTEM, linking_to_d0);

   n_rows_moved += linking_to_b0.size() + linking_to_d0.size();

   /* Communicate and move local rows into B/D_0. */
   n_rows_moved += allreduce_and_append_to_b0(SystemType::EQUALITY_SYSTEM, local_rows_to_b0, nnz_local_rows_to_b0);
   n_rows_moved += allreduce_and_append_to_b0(SystemType::INEQUALITY_SYSTEM, local_rows_to_d0, nnz_local_rows_to_d0);

   /* Finally, communicate linking rows that will become local rows. */
   n_rows_moved += allreduce_and_append_to_local_rows(SystemType::EQUALITY_SYSTEM, linking_to_local_eq, linking_to_local_node_eq);
   n_rows_moved += allreduce_and_append_to_local_rows(SystemType::INEQUALITY_SYSTEM, linking_to_local_ineq, linking_to_local_node_ineq);

   return n_rows_moved;
}

/** Iterate all linking columns. If the linking column j appears in B/D0 for node 0 or A/Ci for node i, add one to column_in_node[j] and
 * set last_node[j] = node. */
void StochPresolverPermutation::count_nonempty_columns(int node, std::vector<int>& column_in_node, std::vector<int>& last_node) const {
   assert(column_in_node.size() == last_node.size());

   if (presolve_data.nodeIsDummy(node))
      return;

   const BlockType linking_block_type = (node == -1) ? BlockType::B_MAT : BlockType::A_MAT;

   BLOCK_INDEX eq_block(SystemType::EQUALITY_SYSTEM, linking_block_type, node);
   BLOCK_INDEX ineq_block(SystemType::INEQUALITY_SYSTEM, linking_block_type, node);

   const auto& eq_mat_tp = presolve_data.getSparseGenMatrix(eq_block)->getStorageDynamicTransposed();
   const auto& ineq_mat_tp = presolve_data.getSparseGenMatrix(ineq_block)->getStorageDynamicTransposed();

   for (size_t j_col = 0; j_col < column_in_node.size(); ++j_col) {
      if (eq_mat_tp.get_nnz(j_col) + ineq_mat_tp.get_nnz(j_col) > 0) {
         ++column_in_node[j_col];
         last_node[j_col] = node;
      }
   }
}

/** Columns are movable if they appear in exactly one set of A_i/C_i/Bl_i/Dl_i (and have not become 0-link variables during row permutation, so have
 * non-empty A/C_i).
 *
 * For each linking column:
 *  - On each process, in block_per_column, count the number of non-root blocks pairs A/C_i a column appears in. This is done in
 * count_nonempty_columns. Simultaneously, remember the last block a column appeared in in linking_to_local.
 *  - Sum block_per_column for each linking column over all MPI processes. This gives, on each process, the number of non-root block pairs (e.g.
 * A/C_i) a column appears in.
 *  - Count whether the column appears in the root node B/D_0. This will set linking_to_local to -1 if a column appears non-empty in the root node. As
 * the root node is the same on all processes, we do not allreduce this result.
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
void StochPresolverPermutation::collect_permutable_linking_columns(std::vector<int>& linking_to_local) const {
   std::fill(linking_to_local.begin(), linking_to_local.end(), -1);
   std::vector<int> block_per_column(linking_to_local.size(), 0);

   for (int node = 0; node < nChildren; ++node) {
      count_nonempty_columns(node, block_per_column, linking_to_local);
   }
   PIPS_MPIsumArrayInPlace(block_per_column);

   /* Do node == -1 last, after the summation, to not count it twice. */
   count_nonempty_columns(-1, block_per_column, linking_to_local);

   /* Each column that appears in more than one node cannot be moved. Columns that only appear in the root node also cannot be moved but in that case,
    * linking_to_local is set to -1 already. */
   for (size_t j_col = 0; j_col < linking_to_local.size(); ++j_col) {
      if (block_per_column[j_col] > 1)
         linking_to_local[j_col] = -1;
   }

   /* At this point, all appearing in 2+ blocks are set to -1 on every process. Communicate the node each column will be moved to. */
   PIPS_MPImaxArrayInPlace(linking_to_local);
}

/** For each linking column, if linking_to_local >= 0, move the column to a local column in that node. Returns number of moved columns.
 *
 * During postsolve, we move the local column back into the linking columns. This requires communication of the local column's values from the owning
 * process to all other processes. We thus put a postsolve event on the stack of every MPI process for each moved column. Non-owning processes put an
 * EMTPY_COL() as target on the poststack signalling, that they are about to reintroduce a linking column they do not own.
 */
int StochPresolverPermutation::move_linking_columns_to_local(const std::vector<int>& linking_to_local) {
   int n_cols_moved = 0;

   for (size_t j_col = 0; j_col < linking_to_local.size(); ++j_col) {
      const COL_INDEX old_col(-1, j_col);

      const int target_node = linking_to_local[j_col];

      if (target_node == -1)
         continue;

      if (!presolve_data.nodeIsDummy(target_node)) {
         const auto& a_mat_tp = presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, target_node))
                                      ->getStorageDynamicTransposed();
         const auto& bl_mat_tp =
               presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1))->getStorageDynamicTransposed();
         const auto& c_mat_tp = presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, target_node))
                                      ->getStorageDynamicTransposed();
         const auto& dl_mat_tp =
               presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1))->getStorageDynamicTransposed();

         const auto row_ptr_a = a_mat_tp.getRowPtr(j_col);
         const auto nnz_a = row_ptr_a.end - row_ptr_a.start;
         const auto* val_a = a_mat_tp.get_coef() + row_ptr_a.start;
         const auto* idx_a = a_mat_tp.get_idx() + row_ptr_a.start;

         const auto row_ptr_bl = bl_mat_tp.getRowPtr(j_col);
         const auto nnz_bl = row_ptr_bl.end - row_ptr_bl.start;
         const auto* val_bl = bl_mat_tp.get_coef() + row_ptr_bl.start;
         const auto* idx_bl = bl_mat_tp.get_idx() + row_ptr_bl.start;

         const auto row_ptr_c = c_mat_tp.getRowPtr(j_col);
         const auto nnz_c = row_ptr_c.end - row_ptr_c.start;
         const auto* val_c = c_mat_tp.get_coef() + row_ptr_c.start;
         const auto* idx_c = c_mat_tp.get_idx() + row_ptr_c.start;

         const auto row_ptr_dl = dl_mat_tp.getRowPtr(j_col);
         const auto nnz_dl = row_ptr_dl.end - row_ptr_dl.start;
         const auto* val_dl = dl_mat_tp.get_coef() + row_ptr_dl.start;
         const auto* idx_dl = dl_mat_tp.get_idx() + row_ptr_dl.start;

         const auto cost = presolve_data.get_column_objective(old_col);
         const auto [lb, ub] = presolve_data.get_bounds(old_col);

         const auto new_col = presolve_data.append_column(
               target_node, val_a, idx_a, nnz_a, val_bl, idx_bl, nnz_bl, val_c, idx_c, nnz_c, val_dl, idx_dl, nnz_dl, lb, ub, cost);

         PIPSdebugMessage("Moving %s to local column in node %d", to_string(old_col).c_str(), target_node);

         presolve_data.postsolver->notify_column_moved(old_col, new_col);
      }
      else {
         const COL_INDEX empty_col = COL_INDEX::EMPTY_COL();
         presolve_data.postsolver->notify_column_moved(old_col, empty_col);
      }

      const bool update_row_activities = false;
      presolve_data.remove_column(old_col, update_row_activities);
      ++n_cols_moved;
   }

   return n_cols_moved;
}

/** Collect local columns that appear only in B/Dl_i and should be moved to B/Dl_0 (become 0-link variables). */
void StochPresolverPermutation::collect_permutable_local_columns(
      std::vector<COL_INDEX>& local_to_linking, int& nnz_eq_local_columns, int& nnz_ineq_local_columns) const {
   nnz_eq_local_columns = 0;
   nnz_ineq_local_columns = 0;

   /* Iterate all children and check whether a local column's non-zeros are equal to its total non-zeros. If so, the column appears only in B/Dl_i and
    * should be permuted. Store it in local_to_linking. */
   for (int node = 0; node < nChildren; ++node) {
      if (presolve_data.nodeIsDummy(node))
         continue;

      /* Retrieve Bl_iT and Dl_iT and the column nonzero vector of this block. */
      const auto& bl_matT =
            presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node))->getStorageDynamicTransposed();
      const auto& dl_matT =
            presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node))->getStorageDynamicTransposed();
      const auto& nnz = presolve_data.get_nnz_col(node);

      assert(nnz.length() == dl_matT.n_rows());
      assert(bl_matT.n_rows() == dl_matT.n_rows());

      /* Iterate the node's columns and check whether a column should be permuted to B/Dl_0. */
      for (int j_col = 0; j_col < bl_matT.n_rows(); ++j_col) {
         const int col_nnz = nnz[j_col];
         const int nnz_eq = bl_matT.get_nnz(j_col);
         const int nnz_ineq = dl_matT.get_nnz(j_col);

         /* Don't move deleted columns. */
         if (col_nnz == 0)
            continue;

         if (nnz_eq + nnz_ineq == col_nnz) {
            local_to_linking.emplace_back(node, j_col);
            nnz_eq_local_columns += nnz_eq;
            nnz_ineq_local_columns += nnz_ineq;

            PIPSdebugMessage("%s can be permuted to B/Dl_0.", to_string(COL_INDEX(node, j_col)).c_str());
         }
      }
   }
}

/** Append column which is non-zero only in BL_MAT to the given arrays. If row is an equality, lhs and rhs will be equal. */
void StochPresolverPermutation::append_local_linking_only_column_to_arrays(const COL_INDEX& col, std::vector<double>& col_val_eq,
      std::vector<int>& col_idx_eq, std::vector<double>& col_val_ineq, std::vector<int>& col_idx_ineq, std::vector<double>& col_lb,
      std::vector<double>& col_ub, std::vector<double>& col_obj, std::vector<int>& col_nnz_eq, std::vector<int>& col_nnz_ineq) {
   assert(col.node() != -1);

   int j_col = col.index();

   const auto& bl_matT =
         presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node()))->getStorageDynamicTransposed();
   const auto& dl_matT =
         presolve_data.getSparseGenMatrix(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()))->getStorageDynamicTransposed();

   auto col_ptr_eq = bl_matT.getRowPtr(j_col);
   auto col_ptr_ineq = dl_matT.getRowPtr(j_col);

   /* arrays must be pre-allocated properly */
   assert(col_val_eq.capacity() >= col_val_eq.size() + (col_ptr_eq.end - col_ptr_eq.start));
   assert(col_val_ineq.capacity() >= col_val_ineq.size() + (col_ptr_ineq.end - col_ptr_ineq.start));

   col_val_eq.insert(col_val_eq.end(), bl_matT.get_coef() + col_ptr_eq.start, bl_matT.get_coef() + col_ptr_eq.end);
   col_idx_eq.insert(col_idx_eq.end(), bl_matT.get_idx() + col_ptr_eq.start, bl_matT.get_idx() + col_ptr_eq.end);

   col_val_ineq.insert(col_val_ineq.end(), dl_matT.get_coef() + col_ptr_ineq.start, dl_matT.get_coef() + col_ptr_ineq.end);
   col_idx_ineq.insert(col_idx_ineq.end(), dl_matT.get_idx() + col_ptr_ineq.start, dl_matT.get_idx() + col_ptr_ineq.end);

   const auto [lb, ub] = presolve_data.get_bounds(col);

   col_lb.push_back(lb);
   col_ub.push_back(ub);
   col_obj.push_back(presolve_data.get_column_objective(col));
   col_nnz_eq.push_back(col_ptr_eq.end - col_ptr_eq.start);
   col_nnz_ineq.push_back(col_ptr_ineq.end - col_ptr_ineq.start);
}

/** Given on each process the columns that can be moved to B/Dl_0, move the columns. Return the total number of moved columns. */
int StochPresolverPermutation::move_local_columns_to_linking(
      const std::vector<COL_INDEX>& local_columns, int nnz_eq_local_columns, int nnz_ineq_local_columns) {

   /* We need to allreduce the to-be-moved columns to each process. We also need to remember the original process for postsolve. */
   std::vector<double> col_val_eq;
   std::vector<int> col_idx_eq;
   std::vector<double> col_val_ineq;
   std::vector<int> col_idx_ineq;
   std::vector<double> col_lb;
   std::vector<double> col_ub;
   std::vector<double> col_obj;
   std::vector<int> col_nnz_eq;
   std::vector<int> col_nnz_ineq;

   col_val_eq.reserve(nnz_eq_local_columns);
   col_idx_eq.reserve(nnz_eq_local_columns);
   col_val_ineq.reserve(nnz_ineq_local_columns);
   col_idx_ineq.reserve(nnz_ineq_local_columns);
   col_lb.reserve(local_columns.size());
   col_ub.reserve(local_columns.size());
   col_obj.reserve(local_columns.size());
   col_nnz_eq.reserve(local_columns.size());
   col_nnz_ineq.reserve(local_columns.size());

   /* First, gather values, indices, lb/ub, objective, and non-zeros of all local columns into long arrays. */
   for (const auto& col : local_columns) {
      append_local_linking_only_column_to_arrays(
            col, col_val_eq, col_idx_eq, col_val_ineq, col_idx_ineq, col_lb, col_ub, col_obj, col_nnz_eq, col_nnz_ineq);
   }

   /* Allreduce the gathered column. Remember, which ones are 'our' columns. */
   int my_nnz_beg, my_nnz_end;
   auto col_val_eq_gathered = PIPS_MPIallgather(col_val_eq);
   auto col_idx_eq_gathered = PIPS_MPIallgather(col_idx_eq);
   auto col_val_ineq_gathered = PIPS_MPIallgather(col_val_ineq);
   auto col_idx_ineq_gathered = PIPS_MPIallgather(col_idx_ineq);
   auto col_lb_gathered = PIPS_MPIallgather(col_lb);
   auto col_ub_gathered = PIPS_MPIallgather(col_ub);
   auto col_obj_gathered = PIPS_MPIallgather(col_obj);
   auto col_nnz_eq_gathered = PIPS_MPIallgather(col_nnz_eq);
   auto col_nnz_ineq_gathered = PIPS_MPIallgather(col_nnz_ineq, my_nnz_beg, my_nnz_end);

   if (my_rank == 0) {
      PIPSdebugMessage("Gathered %zu new B/Dl_0 columns.", col_nnz_ineq_gathered.size());
   }

   /* Append the columns to Bl_0/Dl_0. */
   int col_pos_eq = 0;
   int col_pos_ineq = 0;
   for (int i_col_gathered = 0; i_col_gathered < static_cast<int>(col_nnz_ineq_gathered.size()); ++i_col_gathered) {
      COL_INDEX old_col;
      if (my_nnz_beg <= i_col_gathered && i_col_gathered < my_nnz_end)
         old_col = local_columns[i_col_gathered - my_nnz_beg];
      else
         old_col = COL_INDEX::EMPTY_COL();

      auto new_col = presolve_data.append_column(-1, nullptr, nullptr, 0, col_val_eq_gathered.data() + col_pos_eq,
            col_idx_eq_gathered.data() + col_pos_eq, col_nnz_eq_gathered[i_col_gathered], nullptr, nullptr, 0,
            col_val_ineq_gathered.data() + col_pos_ineq, col_idx_ineq_gathered.data() + col_pos_ineq, col_nnz_ineq_gathered[i_col_gathered],
            col_lb_gathered[i_col_gathered], col_ub_gathered[i_col_gathered], col_obj_gathered[i_col_gathered]);

      col_pos_eq += col_nnz_eq_gathered[i_col_gathered];
      col_pos_ineq += col_nnz_ineq_gathered[i_col_gathered];

      presolve_data.postsolver->notify_column_moved(old_col, new_col);

      if (old_col != COL_INDEX::EMPTY_COL())
      {
         const bool update_row_activities = false;
         presolve_data.remove_column(old_col, update_row_activities);
      }
   }

   return col_nnz_ineq_gathered.size();
}

/** Applies the column permutation and returns number of moved columns.
 *
 * We
 *  - move columns that appear in only one set of A_i/C_i and Bl_0/Dl_0 (so for exactly one i) to B_i/Bl_i/D_i/Dl_i (they become local).
 *  - move columns that appear only in B/Bl_i to B/Dl_0.
 */
int StochPresolverPermutation::permute_columns() {
   int n_cols_moved = 0;

   /* Move columns in exactly one A/C_i and B/Dl_0 to B/D_i and B/Dl_i. */
   std::vector<int> linking_to_local(presolve_data.n_linking_vars());
   collect_permutable_linking_columns(linking_to_local);

   n_cols_moved = move_linking_columns_to_local(linking_to_local);

   /* Move columns in only B/Dl_i to B/D_0. */
   std::vector<COL_INDEX> local_to_linking;
   int nnz_eq_local_columns = 0;
   int nnz_ineq_local_columns = 0;

   collect_permutable_local_columns(local_to_linking, nnz_eq_local_columns, nnz_ineq_local_columns);

   n_cols_moved += move_local_columns_to_linking(local_to_linking, nnz_eq_local_columns, nnz_ineq_local_columns);

   return n_cols_moved;
}

PresolveStatus StochPresolverPermutation::applyPresolving() {
   assert(presolve_data.presolve_dataInSync());
   assert(presolve_data.reductionsEmpty());

   /* Do the column permutation. We do column permutation first as we then don't have to care for the row permutation presolver permuting rows to B/D0
    * which could break potential column permutations. */
   const auto n_cols_moved = permute_columns();
   if (my_rank == 0)
      PIPSdebugMessage("Moved %d columns in total.", n_cols_moved);

   presolve_data.allreduceAndApplyNnzChanges();

   /* Do the row permutation. */
   const auto n_rows_moved = permute_rows();
   if (my_rank == 0)
      PIPSdebugMessage("Moved %d rows in total.", n_rows_moved);

   presolve_data.allreduceAndApplyNnzChanges();

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return (n_rows_moved + n_cols_moved > 0) ? PresolveStatus::SUCCESS : PresolveStatus::DIDNOTFIND;
}
