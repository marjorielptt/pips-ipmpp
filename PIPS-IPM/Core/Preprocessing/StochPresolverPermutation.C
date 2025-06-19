#include "StochPresolverPermutation.h"

// #define PIPS_DEBUG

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

   const int n_linking = system == SystemType::EQUALITY_SYSTEM ? n_linking_rows_eq : n_linking_rows_ineq;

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
      PIPSdebugMessage("Gathered %zu new %s A0 rows.\n", row_nnz_gathered.size(), to_string(system).c_str());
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
      PIPSdebugMessage("Moving %zu linking rows to local rows\n", n_moved);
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

PresolveStatus StochPresolverPermutation::applyPresolving(int& num_fixed_cols, int& num_aggr_cols, int& num_chg_bounds,
      int& num_rows_removed, int& num_rows_tightened) {
   bool applied = false;
   int n_moved = 0;

   assert(presolve_data.presolve_dataInSync());
   assert(presolve_data.reductionsEmpty());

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
   if (my_rank == 0)
      n_moved += linking_to_b0.size() + linking_to_d0.size();

   if (linking_to_b0.size() > 0 || linking_to_d0.size() > 0) {
      applied = true;
   }

   /* Communicate and move local rows into B/D_0. */
   const size_t moved_local_to_b0 = allreduce_and_append_to_b0(SystemType::EQUALITY_SYSTEM, local_rows_to_b0, nnz_local_rows_to_b0);
   const size_t moved_local_to_d0 = allreduce_and_append_to_b0(SystemType::INEQUALITY_SYSTEM, local_rows_to_d0, nnz_local_rows_to_d0);

   if (moved_local_to_b0 > 0 || moved_local_to_d0 > 0) {

      applied = true;
   }

   /* Finally, communicate linking rows that will become local rows. */
   const bool moved_linking_to_local_eq =
         allreduce_and_append_to_local_rows(SystemType::EQUALITY_SYSTEM, linking_to_local_eq, linking_to_local_node_eq);
   const bool moved_linking_to_local_ineq =
         allreduce_and_append_to_local_rows(SystemType::INEQUALITY_SYSTEM, linking_to_local_ineq, linking_to_local_node_ineq);

   if (moved_linking_to_local_eq || moved_linking_to_local_ineq)
      applied = true;

   presolve_data.allreduceAndApplyNnzChanges();
   assert(presolve_data.reductionsEmpty());

   return PresolveStatus::OKAY;
   //return applied;
}
