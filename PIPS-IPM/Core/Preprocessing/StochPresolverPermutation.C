#include "StochPresolverPermutation.h"

StochPresolverPermutation::StochPresolverPermutation(PresolveData& presolve_data, const DistributedProblem& origProb)
    : StochPresolverBase(presolve_data, origProb) {
}

/** Collect rows k in [A/C_i B/D_i] with (B/D_i)k. is empty (and which can be permuted into B/D_0). */
std::vector<ROW_INDEX> StochPresolverPermutation::collect_nonlink_rows_with_empty_bmat(SystemType system) {
   std::vector<ROW_INDEX> rows_with_empty_bmat;

   for (int child = 0; child < nChildren; ++child) {
      if (presolve_data.nodeIsDummy(child))
         continue;

      updatePointersForCurrentNode(child, system);

      /* Iterate B_MAT and collect rows for which B_MAT is empty. */
      for (int i_row = 0; i_row < currBmat->n_rows(); ++i_row) {
         ROW_INDEX row(system, child, child, false);

         /* We skip singleton rows and leave them to the singleton presolver. */
         if (presolve_data.was_removed(row) || presolve_data.get_nnz(row) <= 1)
            continue;

         /* If B_MAT is empty, remember this row. */
         if (currBmat->get_row_nnz(i_row) == 0)
            rows_with_empty_bmat.emplace_back(std::move(row));
      }
   }
   return rows_with_empty_bmat;
}

/** Collect linking rows k which can either be permuted to B/D_0, e.g., all (BL_i/DL_i)k. are empty for i > 0. Or, collect linking rows k which can be
 * permuted to a local linking row. This would mean that for (BL_i/DL_i)k. are empty for all but one i, i > 0. */
void StochPresolverPermutation::collect_permutable_linking_rows(
      SystemType system, std::vector<int>& linking_to_b0, std::vector<ROW_INDEX>& linking_to_local) {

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

      nnz_without_bl0[i_row] = presolve_data.get_nnz(row) - currBlmat->get_row_nnz(i_row);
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
         int row_nnz = currBlmat->get_row_nnz(i_row);

         if (row_nnz == 0)
            continue;

         if (nnz_without_bl0[i_row] == currBlmat->get_row_nnz(i_row)) {
            /* If all remaining non-zeros are in this matrix, the row can become a local row. */
            is_candidate[i_row] = false;
            linking_to_local.emplace_back(system, -1, i_row, true);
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
   updatePointersForCurrentNode(-1, system);

   const auto* val = currBlmat->getMat();
   const auto* idx = currBlmat->getJcolM();
   const auto* row_ptr = currBlmat->getRowPtr();

   const auto& lhs = (system == SystemType::EQUALITY_SYSTEM) ? *currEqRhs : *currIneqLhs;
   const auto& rhs = (system == SystemType::EQUALITY_SYSTEM) ? *currEqRhs : *currIneqRhs;

   for (const auto& row : rows) {
      const ROW_INDEX old_row(system, -1, row, true);
      const int row_start = row_ptr[row].start;

      assert(PIPS_MPIisValueEqual(row));
      assert(presolve_data.get_nnz(ROW_INDEX(system, -1, row, true)) == currBlmat->get_row_nnz(row));

      auto new_row = presolve_data.append_row(
            system, -1, val + row_start, idx + row_start, currBlmat->get_row_nnz(row), nullptr, nullptr, 0, lhs[row], rhs[row]);

      // TODO: is the order important here?
      presolve_data.postsolver->notifyRowMoved(old_row, new_row);
      presolve_data.removeRow(old_row);
   }
}

bool StochPresolverPermutation::applyPresolving() {
   bool applied = false;

   assert(presolve_data.presolve_dataInSync());
   assert(presolve_data.reductionsEmpty());

   /* Detect rows in [A/C_i B/D_i] which this process wants to move to B/D_0. */
   std::vector<ROW_INDEX> local_rows_to_b0 = collect_nonlink_rows_with_empty_bmat(SystemType::EQUALITY_SYSTEM);
   std::vector<ROW_INDEX> local_rows_to_d0 = collect_nonlink_rows_with_empty_bmat(SystemType::INEQUALITY_SYSTEM);

   /* Detect rows in [BL/DL_0 BL/DL_1 .. BL/DL_N] which go into B/D_0 or [A/C_i B/D_i].
    * Rows that go into B/D_0 are detected by all processes at once and don't require any MPI communication later one.
    * Rows that are local linking rows only need to be communicated to the other processes as 'moved'. */
   std::vector<int> linking_to_b0;
   std::vector<ROW_INDEX> linking_to_local_eq;
   collect_permutable_linking_rows(SystemType::EQUALITY_SYSTEM, linking_to_b0, linking_to_local_eq);

   std::vector<int> linking_to_d0;
   std::vector<ROW_INDEX> linking_to_local_ineq;
   collect_permutable_linking_rows(SystemType::INEQUALITY_SYSTEM, linking_to_d0, linking_to_local_ineq);

   /* Now, communicate the findings. Linking rows going into B/D_0 can be moved right away. Linking rows becoming local rows need to be communicated
    * to the other processes, before they actually get moved. Finally, local rows that go into B/D_0 need to be communicated and all their data needs
    * to be allgathered to all processes. */
   move_linking_rows_to_b0(SystemType::EQUALITY_SYSTEM, linking_to_b0);
   move_linking_rows_to_b0(SystemType::INEQUALITY_SYSTEM, linking_to_d0);

   if (linking_to_b0.size() > 0 || linking_to_d0.size() > 0)
      applied = true;

   //    allreduce_and_append_to_b0(SystemType::EQUALITY_SYSTEM, local_rows_to_b0);
   //    allreduce_and_append_to_b0(SystemType::INEQUALITY_SYSTEM, local_rows_to_d0);
   return applied;
}

// int PresolveData::countEmptyRowsBDmat() {
//     int n_empty_eqs_loc{};
//     int n_empty_ineqs_loc{};
//     int nnz_empyt_eqs{};
//     int nnz_empty_ineqs{};

//     /* Count empty Bmat rows and Dmat rows. */
//     for (int child = 0; child < nChildren; ++child) {
//        if (nodeIsDummy(child))
//           continue;
//        const SparseStorageDynamic& bmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child,
//        BlockType::B_MAT)->getStorageDynamic(); const SparseStorageDynamic& dmat =
//        getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();

//        for (int row = 0; row < bmat.n_rows(); ++row) {
//           const ROW_INDEX row_INDEX(SystemType::EQUALITY_SYSTEM, child, row, false);
//           if (bmat.getRowPtr(row).start == bmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
//           {
//              nnz_empyt_eqs += get_nnz(row_INDEX);
//              ++n_empty_eqs_loc;
//           }
//        }

//        for (int row = 0; row < dmat.n_rows(); ++row) {
//           const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, child, row, false);
//           if (dmat.getRowPtr(row).start == dmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
//           {
//              nnz_empty_ineqs += get_nnz(row_INDEX);
//              ++n_empty_ineqs_loc;
//           }
//        }
//     }

//     int n_empty_eqs = PIPS_MPIgetSum(n_empty_eqs_loc);
//     int n_empty_ineqs = PIPS_MPIgetSum(n_empty_ineqs_loc);

//     if (n_empty_eqs + n_empty_ineqs == 0)
//        return 0;

//     /* Initialize storaged for moving the rows to the A0 block. */
//     std::vector<double> a_row_val;
//     std::vector<double> a_row_rhs;
//     std::vector<int> a_row_idx;
//     std::vector<int> a_row_ptr;
//     std::vector<ROW_INDEX> my_a_rows;

//     a_row_val.reserve(nnz_empyt_eqs);
//     a_row_rhs.reserve(n_empty_eqs_loc);
//     a_row_idx.reserve(nnz_empyt_eqs);
//     a_row_ptr.reserve(n_empty_eqs_loc + 1);
//     my_a_rows.reserve(n_empty_eqs_loc);

//     std::vector<double> c_row_val;
//     std::vector<double> c_row_lhs;
//     std::vector<double> c_row_rhs;
//     std::vector<int> c_row_idx;
//     std::vector<int> c_row_ptr;
//     std::vector<ROW_INDEX> my_c_rows;

//     c_row_val.reserve(nnz_empty_ineqs);
//     c_row_lhs.reserve(n_empty_ineqs_loc);
//     c_row_rhs.reserve(n_empty_ineqs_loc);
//     c_row_idx.reserve(nnz_empty_ineqs);
//     c_row_ptr.reserve(n_empty_ineqs_loc + 1);
//     my_c_rows.reserve(n_empty_ineqs_loc);

//     /* Repeat the above loop and collect the A_i/C_i part of the empty B_i/D_i rows in CSR. Directly delete the rows from this process. */
//     a_row_ptr.push_back(0);
//     c_row_ptr.push_back(0);

//     for (int child = 0; child < nChildren; ++child) {
//        if (nodeIsDummy(child))
//           continue;
//        const SparseStorageDynamic& amat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child,
//        BlockType::A_MAT)->getStorageDynamic(); const SparseStorageDynamic& bmat =
//        getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();

//        for (int row = 0; row < bmat.n_rows(); ++row) {
//           const ROW_INDEX row_INDEX(SystemType::EQUALITY_SYSTEM, child, row, false);
//           if (bmat.getRowPtr(row).start == bmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
//           {
//              auto row_ptr = amat.getRowPtr(row);
//              const auto* mat = amat.getMat();
//              const auto* idx = amat.getJcolM();

//              /* Push back A's elements into the buffers. */
//              a_row_val.insert(a_row_val.end(), mat + row_ptr.start, mat + row_ptr.end);
//              a_row_idx.insert(a_row_idx.end(), idx + row_ptr.start, idx + row_ptr.end);
//              a_row_ptr.push_back(a_row_ptr.back() + row_ptr.end - row_ptr.start);

//              my_a_rows.push_back(row_INDEX);

//              const auto [lhs, rhs] = get_bounds(row_INDEX);
//              assert(lhs == rhs);
//              a_row_rhs.push_back(rhs);
//           }
//        }

//        const SparseStorageDynamic& cmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child,
//        BlockType::A_MAT)->getStorageDynamic(); const SparseStorageDynamic& dmat =
//        getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();

//        for (int row = 0; row < dmat.n_rows(); ++row) {
//           const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, child, row, false);
//           if (dmat.getRowPtr(row).start == dmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
//           {
//              auto row_ptr = cmat.getRowPtr(row);
//              const auto* mat = cmat.getMat();
//              const auto* idx = cmat.getJcolM();

//              /* Push back C's elements into the buffers. */
//              c_row_val.insert(c_row_val.end(), mat + row_ptr.start, mat + row_ptr.end);
//              c_row_idx.insert(c_row_idx.end(), idx + row_ptr.start, idx + row_ptr.end);
//              c_row_ptr.push_back(c_row_ptr.back() + row_ptr.end - row_ptr.start);

//              my_c_rows.push_back(row_INDEX);

//              const auto [lhs, rhs] = get_bounds(row_INDEX);
//              assert(lhs <= rhs);
//              c_row_lhs.push_back(lhs);
//              c_row_rhs.push_back(rhs);
//           }
//        }
//     }

//     /* Allreduce the local vectors. */
//     int my_a_row_ptr_beg;
//     int my_a_row_ptr_end;

//     auto a_row_val_gathered = PIPS_MPIallgather(a_row_val);
//     auto a_row_rhs_gathered = PIPS_MPIallgather(a_row_rhs);
//     auto a_row_idx_gathered = PIPS_MPIallgather(a_row_idx);
//     auto a_row_ptr_gathered = PIPS_MPIallgather(a_row_ptr, my_a_row_ptr_beg, my_a_row_ptr_end);

//     if (PIPS_MPIgetRank() == 0)
//        std::cout << "Gathered " << a_row_ptr_gathered.size() - PIPS_MPIgetSize() << " new A0 rows.\n";

//     /* Append rows to A_0. */
//     int offset = 0;
//     int a_rows_appended{};
//     int my_a_rows_appended{};
//     for (int row_ptr = 0; row_ptr < n_a_ptr_gathered - 1; ++row_ptr)
//     {
//        int row_beg = a_row_ptr_gathered[row_ptr];
//        int row_end = a_row_ptr_gathered[row_ptr + 1];

//        /* If we are starting from 0 again, then we are treating the row's of the next process. */
//        if (row_end == 0)
//        {
//           offset += row_beg;
//           continue;
//        }

//        row_beg += offset;
//        row_end += offset;

//        const ROW_INDEX target(SystemType::EQUALITY_SYSTEM, -1, nnzs_row_A->first->length(), false);

//        /* Append the row in row_beg...row_end. If this was one of our rows, then we will be required to postsolve this properly. */
//        if (my_a_row_ptr_pos == row_ptr && my_a_rows_appended < n_empty_eqs_loc)
//        {
//           const ROW_INDEX& source = my_a_rows[my_a_rows_appended];

//           /* Call postsolver and register that this row has been moved. */
//           postsolver->notifyRowMoved(source, target);
//           removeRow(source);

//           /* The postsolve operation will take the reduced solution, got to this row in A0 and simply copy the values. Still, we need to mark this
//           row as 'skip'
//            * for padding.
//            */
//           ++my_a_rows_appended;
//           my_a_row_ptr_pos = row_ptr + 1;
//        }
//        else
//        {
//           const ROW_INDEX& source = ROW_INDEX::EMPTY_ROW();
//           /* Call postsolver and mark this row as appended. */
//           postsolver->notifyRowMoved(source, target);
//        }

//        assert(row_beg < row_end);
//        std::vector<double> vals(a_row_val_gathered + row_beg, a_row_val_gathered + row_end);
//        std::vector<int> ind(a_row_idx_gathered + row_beg, a_row_idx_gathered + row_end);
//        /* Append row to A_0. */
//        appendRow(SystemType::EQUALITY_SYSTEM, vals, ind, a_row_rhs_gathered[a_rows_appended], a_row_rhs_gathered[a_rows_appended]);
//        ++a_rows_appended;
//     }
//     assert(a_rows_appended == n_empty_eqs);
//     assert(my_a_rows_appended == n_empty_eqs_loc);

//     if (n_empty_eqs > 0)
//     {
//        dynamic_cast<SparseMatrix&>(*getSystemMatrix(SystemType::EQUALITY_SYSTEM).Bmat).updateTransposed();
//     }

//     /* These have been allocated in PIPS_MPIallgather. */
//     int my_c_row_ptr_beg;
//     int my_c_row_ptr_end;

//     auto c_row_val_gathered = PIPS_MPIallgather(c_row_val);
//     auto c_row_lhs_gathered = PIPS_MPIallgather(c_row_lhs);
//     auto c_row_rhs_gathered = PIPS_MPIallgather(c_row_rhs);
//     auto c_row_idx_gathered = PIPS_MPIallgather(c_row_idx);
//     auto c_row_ptr_gathered = PIPS_MPIallgather(c_row_ptr, my_c_row_ptr_beg, my_c_row_ptr_end);

//     if (PIPS_MPIgetRank() == 0)
//        std::cout << "Gathered " << n_c_ptr_gathered - PIPS_MPIgetSize() << " new C0 rows.\n";

//     /* Append rows to C_0. */
//     offset = 0;
//     int c_rows_appended{};
//     int my_c_rows_appended{};
//     for (int row_ptr = 0; row_ptr < n_c_ptr_gathered - 1; ++row_ptr)
//     {
//        int row_beg = c_row_ptr_gathered[row_ptr];
//        int row_end = c_row_ptr_gathered[row_ptr + 1];

//        /* If we are starting from 0 again, then we are treating the row's of the next process. */
//        if (row_end == 0)
//        {
//           offset += row_beg;
//           continue;
//        }

//        row_beg += offset;
//        row_end += offset;

//        const ROW_INDEX target(SystemType::INEQUALITY_SYSTEM, -1, nnzs_row_C->first->length(), false);

//        /* Append the row in row_beg...row_end. If this was one of our rows, then we will be required to postsolve this properly. */
//        if (my_c_row_ptr_pos == row_ptr && my_c_rows_appended < n_empty_ineqs_loc)
//        {
//           const ROW_INDEX& source = my_c_rows[my_c_rows_appended];

//           /* Call postsolver and register that this row has been moved. */
//           postsolver->notifyRowMoved(source, target);
//           removeRow(source);
//           /* The postsolve operation will take the reduced solution, got to this row in A0 and simply copy the values. Still, we need to mark this
//           row as 'skip'
//            * for padding.
//            */
//           ++my_c_rows_appended;
//           my_c_row_ptr_pos = row_ptr + 1;
//        }
//        else
//        {
//           const ROW_INDEX source = ROW_INDEX::EMPTY_ROW();

//           /* Call postsolver and register that this row has been moved. */
//           postsolver->notifyRowMoved(source, target);
//        }

//        assert(row_beg < row_end);

//        std::vector<double> vals(c_row_val_gathered + row_beg, c_row_val_gathered + row_end);
//        std::vector<int> ind(c_row_idx_gathered + row_beg, c_row_idx_gathered + row_end);
//        /* Append row to C_0. */
//        appendRow(SystemType::INEQUALITY_SYSTEM, vals, ind, c_row_lhs_gathered[c_rows_appended], c_row_rhs_gathered[c_rows_appended]);
//        ++c_rows_appended;
//     }
//     assert(c_rows_appended == n_empty_ineqs);
//     assert(my_c_rows_appended == n_empty_ineqs_loc);

//     if (n_empty_ineqs > 0)
//     {
//        dynamic_cast<SparseMatrix&>(*getSystemMatrix(SystemType::INEQUALITY_SYSTEM).Bmat).updateTransposed();
//     }

//     return n_empty_eqs + n_empty_ineqs;
//  }
