/*
 * StochPresolverDualFixing.C
 *
 *  Created on: 02.05.2018
 *      Author: bzfkempk
 */

#include "StochPresolverDualFixing.h"
#include <vector>

StochPresolverDualFixing::StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& orig_prob) :
   StochPresolverBase(presolve_data, orig_prob), fixed_columns(0)
{
}

bool StochPresolverDualFixing::applyPresolving()
{
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   int n_fixed_cols_run = 0;

#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
      std::cout << "--- Before dual fixing:\n";
   }
   countRowsCols();
#endif

   presolve_data.startColumnFixation();

   n_fixed_cols_run += applyDualFixingNode(-1);
   if (my_rank != 0)
      n_fixed_cols_run = 0;

   for (int i = 0; i < nChildren; ++i)
      n_fixed_cols_run += applyDualFixingNode(i);

   PIPS_MPIgetSumInPlace(n_fixed_cols_run);

   fixed_columns += n_fixed_cols_run;
#ifndef NDEBUG
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "\tFixed columns in dual fixing: " << fixed_columns << "\n";
      std::cout << "--- After dual fixing:\n";
   }
   else if (my_rank == 0 && verbosity == 1) {
      std::cout << "DuFix:\t removed " << fixed_columns << " cols\n";
   }

   countRowsCols();
   if (my_rank == 0 && verbosity > 1) {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
   }
#endif

   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();
   presolve_data.allreduceLinkingVarBounds();

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return n_fixed_cols_run != 0;
}

int StochPresolverDualFixing::applyDualFixingNode(int node)
{
   if (presolve_data.nodeIsDummy(node))
      return 0;
   else if (node == -1)
      return applyDualFixingRoot();
   else
      return applyDualFixingChild(node);
}

void syncLowerUpperBlocking(const DenseVector<double>& objective, std::vector<int>& lower_blocking,
   std::vector<int>& upper_blocking) {
   PIPS_MPImaxArrayInPlace(lower_blocking);
   PIPS_MPImaxArrayInPlace(upper_blocking);
}

int StochPresolverDualFixing::applyDualFixingRoot() {
   const int n_vars_block = getCurrentStorage(SystemType::EQUALITY_SYSTEM, -1, BlockType::B_MAT).n_columns();

   std::vector<bool> equalities_empty(n_vars_block, true);
   std::vector<int> upper_blocking(n_vars_block, false);
   std::vector<int> lower_blocking(n_vars_block, false);

   checkEqualitiesEmpty(-1, BlockType::B_MAT, lower_blocking, upper_blocking, equalities_empty);
   checkEqualitiesEmpty(-1, BlockType::BL_MAT, lower_blocking, upper_blocking, equalities_empty);

   for (int i = 0; i < nChildren; ++i)
      checkEqualitiesEmpty(i, BlockType::A_MAT, lower_blocking, upper_blocking, equalities_empty);

   checkInequalitiesUpperLowerBlocking(-1, BlockType::B_MAT, lower_blocking, upper_blocking);
   checkInequalitiesUpperLowerBlocking(-1, BlockType::BL_MAT, lower_blocking, upper_blocking);

   for (int i = 0; i < nChildren; ++i)
      checkInequalitiesUpperLowerBlocking(i, BlockType::A_MAT, lower_blocking, upper_blocking);

   syncLowerUpperBlocking(getObjective(-1, BlockType::B_MAT), lower_blocking, upper_blocking);

   const int fixations = dualFixColumns(-1, lower_blocking, upper_blocking);

   std::vector<double> dual_lower_bounds(n_vars_block, INF_POS);
   std::vector<double> dual_upper_bounds(n_vars_block, INF_NEG);

   checkDualBoundTightening(-1, BlockType::B_MAT, dual_lower_bounds, dual_upper_bounds, equalities_empty);
   checkDualBoundTightening(-1, BlockType::BL_MAT, dual_lower_bounds, dual_upper_bounds, equalities_empty);

   for (int i = 0; i < nChildren; ++i)
   {
      checkDualBoundTightening(i, BlockType::A_MAT, dual_lower_bounds, dual_upper_bounds, equalities_empty);
   }

   return fixations;
}

int StochPresolverDualFixing::applyDualFixingChild(int child) {
   assert(child != -1);
   const int n_vars_block = getCurrentStorage(SystemType::EQUALITY_SYSTEM, child, BlockType::B_MAT).n_columns();

   std::vector<bool> equalities_empty(n_vars_block, true);
   std::vector<int> upper_blocking(n_vars_block, false);
   std::vector<int> lower_blocking(n_vars_block, false);

   checkEqualitiesEmpty(child, BlockType::B_MAT, lower_blocking, upper_blocking, equalities_empty);
   checkEqualitiesEmpty(child, BlockType::BL_MAT, lower_blocking, upper_blocking, equalities_empty);

   checkInequalitiesUpperLowerBlocking(child, BlockType::B_MAT, lower_blocking, upper_blocking);
   checkInequalitiesUpperLowerBlocking(child, BlockType::BL_MAT, lower_blocking, upper_blocking);

   const int fixations = dualFixColumns(child, lower_blocking, upper_blocking);

   /* now check whether we can do dual bound reduction - setting a lower bound to INF_NEG / a upper bound to INF_POS
    * will indicate that the respective bound cannot be improved - the initial values indicate that the bound has not
    * yet been set */
   std::vector<double> dual_lower_bounds(n_vars_block, INF_POS);
   std::vector<double> dual_upper_bounds(n_vars_block, INF_NEG);

   checkDualBoundTightening(child, BlockType::B_MAT, dual_lower_bounds, dual_upper_bounds, equalities_empty);
   checkDualBoundTightening(child, BlockType::BL_MAT, dual_lower_bounds, dual_upper_bounds, equalities_empty);

//   const int bounds_tightened = dualTightenBounds(child, dual_lower_bounds, dual_upper_bounds);

   return fixations;
}

void StochPresolverDualFixing::checkEqualitiesEmpty(int node, BlockType block_type,
   std::vector<int>& lower_blocking, std::vector<int>& upper_blocking, std::vector<bool>& equalities_empty) {
   if (presolve_data.nodeIsDummy(node) || (block_type == BlockType::BL_MAT && !presolve_data.hasLinking(SystemType::EQUALITY_SYSTEM)))
      return;

   const SparseStorageDynamic& mat = getCurrentTransposedStorage(SystemType::EQUALITY_SYSTEM, node, block_type);
   assert(static_cast<unsigned int>(mat.n_rows()) == lower_blocking.size());
   assert(static_cast<unsigned int>(mat.n_rows()) == upper_blocking.size());
   assert(static_cast<unsigned int>(mat.n_rows()) == equalities_empty.size());

   const int n_vars_block = mat.n_rows();
   const int node_column = block_type == BlockType::A_MAT ? -1 : node;
   for (int column = 0; column < n_vars_block; ++column) {
      const COL_INDEX colum_INDEX(node_column, column);
      if (presolve_data.was_removed(colum_INDEX) || presolve_data.get_nnz(colum_INDEX) == 0 || !mat.is_row_empty(column)) {
         upper_blocking[column] = 1;
         lower_blocking[column] = 1;
         equalities_empty[column] = false;
      }
   }
}

/** check for bounds blocking dual fixing in up or down direction */
void checkRowUpperLowerBlocking(const SparseStorageDynamic& mat, int row, const DenseVector<double>& iclow,
   const DenseVector<double>& icupp, int& lower_blocking, int& upper_blocking) {
   assert(mat.n_columns() == iclow.length());
   assert(mat.n_columns() == icupp.length());

   const int row_begin = mat.getRowPtr(row).start;
   const int row_end = mat.getRowPtr(row).end;

   for (int i = row_begin; i < row_end; ++i) {
      if (lower_blocking && upper_blocking)
         return;

      const int col = mat.getJcolM(i);
      const double val = mat.getMat(i);
      assert(val != 0);

      if (val < 0) {
         if (iclow[col] != 0) {
            upper_blocking = 1;
         }
         if (icupp[col] != 0) {
            lower_blocking = 1;
         }
      }
      else /* val > 0 since val != 0 */
      {
         if (iclow[col] != 0) {
            lower_blocking = true;
         }
         if (icupp[col] != 0) {
            upper_blocking = true;
         }
      }
   }
}

void StochPresolverDualFixing::checkInequalitiesUpperLowerBlocking(int node, BlockType block_type,
   std::vector<int>& lower_blocking, std::vector<int>& upper_blocking) {

   if (presolve_data.nodeIsDummy(node) || (block_type == BlockType::BL_MAT && !presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM)))
      return;

   const SparseStorageDynamic& mat = getCurrentTransposedStorage(SystemType::INEQUALITY_SYSTEM, node, block_type);
   assert(static_cast<unsigned int>(mat.n_rows()) == lower_blocking.size());

   const DenseVector<double>& iclow = getIclow(block_type, node);
   const DenseVector<double>& icupp = getIcupp(block_type, node);
   const DenseVector<double>& objective = getObjective(node, block_type);
   assert(objective.length() == mat.n_rows());

   /* go through all rows of transposed == cols of matrix */
   for (int column = 0; column < mat.n_rows(); ++column) {
      if ((lower_blocking[column] && upper_blocking[column]) || mat.is_row_empty(column)) {
         continue;
      }

      /* only check the objective for the first block in each column */
      if (block_type == BlockType::B_MAT) {
         const double obj_coeff = objective[column];
         if (obj_coeff < 0) {
            lower_blocking[column] = 1;
         }
         else if (obj_coeff > 0) {
            upper_blocking[column] = 1;
         }
      }

      checkRowUpperLowerBlocking(mat, column, iclow, icupp, lower_blocking[column], upper_blocking[column]);
      /* since the column is non-empty it must have a non-zero entry and at least one bound - either upper or lower
       * thus, it is blocking in at least one direction */
      assert(lower_blocking[column] || upper_blocking[column]);
   }
}

/** for all rows that have not been removed we can try and find bounds on the variables using dual arguments */
void StochPresolverDualFixing::checkDualBoundTightening(int node, BlockType block_type,
   std::vector<double>& dual_lower_bounds, std::vector<double>& dual_upper_bounds, const std::vector<bool>& equalities_empty) {
   if (presolve_data.nodeIsDummy(node) || (block_type == BlockType::BL_MAT && !presolve_data.hasLinking(SystemType::INEQUALITY_SYSTEM))) {
      return;
   }

   const SparseStorageDynamic& mat = getCurrentTransposedStorage(SystemType::INEQUALITY_SYSTEM, node, block_type);

   const bool linking_rows = (block_type == BlockType::BL_MAT);
   const DenseVector<double>& objective = getObjective(node, block_type);
   const DenseVector<double>& clow = getClow(block_type, node);
   const DenseVector<double>& cupp = getCupp(block_type, node);
   const DenseVector<double>& xlow = getXlow(node, block_type);
   const DenseVector<double>& xupp = getXupp(node, block_type);

   assert(dual_upper_bounds.size() == static_cast<size_t>(mat.n_rows()));
   assert(dual_lower_bounds.size() == static_cast<size_t>(mat.n_rows()));

   /* calculate best bounds from all rows a column appears in */
   for (int column = 0; column < mat.n_rows(); ++column) {
      if (!equalities_empty[column]) {
         continue;
      }

      // Function checks if considered row allows dual bound strengthening
      // and calculates tightest bound for this row.
      auto check_row_best_bound = [](int n_unbounded_entries, double activity, const double& bound_row,
         const double& column_coeff, const double& bound, bool bound_inf, bool& skip, double& best_bound) {
            switch (n_unbounded_entries) {
            case 0:
               assert(bound_inf);
               // calculate residual activity
               activity -= bound * column_coeff;
               break;
            case 1:
               if (bound_inf)
                  break;
            default:
               // If one of the other variables with non-zero entry is
               // unbounded, dual bound strengthening is not possible for this
               // column; skip column.
               skip = true;
               return;
            }

            // calculate candidate for new bound
            best_bound = (bound_row - activity) / column_coeff;
         };

      const int column_begin = mat.getRowPtr(column).start;
      const int column_end = mat.getRowPtr(column).end;

      const bool skip_upper_bound = (dual_upper_bounds[column] == INF_POS);
      if (objective[column] >= 0 && !skip_upper_bound) {
         bool skip = false;

         for (int row_index = column_begin; row_index < column_end; ++row_index) {
            const double val = mat.getMat(row_index);
            const int row = mat.getJcolM(row_index);
            assert(0 <= row && row < cupp.length());
            double candidate_bound;

            if (val < 0.0) {
               if (cupp[row] != INF_POS) {
                  const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, linking_rows ? -1 : node, row, linking_rows);
                  auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row_INDEX);

                  check_row_best_bound(max_unbounded, max_act, cupp[row], val, xlow[column], xlow[column] != INF_NEG,
                     skip, candidate_bound);
               }
               else {
                  continue;
               }
            }
            else {
               if (clow[row] != INF_NEG) {
                  const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, linking_rows ? -1 : node, row, linking_rows);
                  auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row_INDEX);

                  check_row_best_bound(min_unbounded, min_act, clow[row], val, xlow[column], xlow[column] != INF_NEG,
                     skip, candidate_bound);
               }
               else {
                  continue;
               }
            }

            if (skip) {
               dual_upper_bounds[column] = INF_POS;
               break;
            }

            if (candidate_bound > dual_upper_bounds[column]) {
               /* if the computed bound is already worse than the rows original bound we skip it from now on */
               if (candidate_bound > xupp[column]) {
                  dual_upper_bounds[column] = INF_POS;
                  break;
               }

               dual_upper_bounds[column] = candidate_bound;
            }
         }
      }

      const bool skip_lower_bound = (dual_lower_bounds[column] == INF_NEG);
      if (objective[column] <= 0 && !skip_lower_bound) {
         bool skip = false;

         for (int row_index = column_begin; row_index < column_end; ++row_index) {
            const double val = mat.getMat(row_index);
            const int row = mat.getJcolM(row_index);
            assert(0 <= row && row < cupp.length());

            double candidate_bound;

            if (val > 0.0) {
               if (cupp[row] != INF_POS) {
                  const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, linking_rows ? -1 : node, row, linking_rows);
                  auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row_INDEX);

                  check_row_best_bound(max_unbounded, max_act, cupp[row], val, xupp[column], xupp[column] != INF_POS,
                     skip, candidate_bound);
               }
               else {
                  continue;
               }
            }
            else {
               if (clow[row] != INF_NEG) {
                  const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, linking_rows ? -1 : node, row, linking_rows);
                  auto [min_act, max_act, min_unbounded, max_unbounded] = presolve_data.getRowActivities(row_INDEX);

                  check_row_best_bound(min_unbounded, min_act, clow[row], val, xupp[column], xupp[column] != INF_POS,
                     skip, candidate_bound);
               }
               else {
                  continue;
               }
            }

            if (skip) {
               dual_lower_bounds[column] = INF_NEG;
               break;
            }

            if (candidate_bound < dual_lower_bounds[column]) {
               /* if the computed bound is already worse than the rows original bound we skip it from now on */
               if (candidate_bound < xlow[column]) {
                  dual_lower_bounds[column] = INF_NEG;
                  break;
               }

               dual_lower_bounds[column] = candidate_bound;
            }
         }
      }
   }
}

int StochPresolverDualFixing::dualFixColumns(int node, const std::vector<int>& lower_blocking,
   const std::vector<int>& upper_blocking) {
   assert(lower_blocking.size() == upper_blocking.size());

   const DenseVector<double>& objective = getObjective(node, BlockType::B_MAT);
   const DenseVector<double>& lbs = getXlow(node, BlockType::B_MAT);
   const DenseVector<double>& ubs = getXupp(node, BlockType::B_MAT);

   int n_fixed = 0;

   for (size_t column = 0; column < lower_blocking.size(); ++column)
   {
      /* if we have lock in both directions there is nothing to fix; same for empty columns */
      if ((lower_blocking[column] && upper_blocking[column]) || presolve_data.get_nnz(COL_INDEX(node, column)) == 0 ||
         presolve_data.was_removed(COL_INDEX(node, column)))
         continue;

      assert_iff(lbs[column] == INF_NEG, getIxlow(node, BlockType::B_MAT)[column] == 0.0);
      assert_iff(ubs[column] == INF_POS, getIxupp(node, BlockType::B_MAT)[column] == 0.0);

      const double obj_coef = objective[column];
      assert(upper_blocking[column] || lower_blocking[column]);

      /* check the unbounded cases: no down-locks + inf lower bound + positive objective coefficient or no up-locks + inf upper bound + negative objective coefficient */
      if ((PIPSisLT(0.0, obj_coef) && !lower_blocking[column] && lbs[column] == INF_NEG) ||
         (PIPSisLT(obj_coef, 0.0) && !upper_blocking[column] && ubs[column] == INF_POS))
      {
         PIPS_MPIabortInfeasible("Duals fixing found unbounded variable! Unbounded or Infeasible!",
            "StochPresolverDualFixing.C", "applyDualFixingNonRoot");
      }

      /* if the objective coefficient is >= 0.0 and the column has no down locks we can potentially fix to its lower bound */
      if (PIPSisLE(0.0, obj_coef) && !lower_blocking[column])
      {
         assert_if_then(lbs[column] == INF_NEG, PIPSisEQ(0.0, obj_coef));

         if (lbs[column] > INF_NEG)
         {
            presolve_data.dualFixColumn(COL_INDEX(node, column), false);
            ++n_fixed;
            continue;
         }
      }

      if (PIPSisLE(obj_coef, 0.0) && !upper_blocking[column])
      {
         assert_if_then(ubs[column] == INF_POS, PIPSisEQ(0.0, obj_coef));

         if (ubs[column] < INF_POS)
         {
            presolve_data.dualFixColumn(COL_INDEX(node, column), true);
            ++n_fixed;
            continue;
         }
      }
   }

   return n_fixed;
}
