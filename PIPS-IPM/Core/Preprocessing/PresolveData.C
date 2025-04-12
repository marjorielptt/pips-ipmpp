/*
 * PresolveData.C
 *
 *  Created on: 09.04.2018
 *      Author: bzfuslus
 */

#include "PresolveData.h"

#include "PIPSIPMppOptions.h"
#include "DistributedMatrix.h"
#include "DoubleMatrixTypes.h"
#include "DistributedMatrixUtilities.h"
#include "pipsdef.h"
#include "DistributedVectorUtilities.h"
#include "DenseVector.hpp"
#include "StochPostsolver.h"
#include "StochPresolverDef.h"

#include <memory>
#include <limits>
#include <algorithm>
#include <string>
#include <cmath>

bool PresolveData::iTrackColumn() const {
   return track_col && (!nodeIsDummy(tracked_col.node()) && (my_rank == 0 || !tracked_col.is_linking_col()));
}

bool PresolveData::iTrackRow() const {
   return track_row && (!nodeIsDummy(tracked_row.node()) && (my_rank == 0 || tracked_row.is_linking_row() || tracked_row.node() != -1));
}

PresolveData::PresolveData(const DistributedProblem& sorigprob, StochPostsolver* postsolver) : postsolver(postsolver),
      limit_max_bound_accepted(pipsipmpp_options::get_double_parameter("PRESOLVE_MAX_BOUND_ACCEPTED")),
      array_outdated_indicators(new bool[length_array_outdated_indicators]), outdated_lhsrhs(array_outdated_indicators[0]),
      outdated_nnzs(array_outdated_indicators[1]), outdated_linking_var_bounds(array_outdated_indicators[2]),
      outdated_activities(array_outdated_indicators[3]), outdated_obj_vector(array_outdated_indicators[4]),
      postsolve_linking_row_propagation_needed(array_outdated_indicators[5]), nnzs_row_A{cloneStochVector<double, int>(*sorigprob.equality_rhs)},
      nnzs_row_C{cloneStochVector<double, int>(*sorigprob.inequality_upper_bound_indicators)}, nnzs_col{cloneStochVector<double, int>(*sorigprob.objective_gradient)},
      actmax_eq_part{cloneStochVector<int, double>(*nnzs_row_A)}, actmin_eq_part{dynamic_cast<DistributedVector<double>*>(actmax_eq_part->clone())},
      actmax_eq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone())},
      actmin_eq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone())}, actmax_ineq_part{cloneStochVector<int, double>(*nnzs_row_C)},
      actmin_ineq_part{dynamic_cast<DistributedVector<double>*>(actmax_ineq_part->clone())},
      actmax_ineq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone())},
      actmin_ineq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone())}, INF_NEG(-pipsipmpp_options::get_double_parameter("PRESOLVE_INFINITY")),
      INF_POS(pipsipmpp_options::get_double_parameter("PRESOLVE_INFINITY")), nChildren(nnzs_col->children.size()),
      track_row(pipsipmpp_options::get_bool_parameter("PRESOLVE_TRACK_ROW")), track_col(pipsipmpp_options::get_bool_parameter("PRESOLVE_TRACK_COL")),
      tracked_row((pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_ROW_SYSTEM") == 0 ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM), pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_ROW_NODE"), pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_ROW_INDEX"),
            pipsipmpp_options::get_bool_parameter("PRESOLVE_TRACK_ROW_LINKING")),
      tracked_col(pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_COL_NODE"), pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_COL_INDEX")),
      objective_vec_chgs{new DenseVector<double>(nnzs_col->first->length())},
      lower_bound_implied_by_system{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      lower_bound_implied_by_row{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      lower_bound_implied_by_node{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      upper_bound_implied_by_system{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      upper_bound_implied_by_row{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      upper_bound_implied_by_node{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      absmin_col{dynamic_cast<DistributedVector<double>*>(sorigprob.objective_gradient->clone())},
      absmax_col{dynamic_cast<DistributedVector<double>*>(sorigprob.objective_gradient->clone())}, store_linking_row_boundTightening_A(nnzs_row_A->last->length(), 0),
      store_linking_row_boundTightening_C(nnzs_row_C->last->length(), 0) {
   std::memset(array_outdated_indicators, 0, length_array_outdated_indicators * sizeof(bool));
   outdated_activities = true;

   lower_bound_implied_by_system->setToConstant(-10);
   lower_bound_implied_by_row->setToConstant(-10);
   lower_bound_implied_by_node->setToConstant(-10);
   upper_bound_implied_by_system->setToConstant(-10);
   upper_bound_implied_by_row->setToConstant(-10);
   upper_bound_implied_by_node->setToConstant(-10);

   absmin_col->setToZero();
   absmax_col->setToZero();
   objective_vec_chgs->setToZero();

   presProb = sorigprob.clone_full(true).release();

   const int n_linking_vars = (nnzs_col->first) ? nnzs_col->first->length() : 0;

   const int n_linking_A = (nnzs_row_A->last) ? nnzs_row_A->last->length() : 0;
   const int n_linking_C = (nnzs_row_C->last) ? nnzs_row_C->last->length() : 0;

   assert(n_linking_vars + 2 * n_linking_A + 2 * n_linking_C < std::numeric_limits<int>::max());

   const int length_array_nnz_chgs = n_linking_vars + n_linking_A + n_linking_C;
   array_nnz_chgs.resize(length_array_nnz_chgs, 0);

   nnzs_col_chgs = std::make_unique<DenseVector<int>>(array_nnz_chgs.data(), n_linking_vars, true);
   nnzs_row_A_chgs = std::make_unique<DenseVector<int>>(array_nnz_chgs.data() + n_linking_vars, n_linking_A, true);
   nnzs_row_C_chgs = std::make_unique<DenseVector<int>>(array_nnz_chgs.data() + n_linking_vars + n_linking_A, n_linking_C, true);

   const int lenght_array_act_chgs = n_linking_A * 2 + n_linking_C * 2;
   array_act_chgs.resize(lenght_array_act_chgs, 0.0);

   actmax_eq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data(), n_linking_A, true);
   actmin_eq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data() + n_linking_A, n_linking_A, true);
   actmax_ineq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data() + 2 * n_linking_A, n_linking_C, true);
   actmin_ineq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data() + 2 * n_linking_A + n_linking_C, n_linking_C, true);

   array_act_unbounded_chgs.resize(lenght_array_act_chgs, 0);

   actmax_eq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data(), n_linking_A, true);
   actmin_eq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data() + n_linking_A, n_linking_A, true);
   actmax_ineq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data() + 2 * n_linking_A, n_linking_C, true);
   actmin_ineq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data() + 2 * n_linking_A + n_linking_C, n_linking_C, true);

   const int lenght_array_bound_chgs = n_linking_A + n_linking_C;
   array_bound_chgs.resize(lenght_array_bound_chgs, 0.0);

   bound_chgs_A = std::make_unique<DenseVector<double>>(array_bound_chgs.data(), n_linking_A, true);
   bound_chgs_C = std::make_unique<DenseVector<double>>(array_bound_chgs.data() + n_linking_A, n_linking_C, true);

   // initialize all dynamic transposed sub matrices
   getSystemMatrix(SystemType::EQUALITY_SYSTEM).initTransposed(true);
   getSystemMatrix(SystemType::INEQUALITY_SYSTEM).initTransposed(true);

   recomputeActivities();
   initNnzCounter(*nnzs_row_A, *nnzs_row_C, *nnzs_col);

   initSingletons();
   setUndefinedVarboundsTo(std::numeric_limits<double>::infinity());
   setUndefinedRowboundsTo(std::numeric_limits<double>::infinity());

   initAbsminAbsmaxInCols(*absmin_col, *absmax_col);

   if (iTrackColumn()) {
      const auto [xlow, xupp] = get_bounds(tracked_col);

      std::cout << "TRACKING_COLUMN: " << tracked_col << "\n";
      std::cout << "\tbound x € [" << xlow << ", " << xupp << "]\n";
   }

   if (iTrackRow()) {
      std::cout << "TRACKING_ROW: " << tracked_row << "\n";
      writeRowLocalToStreamDense(std::cout, tracked_row);
   }
}

PresolveData::~PresolveData() {
   delete[] array_outdated_indicators;
}

/* set non existent bounds on all variables to +/- value */
void PresolveData::setUndefinedVarboundsTo(double value) {
   auto& xlow = dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bounds);
   auto& ixlow = dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bound_indicators);
   auto& xupp = dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bounds);
   auto& ixupp = dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bound_indicators);

   xlow.setNotIndicatedEntriesToVal(-value, ixlow);
   xupp.setNotIndicatedEntriesToVal(value, ixupp);
}

void PresolveData::setUndefinedRowboundsTo(double value) {
   auto& clow = dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bounds);
   auto& iclow = dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bound_indicators);
   auto& cupp = dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bounds);
   auto& icupp = dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bound_indicators);

   clow.setNotIndicatedEntriesToVal(-value, iclow);
   cupp.setNotIndicatedEntriesToVal(value, icupp);
}

void PresolveData::initAbsminAbsmaxInCols(DistributedVector<double>& absmin, DistributedVector<double>& absmax) const {
   getSystemMatrix(SystemType::EQUALITY_SYSTEM).getColMinMaxVec(true, true, nullptr, absmin);
   getSystemMatrix(SystemType::INEQUALITY_SYSTEM).getColMinMaxVec(true, false, nullptr, absmin);

   getSystemMatrix(SystemType::EQUALITY_SYSTEM).getColMinMaxVec(false, true, nullptr, absmax);
   getSystemMatrix(SystemType::INEQUALITY_SYSTEM).getColMinMaxVec(false, false, nullptr, absmax);
}

void PresolveData::delete_transposed() {
   getSystemMatrix(SystemType::EQUALITY_SYSTEM).deleteTransposed();
   getSystemMatrix(SystemType::INEQUALITY_SYSTEM).deleteTransposed();
}

DistributedProblem* PresolveData::finalize() {
   delete_transposed();
#ifndef NDEBUG
   if (distributed) {
      PIPS_MPIlogicOrArrayInPlace(array_outdated_indicators, length_array_outdated_indicators);
   }
   assert(!outdated_activities && !outdated_lhsrhs && !outdated_nnzs && !outdated_linking_var_bounds && !outdated_obj_vector &&
          !postsolve_linking_row_propagation_needed);
#endif

   /* theoretically it should not matter but there is an assert later which needs all these to be zero */
   setUndefinedVarboundsTo(0.0);
   setUndefinedRowboundsTo(0.0);

   // this removes all columns and rows that are now empty from the problem
   presProb->cleanUpPresolvedData(*nnzs_row_A, *nnzs_row_C, *nnzs_col);

   return presProb;
}

int PresolveData::get_nnz(const ROW_INDEX& row) const {
   return presol_get_row_nnz(row) + presol_get_row_nnz_changes(row);
}

int PresolveData::get_nnz(const COL_INDEX& col) const {
   return presol_get_column_nnz(col) + presol_get_column_nnz_changes(col);
}

bool PresolveData::was_removed(const COL_INDEX& col) const {
   if (postsolver)
      return postsolver->was_removed(col);
   else
      return false;
}

void PresolveData::markColumnRemoved(const COL_INDEX& col) {
   assert(was_removed(col));

   presol_get_column_objective(col) = 0.0;
   presol_get_column_lb(col) = 0.0;
   presol_get_column_ub(col) = 0.0;
   presol_has_column_lb(col) = 0.0;
   presol_has_column_ub(col) = 0.0;
}

bool PresolveData::was_removed(const ROW_INDEX& row) const {
   if (postsolver)
      return postsolver->was_removed(row);
   else
      return false;
}

void PresolveData::recomputeActivities(bool linking_only) {
   recomputeActivities(linking_only, *actmax_eq_part, *actmin_eq_part, *actmax_eq_ubndd, *actmin_eq_ubndd, *actmax_ineq_part, *actmin_ineq_part,
         *actmax_ineq_ubndd, *actmin_ineq_ubndd);

   actmax_eq_chgs->setToZero();
   actmin_eq_chgs->setToZero();
   actmax_ineq_chgs->setToZero();
   actmin_ineq_chgs->setToZero();

   actmax_eq_ubndd_chgs->setToZero();
   actmin_eq_ubndd_chgs->setToZero();
   actmax_ineq_ubndd_chgs->setToZero();
   actmin_ineq_ubndd_chgs->setToZero();

   outdated_activities = false;
}

void PresolveData::compute_row_activity(const ROW_INDEX& row)
{
   const auto& matrix = getSystemMatrix(row.system_type());
   double min_partact = 0.0;
   double max_partact = 0.0;
   int unbounded_min = 0;
   int unbounded_max = 0;
   int node = row.node();
   int row_idx = row.index();

   /* Linking row activity must be computed by all processes at once. */
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row_idx));

   /* Compute activity contribution of A_i and B_i block. */
   if (node == -1)
   {
      if (row.is_linking_row())
      {
         /* Get Bl0 with rank 0 only, then all Bl_i. */
         if (PIPS_MPIgetRank() == 0)
         {
            const auto& bl0_mat_storage = getSparseGenMatrixFromStochMat(matrix, -1, BlockType::BL_MAT)->getStorageDynamic();
            const auto& xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, -1);
            const auto& xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, -1);
            const auto& ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, -1);
            const auto& ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, -1);

            addRowActivityOfBlock(bl0_mat_storage, row_idx, min_partact, unbounded_min, max_partact, unbounded_max, xlow, ixlow, xupp, ixupp);
         }

         for (int node = 0; node < nChildren; ++node)
         {
            if (!nodeIsDummy(node))
               continue;

            const auto& xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, node);
            const auto& xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, node);
            const auto& ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, node);
            const auto& ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, node);

            const auto& bli_mat_storage = getSparseGenMatrixFromStochMat(matrix, -1, BlockType::BL_MAT)->getStorageDynamic();

            addRowActivityOfBlock(bli_mat_storage, row_idx, min_partact, unbounded_min, max_partact, unbounded_max, xlow, ixlow, xupp, ixupp);
         }

         PIPS_MPIgetSumInPlace(min_partact);
         PIPS_MPIgetSumInPlace(max_partact);
         PIPS_MPIgetSumInPlace(unbounded_min);
         PIPS_MPIgetSumInPlace(unbounded_max);
      }
      else
      {
         /* A0/C0 (which is B_MAT internally ...). */
         const auto& a0_mat_storage = getSparseGenMatrixFromStochMat(matrix, -1, BlockType::B_MAT)->getStorageDynamic();

         const auto& xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, -1);
         const auto& xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, -1);
         const auto& ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, -1);
         const auto& ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, -1);

         addRowActivityOfBlock(a0_mat_storage, row_idx, min_partact, unbounded_min, max_partact, unbounded_max, xlow, ixlow, xupp, ixupp);
      }
   }
   else
   {
      assert(!nodeIsDummy(node));

      const auto& ai_mat_storage = getSparseGenMatrixFromStochMat(matrix, node, BlockType::A_MAT)->getStorageDynamic();
      const auto& a_xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, -1);
      const auto& a_xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, -1);
      const auto& a_ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, -1);
      const auto& a_ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, -1);

      addRowActivityOfBlock(ai_mat_storage, row_idx, min_partact, unbounded_min, max_partact, unbounded_max, a_xlow, a_ixlow, a_xupp, a_ixupp);

      const auto& bi_mat_storage = getSparseGenMatrixFromStochMat(matrix, node, BlockType::B_MAT)->getStorageDynamic();
      const auto& b_xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, node);
      const auto& b_xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, node);
      const auto& b_ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, node);
      const auto& b_ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, node);

      addRowActivityOfBlock(bi_mat_storage, row_idx, min_partact, unbounded_min, max_partact, unbounded_max, b_xlow, b_ixlow, b_xupp, b_ixupp);
   }

   if (row.system_type() == SystemType::EQUALITY_SYSTEM)
   {
      getSimpleVecFromRowStochVec(*actmax_eq_ubndd, row) = unbounded_max;
      getSimpleVecFromRowStochVec(*actmin_eq_ubndd, row) = unbounded_min;

      getSimpleVecFromRowStochVec(*actmax_eq_part, row) = max_partact;
      getSimpleVecFromRowStochVec(*actmin_eq_part, row) = min_partact;
   }
   else
   {
      getSimpleVecFromRowStochVec(*actmax_ineq_ubndd, row) = unbounded_max;
      getSimpleVecFromRowStochVec(*actmin_ineq_ubndd, row) = unbounded_min;

      getSimpleVecFromRowStochVec(*actmax_ineq_part, row) = max_partact;
      getSimpleVecFromRowStochVec(*actmin_ineq_part, row) = min_partact;
   }
}

/** Recomputes the activities of all rows the process knows about. If linking_only is set to true only the linking_rows will get recomputed.
 *  Careful, recomputing linking rows requires MPI communication. Ideally all activities only have to be computed once, when creating the
 *  PresolveData.
 *  After that changes in the activities of linking rows will get stored in the DenseVectors
 */
void PresolveData::recomputeActivities(bool linking_only, DistributedVector<double>& actmax_eq_part, DistributedVector<double>& actmin_eq_part,
      DistributedVector<int>& actmax_eq_ubndd, DistributedVector<int>& actmin_eq_ubndd, DistributedVector<double>& actmax_ineq_part,
      DistributedVector<double>& actmin_ineq_part, DistributedVector<int>& actmax_ineq_ubndd, DistributedVector<int>& actmin_ineq_ubndd) const {
   const DistributedMatrix& mat_A = getSystemMatrix(SystemType::EQUALITY_SYSTEM);
   const DistributedMatrix& mat_C = getSystemMatrix(SystemType::INEQUALITY_SYSTEM);

   const DistributedVector<double>& xupp = dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bounds);
   const DistributedVector<double>& ixupp = dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bound_indicators);
   const DistributedVector<double>& xlow = dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bounds);
   const DistributedVector<double>& ixlow = dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bound_indicators);

   /* reset vectors keeping track of activities */
   if (!linking_only) {
      actmin_eq_part.setToZero();
      actmax_eq_part.setToZero();
      actmin_ineq_part.setToZero();
      actmax_ineq_part.setToZero();

      actmin_eq_ubndd.setToZero();
      actmax_eq_ubndd.setToZero();
      actmin_ineq_ubndd.setToZero();
      actmax_ineq_ubndd.setToZero();
   }
   else {
      actmin_eq_part.last->setToZero();
      actmax_eq_part.last->setToZero();
      actmin_ineq_part.last->setToZero();
      actmax_ineq_part.last->setToZero();

      actmin_eq_ubndd.last->setToZero();
      actmax_eq_ubndd.last->setToZero();
      actmin_ineq_ubndd.last->setToZero();
      actmax_ineq_ubndd.last->setToZero();
   }

   /* compute activities at root node */
   const auto& xupp_root = dynamic_cast<const DenseVector<double>&>(*xupp.first);
   const auto& ixupp_root = dynamic_cast<const DenseVector<double>&>(*ixupp.first);
   const auto& xlow_root = dynamic_cast<const DenseVector<double>&>(*xlow.first);
   const auto& ixlow_root = dynamic_cast<const DenseVector<double>&>(*ixlow.first);

   /* A0/B0 */
   if (!linking_only) {
      auto& actmin_eq_root_part = dynamic_cast<DenseVector<double>&>(*actmin_eq_part.first);
      auto& actmax_eq_root_part = dynamic_cast<DenseVector<double>&>(*actmax_eq_part.first);
      auto& actmin_ineq_root_part = dynamic_cast<DenseVector<double>&>(*actmin_ineq_part.first);
      auto& actmax_ineq_root_part = dynamic_cast<DenseVector<double>&>(*actmax_ineq_part.first);

      auto& actmin_eq_root_ubndd = dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd.first);
      auto& actmax_eq_root_ubndd = dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd.first);
      auto& actmin_ineq_root_ubndd = dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd.first);
      auto& actmax_ineq_root_ubndd = dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd.first);

      addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_A.Bmat).getStorageDynamic(), actmin_eq_root_part, actmin_eq_root_ubndd,
            actmax_eq_root_part, actmax_eq_root_ubndd, xlow_root, ixlow_root, xupp_root, ixupp_root);

      addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_C.Bmat).getStorageDynamic(), actmin_ineq_root_part, actmin_ineq_root_ubndd,
            actmax_ineq_root_part, actmax_ineq_root_ubndd, xlow_root, ixlow_root, xupp_root, ixupp_root);
   }

   auto& actmin_eq_link_part = dynamic_cast<DenseVector<double>&>(*actmin_eq_part.last);
   auto& actmax_eq_link_part = dynamic_cast<DenseVector<double>&>(*actmax_eq_part.last);
   auto& actmin_ineq_link_part = dynamic_cast<DenseVector<double>&>(*actmin_ineq_part.last);
   auto& actmax_ineq_link_part = dynamic_cast<DenseVector<double>&>(*actmax_ineq_part.last);

   auto& actmin_eq_link_ubndd = dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd.last);
   auto& actmax_eq_link_ubndd = dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd.last);
   auto& actmin_ineq_link_ubndd = dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd.last);
   auto& actmax_ineq_link_ubndd = dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd.last);

   /* Bl0 */
   if (my_rank == 0) {
      addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_A.Blmat).getStorageDynamic(), actmin_eq_link_part, actmin_eq_link_ubndd,
            actmax_eq_link_part, actmax_eq_link_ubndd, xlow_root, ixlow_root, xupp_root, ixupp_root);

      addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_C.Blmat).getStorageDynamic(), actmin_ineq_link_part, actmin_ineq_link_ubndd,
            actmax_ineq_link_part, actmax_ineq_link_ubndd, xlow_root, ixlow_root, xupp_root, ixupp_root);
   }

   /* child nodes */
   for (int node = 0; node < nChildren; ++node) {
      if (mat_A.children[node]->is_a(kStochGenDummyMatrix) && mat_C.children[node]->is_a(kStochGenDummyMatrix))
         continue;

      const auto& xupp_child = dynamic_cast<const DenseVector<double>&>(*xupp.children[node]->first);
      const auto& ixupp_child = dynamic_cast<const DenseVector<double>&>(*ixupp.children[node]->first);
      const auto& xlow_child = dynamic_cast<const DenseVector<double>&>(*xlow.children[node]->first);
      const auto& ixlow_child = dynamic_cast<const DenseVector<double>&>(*ixlow.children[node]->first);

      /* EQUALITY_SYSTEM */
      if (!mat_A.children[node]->is_a(kStochGenDummyMatrix)) {
         if (!linking_only) {
            auto& actmin_eq_child_part = dynamic_cast<DenseVector<double>&>(*actmin_eq_part.children[node]->first);
            auto& actmax_eq_child_part = dynamic_cast<DenseVector<double>&>(*actmax_eq_part.children[node]->first);

            auto& actmin_eq_child_ubndd = dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd.children[node]->first);
            auto& actmax_eq_child_ubndd = dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd.children[node]->first);

            /* Ai */
            addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_A.children[node]->Amat).getStorageDynamic(), actmin_eq_child_part,
                  actmin_eq_child_ubndd, actmax_eq_child_part, actmax_eq_child_ubndd, xlow_root, ixlow_root, xupp_root, ixupp_root);

            /* Bi */
            addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_A.children[node]->Bmat).getStorageDynamic(), actmin_eq_child_part,
                  actmin_eq_child_ubndd, actmax_eq_child_part, actmax_eq_child_ubndd, xlow_child, ixlow_child, xupp_child, ixupp_child);
         }
         /* Bli */
         addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_A.children[node]->Blmat).getStorageDynamic(), actmin_eq_link_part,
               actmin_eq_link_ubndd, actmax_eq_link_part, actmax_eq_link_ubndd, xlow_child, ixlow_child, xupp_child, ixupp_child);

      }
      /* INEQUALITY_SYSTEM */
      if (!mat_C.children[node]->is_a(kStochGenDummyMatrix)) {
         if (!linking_only) {
            auto& actmin_ineq_child_part = dynamic_cast<DenseVector<double>&>(*actmin_ineq_part.children[node]->first);
            auto& actmax_ineq_child_part = dynamic_cast<DenseVector<double>&>(*actmax_ineq_part.children[node]->first);

            auto& actmin_ineq_child_ubndd = dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd.children[node]->first);
            auto& actmax_ineq_child_ubndd = dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd.children[node]->first);

            /* Ai */
            addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_C.children[node]->Amat).getStorageDynamic(), actmin_ineq_child_part,
                  actmin_ineq_child_ubndd, actmax_ineq_child_part, actmax_ineq_child_ubndd, xlow_root, ixlow_root, xupp_root, ixupp_root);

            /* Bi */
            addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_C.children[node]->Bmat).getStorageDynamic(), actmin_ineq_child_part,
                  actmin_ineq_child_ubndd, actmax_ineq_child_part, actmax_ineq_child_ubndd, xlow_child, ixlow_child, xupp_child, ixupp_child);
         }

         /* Bli */
         addActivityOfBlock(dynamic_cast<SparseMatrix&>(*mat_C.children[node]->Blmat).getStorageDynamic(), actmin_ineq_link_part,
               actmin_ineq_link_ubndd, actmax_ineq_link_part, actmax_ineq_link_ubndd, xlow_child, ixlow_child, xupp_child, ixupp_child);
      }
   }

   /* allreduce linking constraint activities */
   if (distributed) {
      // todo is copying and then allreducing once cheaper than allreducing 4 times ? by a lot?
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<double>&>(*actmin_eq_part.last).elements(), actmin_eq_part.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<double>&>(*actmax_eq_part.last).elements(), actmax_eq_part.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<double>&>(*actmin_ineq_part.last).elements(), actmin_ineq_part.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<double>&>(*actmax_ineq_part.last).elements(), actmax_ineq_part.last->length());

      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd.last).elements(), actmin_eq_ubndd.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd.last).elements(), actmax_eq_ubndd.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd.last).elements(), actmin_ineq_ubndd.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd.last).elements(), actmax_ineq_ubndd.last->length());
   }


   /* set activities to infinity // theoretically not necessary but for debugging */

   /* non-linking */
   if (!linking_only) {
      const bool linking = false;
      for (int node = -1; node < nChildren; ++node) {
         if (!nodeIsDummy(node)) {
            /* EQUALITY_SYSTEM */
            DenseVector<double>& actmin_eq = getSimpleVecFromRowStochVec(actmin_eq_part, node, linking);
            DenseVector<double>& actmax_eq = getSimpleVecFromRowStochVec(actmax_eq_part, node, linking);
            const DenseVector<int>& actmin_ubndd_eq = getSimpleVecFromRowStochVec(actmin_eq_ubndd, node, linking);
            const DenseVector<int>& actmax_ubndd_eq = getSimpleVecFromRowStochVec(actmax_eq_ubndd, node, linking);

            for (int row = 0; row < actmin_eq.length(); ++row) {
               if (actmin_ubndd_eq[row] >= 2)
                  actmin_eq[row] = INF_NEG;
               if (actmax_ubndd_eq[row] >= 2)
                  actmax_eq[row] = INF_POS;
            }

            /* INEQUALITY_SYSTEM */
            DenseVector<double>& actmin_ineq = getSimpleVecFromRowStochVec(actmin_ineq_part, node, linking);
            DenseVector<double>& actmax_ineq = getSimpleVecFromRowStochVec(actmax_ineq_part, node, linking);
            const DenseVector<int>& actmin_ubndd_ineq = getSimpleVecFromRowStochVec(actmin_ineq_ubndd, node, linking);
            const DenseVector<int>& actmax_ubndd_ineq = getSimpleVecFromRowStochVec(actmax_ineq_ubndd, node, linking);

            for (int row = 0; row < actmin_ineq.length(); ++row) {
               if (actmin_ubndd_ineq[row] >= 2)
                  actmin_ineq[row] = INF_NEG;
               if (actmax_ubndd_ineq[row] >= 2)
                  actmax_ineq[row] = INF_POS;
            }
         }
      }
   }

   for (int row = 0; row < actmin_eq_part.last->length(); ++row) {
      if (dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd.last)[row] >= 2)
         dynamic_cast<DenseVector<double>&>(*actmin_eq_part.last)[row] = INF_NEG;
      if (dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd.last)[row] >= 2)
         dynamic_cast<DenseVector<double>&>(*actmax_eq_part.last)[row] = INF_POS;
   }
   for (int row = 0; row < actmin_ineq_part.last->length(); ++row) {
      if (dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd.last)[row] >= 2)
         dynamic_cast<DenseVector<double>&>(*actmin_ineq_part.last)[row] = INF_NEG;
      if (dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd.last)[row] >= 2)
         dynamic_cast<DenseVector<double>&>(*actmax_ineq_part.last)[row] = INF_POS;
   }

   if (iTrackRow()) {
      double act_min, act_max;
      int act_min_ubndd, act_max_ubndd;
      getRowActivities(tracked_row, act_max, act_min, act_max_ubndd, act_min_ubndd);

      std::cout << "TRACKING_ROW: Recomputed activity of tracked row\n";
      std::cout << "\tnew min/max activity is: " << act_min << "/" << act_max << ", min/max unbounded counters are " << act_min_ubndd << "/"
                << act_max_ubndd << "\n";
   }
}

void PresolveData::addRowActivityOfBlock(const SparseStorageDynamic& matrix, int row, double& min_partact, int& unbounded_min,
      double& max_partact, int& unbounded_max, const DenseVector<double>& xlow, const DenseVector<double>& ixlow,
      const DenseVector<double>& xupp, const DenseVector<double>& ixupp) {

   for (int j = matrix.getRowPtr(row).start; j < matrix.getRowPtr(row).end; j++) {
      const int col = matrix.getJcolM(j);
      const double entry = matrix.getMat(j);
      assert(!PIPSisZero(entry));

      if (entry > 0.0) {
         if (!PIPSisZero(ixlow[col]))
            min_partact += entry * xlow[col];
         else
            ++unbounded_min;
         if (!PIPSisZero(ixupp[col]))
            max_partact += entry * xupp[col];
         else
            ++unbounded_max;
      }
      else {
         if (!PIPSisZero(ixupp[col]))
            min_partact += entry * xupp[col];
         else
            ++unbounded_min;
         if (!PIPSisZero(ixlow[col]))
            max_partact += entry * xlow[col];
         else
            ++unbounded_max;
      }
   }
   if (unbounded_max >= 2)
      max_partact = std::numeric_limits<double>::infinity();
   if (unbounded_min >= 2)
      min_partact = -std::numeric_limits<double>::infinity();
}

/** Computes minimal and maximal activity of all rows in given matrix. Adds activities to min/max_activities accordingly. */
void PresolveData::addActivityOfBlock(const SparseStorageDynamic& matrix, DenseVector<double>& min_partact, DenseVector<int>& unbounded_min,
      DenseVector<double>& max_partact, DenseVector<int>& unbounded_max, const DenseVector<double>& xlow, const DenseVector<double>& ixlow,
      const DenseVector<double>& xupp, const DenseVector<double>& ixupp) {
   assert(xlow.length() == matrix.n_columns() && ixlow.length() == matrix.n_columns() && xupp.length() == matrix.n_columns() && ixupp.length() ==
      matrix.n_columns());
   assert(max_partact.length() == matrix.n_rows() && min_partact.length() == matrix.n_rows());
   assert(unbounded_min.length() == matrix.n_rows() && unbounded_max.length() == matrix.n_rows());

   for (int row = 0; row < matrix.n_rows(); ++row) {
      for (int j = matrix.getRowPtr(row).start; j < matrix.getRowPtr(row).end; j++) {
         const int col = matrix.getJcolM(j);
         const double entry = matrix.getMat(j);

         assert(!PIPSisZero(entry));

         if (entry > 0.0) {
            if (!PIPSisZero(ixlow[col]))
               min_partact[row] += entry * xlow[col];
            else
               ++unbounded_min[row];
            if (!PIPSisZero(ixupp[col]))
               max_partact[row] += entry * xupp[col];
            else
               ++unbounded_max[row];
         }
         else {
            if (!PIPSisZero(ixupp[col]))
               min_partact[row] += entry * xupp[col];
            else
               ++unbounded_min[row];
            if (!PIPSisZero(ixlow[col]))
               max_partact[row] += entry * xlow[col];
            else
               ++unbounded_max[row];
         }
      }
      if (unbounded_max[row] >= 2)
         max_partact[row] = std::numeric_limits<double>::infinity();
      if (unbounded_min[row] >= 2)
         min_partact[row] = -std::numeric_limits<double>::infinity();
   }
}

void PresolveData::allreduceLinkingVarBounds() {
   PIPS_MPIgetLogicOrInPlace(outdated_linking_var_bounds);

   if (!outdated_linking_var_bounds)
      return;

   if (distributed) {
      DenseVector<double>& xlow_new_vec = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, -1);
      DenseVector<double>& xupp_new_vec = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, -1);
      DenseVector<double>& ixlow_new_vec = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, -1);
      DenseVector<double>& ixupp_new_vec = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, -1);

      /* copy old values for later compairson */
      std::unique_ptr<DenseVector<double>> xlow_old_vec{dynamic_cast<DenseVector<double>*>(xlow_new_vec.clone_full())};
      std::unique_ptr<DenseVector<double>> xupp_old_vec{dynamic_cast<DenseVector<double>*>(xupp_new_vec.clone_full())};
      std::unique_ptr<DenseVector<double>> ixlow_old_vec{dynamic_cast<DenseVector<double>*>(ixlow_new_vec.clone_full())};
      std::unique_ptr<DenseVector<double>> ixupp_old_vec{dynamic_cast<DenseVector<double>*>(ixupp_new_vec.clone_full())};

      PIPS_MPImaxArrayInPlace(xlow_new_vec.elements(), xlow_new_vec.length());
      PIPS_MPImaxArrayInPlace(ixlow_new_vec.elements(), ixlow_new_vec.length());
      PIPS_MPIminArrayInPlace(xupp_new_vec.elements(), xupp_new_vec.length());
      PIPS_MPImaxArrayInPlace(ixupp_new_vec.elements(), ixupp_new_vec.length());

      // this will affect the activities of basically all rows - use with care
      for (int col = 0; col < xlow_new_vec.length(); ++col) {
         double xupp_old = INF_POS;
         double xlow_old = INF_NEG;
         double xupp_new = INF_POS;
         double xlow_new = INF_NEG;

         if (PIPSisEQ((*ixupp_old_vec)[col], 1.0))
            xupp_old = (*xupp_old_vec)[col];
         if (PIPSisEQ((*ixlow_old_vec)[col], 1.0))
            xlow_old = (*xlow_old_vec)[col];
         if (PIPSisEQ(ixupp_new_vec[col], 1.0))
            xupp_new = xupp_new_vec[col];
         if (PIPSisEQ(ixlow_new_vec[col], 1.0))
            xlow_new = xlow_new_vec[col];

         const COL_INDEX col_idx(-1, col);

         if (xupp_new != INF_POS || xlow_new != INF_NEG)
            updateRowActivities(col_idx, xlow_new, xupp_new, xlow_old, xupp_old);
      }
   }
   outdated_linking_var_bounds = false;
}

/** allreduce changes in the activities of the linking rows and update the linking row activities */
void PresolveData::allreduceAndApplyLinkingRowActivities() {
   /* check for new linking rows that have to be computed */
   PIPS_MPIgetLogicOrInPlace(outdated_activities);
   // todo : better criterion - if there have been this and that many changes etc
   PIPS_MPIgetSumInPlace(linking_rows_need_act_computation);

   if (!outdated_activities && linking_rows_need_act_computation == 0)
      return;

   /* allreduce unbounded changes, compute rows that now have at most one unbounded entry, strore the local
    * rows in the changes array, allreduces MPI_SUM the changes array and update local activities with the global ones
    */
   if (distributed)
      PIPS_MPIsumArrayInPlace(array_act_unbounded_chgs);

   dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd->last).add(1.0, *actmin_eq_ubndd_chgs);
   dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd->last).add(1.0, *actmax_eq_ubndd_chgs);
   dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd->last).add(1.0, *actmin_ineq_ubndd_chgs);
   dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd->last).add(1.0, *actmax_ineq_ubndd_chgs);

   /* equality system */
   for (int row = 0; row < actmin_eq_ubndd->last->length(); ++row) {
      if (dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd->last)[row] < 2 &&
          dynamic_cast<DenseVector<double>&>(*actmin_eq_part->last)[row] == INF_NEG) {
         (*actmin_eq_chgs)[row] = computeLocalLinkingRowMinOrMaxActivity(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, row, true), false);
         dynamic_cast<DenseVector<double>&>(*actmin_eq_part->last)[row] = 0;
      }

      if (dynamic_cast<DenseVector<int>&>(*actmax_eq_ubndd->last)[row] < 2 &&
          dynamic_cast<DenseVector<double>&>(*actmax_eq_part->last)[row] == INF_POS) {
         (*actmax_eq_chgs)[row] = computeLocalLinkingRowMinOrMaxActivity(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, row, true), true);
         dynamic_cast<DenseVector<double>&>(*actmax_eq_part->last)[row] = 0;
      }
   }

   /* inequality system */
   for (int row = 0; row < actmin_ineq_ubndd->last->length(); ++row) {
      if (dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd->last)[row] < 2 &&
          dynamic_cast<DenseVector<double>&>(*actmin_ineq_part->last)[row] == INF_NEG) {
         (*actmin_ineq_chgs)[row] = computeLocalLinkingRowMinOrMaxActivity(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, row, true), false);
         dynamic_cast<DenseVector<double>&>(*actmin_ineq_part->last)[row] = 0;
      }

      if (dynamic_cast<DenseVector<int>&>(*actmax_ineq_ubndd->last)[row] < 2 &&
          dynamic_cast<DenseVector<double>&>(*actmax_ineq_part->last)[row] == INF_POS) {
         (*actmax_ineq_chgs)[row] = computeLocalLinkingRowMinOrMaxActivity(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, row, true), true);
         dynamic_cast<DenseVector<double>&>(*actmax_ineq_part->last)[row] = 0;
      }
   }

   if (distributed)
      PIPS_MPIsumArrayInPlace(array_act_chgs);

   dynamic_cast<DenseVector<double>&>(*actmin_eq_part->last).add(1.0, *actmin_eq_chgs);
   dynamic_cast<DenseVector<double>&>(*actmax_eq_part->last).add(1.0, *actmax_eq_chgs);
   dynamic_cast<DenseVector<double>&>(*actmin_ineq_part->last).add(1.0, *actmin_ineq_chgs);
   dynamic_cast<DenseVector<double>&>(*actmax_ineq_part->last).add(1.0, *actmax_ineq_chgs);

   actmin_eq_chgs->setToZero();
   actmax_eq_chgs->setToZero();
   actmin_ineq_chgs->setToZero();
   actmax_ineq_chgs->setToZero();

   actmin_eq_ubndd_chgs->setToZero();
   actmax_eq_ubndd_chgs->setToZero();
   actmin_ineq_ubndd_chgs->setToZero();
   actmax_ineq_ubndd_chgs->setToZero();

   outdated_activities = false;
   linking_rows_need_act_computation = 0;

#ifndef NDEBUG
   /* check if all rows with unbounded counter <= 1 are computed and the rest is set to +/- infinity */

   for (int i = 0; i < actmin_eq_ubndd->last->length(); ++i) {
      if (dynamic_cast<DenseVector<int>&>(*actmin_eq_ubndd->last)[i] < 2)
         assert(std::fabs(dynamic_cast<DenseVector<double>&>(*actmin_eq_part->last)[i]) != INF_POS);
      else
         assert(dynamic_cast<DenseVector<double>&>(*actmin_eq_part->last)[i] == INF_NEG);
   }

   for (int i = 0; i < actmin_ineq_ubndd->last->length(); ++i) {
      if (dynamic_cast<DenseVector<int>&>(*actmin_ineq_ubndd->last)[i] < 2)
         assert(std::fabs(dynamic_cast<DenseVector<double>&>(*actmin_ineq_part->last)[i]) != INF_POS);
      else
         assert(dynamic_cast<DenseVector<double>&>(*actmin_ineq_part->last)[i] == INF_NEG);
   }
#endif
}

/** allreduce changes in the nnz counters and apply them locally */
void PresolveData::allreduceAndApplyNnzChanges() {
   PIPS_MPIgetLogicOrInPlace(outdated_nnzs);

   if (!outdated_nnzs)
      return;

   if (distributed)
      PIPS_MPIsumArrayInPlace(array_nnz_chgs);

   /* update local nnzCounters */
   nnzs_col->first->add(1, *nnzs_col_chgs);
   nnzs_row_A->last->add(1, *nnzs_row_A_chgs);
   nnzs_row_C->last->add(1, *nnzs_row_C_chgs);

   // todo : this can be done more efficiently, e.g. while substracting
   // todo : this has still flaws - new singleton rows in B0 and D0 are not communicated properly for some reason - might happen else where
   for (int i = 0; i < nnzs_col_chgs->length(); ++i) {
      if ((*nnzs_col_chgs)[i] > 0 && dynamic_cast<DenseVector<int>&>(*nnzs_col->first)[i] == 1)
         singleton_cols.push(COL_INDEX(-1, i));
   }

   for (int i = 0; i < nnzs_row_A_chgs->length(); ++i) {
      if ((*nnzs_row_A_chgs)[i] > 0 && dynamic_cast<DenseVector<int>&>(*nnzs_row_A->first)[i] == 1)
         singleton_rows.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, i, true));
   }

   for (int i = 0; i < nnzs_row_C_chgs->length(); ++i) {
      if ((*nnzs_row_C_chgs)[i] > 0 && dynamic_cast<DenseVector<int>&>(*nnzs_row_C->first)[i] == 1)
         singleton_rows.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, i, true));
   }

#ifndef NDEBUG
   int minval = -1;
   int index = -1;
   nnzs_col->min(minval, index);
   assert(minval >= 0);
   nnzs_row_A->last->min(minval, index);
   assert(minval >= 0);
   nnzs_row_C->last->min(minval, index);
   assert(minval >= 0);
#endif

   nnzs_col_chgs->setToZero();
   nnzs_row_A_chgs->setToZero();
   nnzs_row_C_chgs->setToZero();

   outdated_nnzs = false;
}

void PresolveData::allreduceAndApplyBoundChanges() {
   PIPS_MPIgetLogicOrInPlace(outdated_lhsrhs);

   if (!outdated_lhsrhs)
      return;

   if (distributed)
      PIPS_MPIsumArrayInPlace(array_bound_chgs);

   dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs).last).add(1.0, *bound_chgs_A);
   dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bounds).last).add(1.0, *bound_chgs_C);
   dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bounds).last).add(1.0, *bound_chgs_C);

   bound_chgs_A->setToZero();
   bound_chgs_C->setToZero();

   outdated_lhsrhs = false;
}

void PresolveData::allreduceAndApplyObjVecChanges() {
   PIPS_MPIgetLogicOrInPlace(outdated_obj_vector);

   if (!outdated_obj_vector)
      return;

   if (distributed)
      PIPS_MPIsumArrayInPlace(objective_vec_chgs->elements(), objective_vec_chgs->length());

   dynamic_cast<DenseVector<double>&>(*dynamic_cast<DistributedVector<double>&>(*presProb->objective_gradient).first).add(1.0, *objective_vec_chgs);

   objective_vec_chgs->setToZero();
   outdated_obj_vector = false;
}

void PresolveData::allreduceObjOffset() {
   if (distributed)
      PIPS_MPIgetSumInPlace(obj_offset_chgs);

   objOffset += obj_offset_chgs;
   obj_offset_chgs = 0;
}

void PresolveData::initNnzCounter(DistributedVector<int>& nnzs_row_A, DistributedVector<int>& nnzs_row_C, DistributedVector<int>& nnzs_col) const {
   DistributedMatrix& A = getSystemMatrix(SystemType::EQUALITY_SYSTEM);
   DistributedMatrix& C = getSystemMatrix(SystemType::INEQUALITY_SYSTEM);

   std::unique_ptr<DistributedVector<int> > colClone(dynamic_cast<DistributedVector<int>*>(nnzs_col.clone()));

   A.getNnzPerRow(nnzs_row_A);
   C.getNnzPerRow(nnzs_row_C);
   A.getNnzPerCol(nnzs_col);
   C.getNnzPerCol(*colClone);

   nnzs_col.add(1, *colClone);
}

// todo : for columns also find row - then later no lookup is required
void PresolveData::initSingletons() {
   /* rows of A */
   /* B0 */
   for (int i = 0; i < nnzs_row_A->first->length(); ++i) {
      if (dynamic_cast<DenseVector<int>&>(*nnzs_row_A->first)[i] == 1)
         singleton_rows.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, i, false));
   }

   /* Bl0 */
   if (nnzs_row_A->last != nullptr) {
      for (int i = 0; i < nnzs_row_A->last->length(); ++i) {
         if (dynamic_cast<DenseVector<int>&>(*nnzs_row_A->last)[i] == 1)
            singleton_rows.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, -1, i, true));
      }
   }

   /* children An + Bn */
   for (int i = 0; i < nChildren; ++i) {
      if (!nodeIsDummy(i)) {
         for (int j = 0; j < nnzs_row_A->children[i]->first->length(); ++j) {
            if (dynamic_cast<DenseVector<int>&>(*nnzs_row_A->children[i]->first)[j] == 1)
               singleton_rows.push(ROW_INDEX(SystemType::EQUALITY_SYSTEM, i, j, false));
         }
      }
   }

   /* rows of C */
   /* B0 */
   for (int i = 0; i < nnzs_row_C->first->length(); ++i)
      if (dynamic_cast<DenseVector<int>&>(*nnzs_row_C->first)[i] == 1)
         singleton_rows.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, i, false));

   /* Bl0 */
   if (nnzs_row_C->last != nullptr) {
      for (int i = 0; i < nnzs_row_C->last->length(); ++i) {
         if (dynamic_cast<DenseVector<int>&>(*nnzs_row_C->last)[i] == 1)
            singleton_rows.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, -1, i, true));
      }
   }

   /* children An + Bn */
   for (int i = 0; i < nChildren; ++i) {
      if (!nodeIsDummy(i)) {
         for (int j = 0; j < nnzs_row_C->children[i]->first->length(); ++j) {
            if (dynamic_cast<DenseVector<int>&>(*nnzs_row_C->children[i]->first)[j] == 1)
               singleton_rows.push(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, i, j, false));
         }
      }
   }

   /* columns */
   for (int i = 0; i < nnzs_col->first->length(); ++i) {
      if (dynamic_cast<DenseVector<int>&>(*nnzs_col->first)[i] == 1)
         singleton_cols.push(COL_INDEX(-1, i));
   }

   for (int i = 0; i < nChildren; ++i) {
      if (nnzs_col->children[i]->first != nullptr) {
         for (int j = 0; j < nnzs_col->children[i]->first->length(); ++j) {
            if (dynamic_cast<DenseVector<int>&>(*nnzs_col->children[i]->first)[j] == 1)
               singleton_cols.push(COL_INDEX(i, j));
         }
      }
   }

}

bool PresolveData::reductionsEmpty() {
   double recv = 0;
   if (distributed) {
      PIPS_MPIlogicOrArrayInPlace(array_outdated_indicators, length_array_outdated_indicators);

      recv = PIPS_MPIgetSum(obj_offset_chgs);
   }
   if (outdated_obj_vector && my_rank == 0)
      std::cout << "Error: objective vector is outdated!\n";
   if (outdated_activities && my_rank == 0)
      std::cout << "Error: activities are outdated!\n";
   if (outdated_lhsrhs && my_rank == 0)
      std::cout << "Error: lhs_rhs outdated!\n";
   if (outdated_linking_var_bounds && my_rank == 0)
      std::cout << "Error: linking var bounds outdated!\n";
   if (outdated_nnzs && my_rank == 0)
      std::cout << "Error: non-zeros outdated!\n";
   if (recv != 0.0 && my_rank == 0)
      std::cout << "Error: objcetive offset not synced!\n";

   return !outdated_obj_vector && !outdated_activities && !outdated_lhsrhs && !outdated_linking_var_bounds && !outdated_nnzs && (recv == 0.0) &&
          !postsolve_linking_row_propagation_needed;
}

bool PresolveData::presolve_dataInSync() const {
   return presProb->isRootNodeInSync() && verifyNnzcounters() && verifyActivities();
}

// todo : if small entry was removed from system no postsolve is necessary - if coefficient was removed because impact of changes in variable are small
// also rhs lhs will be adjusted - this has to be reversed later - there will also be a problem with the reduced costs in than particular row ?
// todo : postsolve if bounds adjusted because of deleted matrix entry simply reverse the adjustment - no changes in multipliers
//- row stays active / inactive ? not true..
void PresolveData::deleteEntryAtIndex(const ROW_INDEX& row, const COL_INDEX& col, int col_index) {
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   const SparseStorageDynamic& storage = getSparseGenMatrix(row, col)->getStorageDynamic();

   const double val = storage.getMat(col_index);
   assert(col.index() == storage.getJcolM(col_index));
   assert(storage.getRowPtr(row.index()).start <= col_index && col_index < storage.getRowPtr(row.index()).end);

   const bool at_root = (row.node() == -1 && col.node() == -1);

   if (postsolver) {
      postsolver->notifyColModified(col);
      postsolver->notifyRowModified(row);
   }

   getSparseGenMatrix(row, col)->removeEntryAtRowColIndex(row.index(), col_index);

   double& xlow = presol_get_column_lb(col);

   if (row.is_linking_row() || col.is_linking_col())
      outdated_nnzs = true;

   /* adjust rhs and lhs */
   adjustMatrixRhsLhsBy(row, -val * xlow, at_root);

   /* adjust activity */
   /* deletion of entry acts on activities like fixing it's value to zero */
   adjustRowActivityFromDeletion(row, col, val);

   /* adjust nnz counters */
   reduceNnzCounterRowBy(row, 1, at_root);
   reduceNnzCounterColumnBy(col, 1, at_root);
}

void PresolveData::resetOriginallyFreeVarsBounds(const DistributedProblem& orig_prob) {
   // todo : tell postsolver about released variables
   assert(0 && "not yet properly implemented");

#ifndef NDEBUG
   if (my_rank == 0)
      std::cout << "Resetting all presolved variable bounds of originally free variables\n";
#endif

   long long n = 0;
   for (int node = -1; node < nChildren; ++node) {
      n += resetOriginallyFreeVarsBounds(getSimpleVecFromColStochVec(*orig_prob.primal_lower_bound_indicators, node), getSimpleVecFromColStochVec(*orig_prob.primal_upper_bound_indicators, node),
            node);
      if (my_rank != 0 && node == -1)
         n = 0;
   }

#ifndef NDEBUG
   PIPS_MPIgetSumInPlace(n);
   if (my_rank == 0)
      std::cout << "Reset " << n << " bounds\n";
#endif
}

// todo the -2 thing..
long PresolveData::resetOriginallyFreeVarsBounds(const DenseVector<double>& ixlow_orig, const DenseVector<double>& ixupp_orig, int node) {
   long reset_bounds = 0;

   if (nodeIsDummy(node))
      return reset_bounds;

   DenseVector<double>& ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, node);
   DenseVector<double>& ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, node);

   DenseVector<double>& xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, node);
   DenseVector<double>& xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, node);

   DenseVector<int>& nnzs_col_vec = getSimpleVecFromColStochVec(*nnzs_col, node);

   /* check whether row that implied bound is still there - if so, and if the variable is still in that row we can remove the bound again
    * since it should still be implied
    */

   /* todo: actually need to check whether a bound is still an implied one - if so we can reset it - this needs more mechanisms */
   /* store row that implied bound - if row still there - check if bound still implied (or even better bound implied) - if so - reset bound */
   /* print stats on how many bounds were reset */
   for (int col = 0; col < ixlow.length(); ++col) {
      /* do not reset fixed columns */
      if (nnzs_col_vec[col] != 0 && (PIPSisZero(ixupp_orig[col]) || PIPSisZero(ixlow_orig[col]))) {
         int sys_row_lower = getSimpleVecFromColStochVec(*lower_bound_implied_by_system, node)[col];
         int row_lower = getSimpleVecFromColStochVec(*lower_bound_implied_by_row, node)[col];
         int node_row_lower = getSimpleVecFromColStochVec(*lower_bound_implied_by_node, node)[col];
         int sys_row_upper = getSimpleVecFromColStochVec(*upper_bound_implied_by_system, node)[col];
         int row_upper = getSimpleVecFromColStochVec(*upper_bound_implied_by_row, node)[col];
         int node_row_upper = getSimpleVecFromColStochVec(*upper_bound_implied_by_node, node)[col];

         /* do not reset bounds implied by singleton rows since these rows are already removed from the problem */
         if (PIPSisZero(ixupp_orig[col]) && PIPSisEQ(ixupp[col], 1.0)) {
            if (!(0 <= sys_row_upper && sys_row_upper <= 1))
               std::cout << sys_row_upper << "\n";
            assert(0 <= sys_row_upper && sys_row_upper <= 1);
            assert(row_upper != -10);
            assert(node_row_upper != -10);

            const DistributedVector<int>& nnzs = (sys_row_upper == 0) ? *nnzs_row_A : *nnzs_row_C;

            if (getSimpleVecFromRowStochVec(nnzs, (node_row_upper == -2) ? -1 : node_row_upper, (node_row_upper == -2))[row_upper] != 0) {
               ixupp[col] = 0;
               xupp[col] = 0.0;
               ++reset_bounds;
            }
         }

         if (PIPSisZero(ixlow_orig[col]) && PIPSisEQ(ixlow[col], 1.0)) {
            assert(0 <= sys_row_lower && sys_row_lower <= 1);
            assert(row_lower != -10);
            assert(node_row_lower != -10);

            const DistributedVector<int>& nnzs = (sys_row_lower == 0) ? *nnzs_row_A : *nnzs_row_C;

            // todo : problably should also check whether variable is still in row - not necessary for so far implemented presolvers
            if (getSimpleVecFromRowStochVec(nnzs, (node_row_lower == -2) ? -1 : node_row_lower, (row_lower == -2))[row_lower] != 0) {
               ixlow[col] = 0;
               xlow[col] = 0.0;
               ++reset_bounds;
            }
         }
      }
   }
   return reset_bounds;
}

void PresolveData::markRowAsImplyingColumnBound(const COL_INDEX& col, const ROW_INDEX& row, bool upper_bound) {
   // if row.isEmpty() the row is sitting on another process and we cannot do much with the info that the bound is implied
   assert(!col.is_empty());
   // TODO row.isEmpty() - should the node just be invalid?

   auto& by_node = upper_bound ? upper_bound_implied_by_node : lower_bound_implied_by_node;
   auto& by_system = upper_bound ? upper_bound_implied_by_system : lower_bound_implied_by_system;
   auto& by_row = upper_bound ? upper_bound_implied_by_row : lower_bound_implied_by_row;

   getSimpleVecFromColStochVec(*by_node, col) = (row.is_linking_row()) ? -2 : row.node();
   getSimpleVecFromColStochVec(*by_system, col) = (row.is_equality() ? 0 : 1);
   getSimpleVecFromColStochVec(*by_row, col) = row.index();
}

/** returns whether or not the current bound on column col is implied by row */
bool PresolveData::varBoundImpliedFreeBy(bool upper, const COL_INDEX& col, const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(!col.is_empty());

   if (0 == get_nnz(row))
      return false;

   /* check whether bounds is actually still implied by the row -- also checks whether col is still in that row */
   bool upper_implied, lower_implied;
   varboundImpliedFreeFullCheck(upper_implied, lower_implied, col, row);
   if (upper)
      return upper_implied;
   else
      return lower_implied;
}

/* uses current activities (non-updated) to check whether said column's bounds are implied by row */
void PresolveData::varboundImpliedFreeFullCheck(bool& upper_implied, bool& lower_implied, const COL_INDEX& col, const ROW_INDEX& row) const {
   assert(!row.is_empty());
   assert(!col.is_empty());

   upper_implied = false;
   lower_implied = false;

   /* calculate implied bounds and check whether the col bounds are actually still implied */

   /* get activities */
   double max_act, min_act;
   int max_ubndd, min_ubndd;
   getRowActivities(row, max_act, min_act, max_ubndd, min_ubndd);

   /* get matrix in order to get the coefficient of col in row */
   const SparseStorageDynamic& mat = getSparseGenMatrix(row, col)->getStorageDynamic();

   const int row_start = mat.getRowPtr(row.index()).start;
   const int row_end = mat.getRowPtr(row.index()).end;
   int col_ptr;

   /* find coefficient and column */
   for (col_ptr = row_start; col_ptr < row_end; ++col_ptr) {
      int col_mat = mat.getJcolM(col_ptr);
      if (col.index() == col_mat)
         break;
   }

   /* if nothing was found the column has already been removed from that row and nothing is implied anymore */
   if (col_ptr == row_end)
      return;

   /* coefficient of col in row */
   const double coeff = mat.getMat(col_ptr);
   assert(!PIPSisZero(coeff));

   /* current bounds */
   const auto [xlow, xupp] = get_bounds(col);

   if (coeff > 0) {
      if (xlow != INF_NEG)
         min_act -= coeff * xlow;
      else
         --min_ubndd;

      if (xupp != INF_POS)
         max_act -= coeff * xupp;
      else
         --max_ubndd;
   }
   else if (coeff < 0) {
      if (xupp != INF_POS)
         min_act -= coeff * xupp;
      else
         --min_ubndd;

      if (xlow != INF_NEG)
         max_act -= coeff * xlow;
      else
         --max_ubndd;
   }

   const double lhs = presol_get_row_lhs(row);
   const double rhs = presol_get_row_rhs(row);

   /* check bound implied by row */
   /* calculate an check implied upper bound */
   if (max_ubndd == 0 && lhs != INF_NEG) {
      /* lhs <= ax + y */
      assert(presol_has_row_lhs(row));

      if (0.0 < coeff) {
         /* [lhs - max(y)] / a <= x */
         const double implied_lowerbound = (lhs - max_act) / coeff;
         lower_implied = PIPSisLE(xlow, implied_lowerbound);
      }
      else if (coeff < 0.0) {
         /* [lhs - max(y)] / a >= x */
         const double implied_upperbound = (lhs - max_act) / coeff;
         upper_implied = PIPSisLE(implied_upperbound, xupp);
      }
   }

   /* calculate an check implied lower bound */
   if (min_ubndd == 0 && rhs != INF_POS) {
      /* ax + y <= rhs */
      assert(presol_has_row_rhs(row));

      if (0.0 < coeff) {
         /* x <= [rhs - min(y)] / a */
         const double implied_upperbound = (rhs - min_act) / coeff;
         upper_implied = PIPSisLE(implied_upperbound, xupp);
      }
      else if (coeff < 0.0) {
         /* x >= [rhs - min(y)] / a */
         const double implied_lowerbound = (rhs - min_act) / coeff;
         lower_implied = PIPSisLE(xlow, implied_lowerbound);
      }
   }
}

void PresolveData::fixEmptyColumn(const COL_INDEX& col, double val) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(!was_removed(col));

   if (postsolver) {
      const double obj_value = presol_get_column_objective(col);
      const auto [lb, ub] = get_bounds(col);

      assert(PIPSisLE(lb, val));
      assert(PIPSisLE(val, ub));

      postsolver->notifyFixedEmptyColumn(col, val, obj_value, lb, ub);
      assert(postsolver->was_removed(col));
   }

   removeColumn(col, val);

   assert(get_nnz(col) == 0);
}

void PresolveData::startColumnFixation() {
   if (postsolver)
      postsolver->putLinkingRowIneqSyncEvent();
}

void PresolveData::fixColumn(const COL_INDEX& col, double value) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: " << col << " got fixed to " << value << "\n";

   /* current upper and lower bound as well as column - linking variables have to be done by all processes simultaneously because communication in postsolve is required */
   if (postsolver) {
      const double obj_coeff = presol_get_column_objective(col);
      postsolver->notifyFixedColumn(col, value, obj_coeff, getSystemMatrix(SystemType::EQUALITY_SYSTEM), getSystemMatrix(SystemType::INEQUALITY_SYSTEM));
   }

#ifndef NDEBUG
   const auto [xlow, xupp] = get_bounds(col);

   assert(xlow != INF_NEG);
   assert(xupp != INF_POS);
   assert(PIPSisEQ(xlow, xupp, 1e-10));
   assert(PIPSisEQ(xlow, value, 1e-10));
#endif

   removeColumn(col, value);

   assert_if_then (!col.is_linking_col(), get_nnz(col) == 0);
}

/* an empty col indicates that a singleton row is being removed that is not on this process for Ai and Ci call the synced method */
void PresolveData::removeSingletonRow(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert_if_then(col.is_linking_col(), row.node() == -1);
   assert(get_nnz(row) == 1);

   if (!col.is_empty()) {
      assert(xlow_new != INF_NEG || xupp_new != INF_POS);
      assert((row.is_equality() && xlow_new == xupp_new) || (xlow_new == INF_NEG || xupp_new == INF_POS));

      /* check for infeasibility of the newly found bounds */
      checkBoundsInfeasible(col, xlow_new, xupp_new);

      const auto [xlow_old, xupp_old] = get_bounds(col);

      /* adjust bounds of column - singletons columns will always be used here since we want to remove the corresponding row */
      bool tightened = updateColBounds(col, xlow_new, xupp_new);

      /* notify postsolver */
      if (tightened && postsolver)
         postsolver->notifySingletonRowBoundsTightened(row, col, xlow_old, xupp_old, xlow_new, xupp_new, coeff);
   }

   /* remove redundant row */
   removeRedundantRow(row);
}

void PresolveData::removeSingletonRowSynced(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff) {
   assert(col.is_node_valid(nChildren));
   assert(col.is_linking_col());

   assert(PIPS_MPIisValueEqual(col.index()));
   assert(PIPS_MPIisValueEqual(xlow_new));
   assert(PIPS_MPIisValueEqual(xupp_new));

   if (!row.is_empty()) {
      assert(get_nnz(row) == 1);
      assert((row.is_equality() && xlow_new == xupp_new) || (xlow_new == INF_NEG || xupp_new == INF_POS));
   }

   /* exactly one process should have a non-empty row */
   assert(PIPS_MPIgetSum(row.is_empty() ? 0 : 1) == 1);

   assert(xlow_new != INF_NEG || xupp_new != INF_POS);

   /* check for infeasibility of the newly found bounds */
   checkBoundsInfeasible(col, xlow_new, xupp_new);

   const auto [xlow_old, xupp_old] = get_bounds(col);

   /* adjust bounds of column - singletons columns will always be used here since we want to remove the corresponding row */
   bool tightened = updateColBounds(col, xlow_new, xupp_new);

   /* notify postsolver */
   if (tightened && postsolver)
      postsolver->notifySingletonRowBoundsTightened(row, col, xlow_old, xupp_old, xlow_new, xupp_new, coeff);

   /* remove redundant row */
   if (!row.is_empty())
      removeRedundantRow(row);
}

void PresolveData::startBoundTightening() {
   if (postsolver)
      postsolver->beginBoundTightening();

   in_bound_tightening = true;
}

bool PresolveData::rowPropagatedBounds(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new) {
   assert(!col.is_empty());
   assert(in_bound_tightening);
   assert(col.is_node_valid(nChildren));
   assert_if_then(!row.is_empty(), row.is_node_valid(nChildren));

   const bool at_root_node = !row.is_empty() && col.is_linking_col() && row.node() == -1;

#ifndef NDEBUG
   if (col.is_linking_col() && !at_root_node) {
      assert(PIPS_MPIisValueEqual(col.index()));
      assert(PIPS_MPIisValueEqual(xlow_new));
      assert(PIPS_MPIisValueEqual(xupp_new));
      assert(PIPS_MPIgetSum(row.is_empty() ? 0 : 1) == 1);
   }
   else if (col.is_linking_col() && at_root_node) {
      assert(PIPS_MPIisValueEqual(col.index()));
      assert(PIPS_MPIisValueEqual(xlow_new));
      assert(PIPS_MPIisValueEqual(xupp_new));
   }
#endif

   if (xlow_new == INF_NEG && xupp_new == INF_POS)
      return false;

   const auto [xlow_old, xupp_old] = get_bounds(col);

   if (track_col && tracked_col == col) {
      std::cout << "TRACKING_COLUMN: new bounds [" << xlow_new << ", " << xupp_new << "] propagated for column " << col << " from row " << row
                << ":\n";
      std::cout << "\tbounds were [" << xlow_old << ", " << xupp_old << "]\n";
   }

   checkBoundsInfeasible(col, xlow_new, xupp_new);

   /* adjust bounds */
   bool upper_bound_changed = false;
   bool lower_bound_changed = false;

   const double min_impact_bound_change = feastol;
   // TODO : do not tighten bounds if impact is too low or bound is bigger than threshold_bound_tightening
   // if( fabs(ubx) < 1e8 && (PIPSisZero(ixupp) || feastol * 1e3 <= fabs(xupp- ubx) ) )

   /// set upper bound
   if (xupp_new < xupp_old) {
      if (std::fabs(xupp_new) < limit_max_bound_accepted && min_impact_bound_change <= (xupp_old - xupp_new)) {
         if (std::fabs(xupp_new) < 1e-8) {
            xupp_new = 0.0;
         }

         assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(xupp_new));
         assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(xupp_old));

         if (updateColUpperBound(col, xupp_new)) {
            /* store node and row that implied the bound (necessary for resetting bounds later on) */
            markRowAsImplyingColumnBound(col, row, true);
            upper_bound_changed = true;
         }
      }
   }
   /// set lower bound
   if (xlow_old < xlow_new) {
      if (std::fabs(xlow_new) < limit_max_bound_accepted && min_impact_bound_change <= (xlow_old - xlow_new)) {
         if (std::fabs(xlow_new) < 1e-8) {
            xlow_new = 0.0;
         }

         assert_if_then (col.is_linking_col(), PIPS_MPIisValueEqual(xlow_new));
         assert_if_then (col.is_linking_col(), PIPS_MPIisValueEqual(xlow_old));

         if (updateColLowerBound(col, xlow_new)) {
            /* store node and row that implied the bound (necessary for resetting bounds later on) */
            markRowAsImplyingColumnBound(col, row, false);
            lower_bound_changed = true;
         }
      }
   }

   /// if a linking variable was tightened (with a row that is not in B0) it's dual has to be communicated in postsolve
   /// if a linking row was used to tighten a bound it has to be stored on all processes and used for postsolve by all processes (if the bound was tight)
   /// for linking variables we need to figure out a row that has been used for it's tightening

   /// every process should have the same root node data thus all of them should propagate their rows similarly
   if ((lower_bound_changed || upper_bound_changed) && col.is_linking_col())
      assert(outdated_linking_var_bounds == true);

   /// linking rows require a different postsolve event since propagating linking rows need to be stored by every process and need to be postsolved at the same time
   if (postsolver) {
      if (lower_bound_changed)
         postsolver->notifyRowPropagatedBound(row, col, xlow_old, xlow_new, false, getSystemMatrix(row.system_type()));
      if (upper_bound_changed)
         postsolver->notifyRowPropagatedBound(row, col, xupp_old, xupp_new, true, getSystemMatrix(row.system_type()));
   }

   if (!row.is_empty()) {
      if ((lower_bound_changed || upper_bound_changed) && row.is_linking_row() && !at_root_node) {
         postsolve_linking_row_propagation_needed = true;

         if (row.is_equality())
            store_linking_row_boundTightening_A[row.index()] = 1;
         else
            store_linking_row_boundTightening_C[row.index()] = 1;
      }
   }

   outdated_linking_var_bounds = false;

#ifndef NDEBUG
   const auto [xlow_after, xupp_after] = get_bounds(col);
   assert(xlow_after <= xupp_after);
#endif
   return (lower_bound_changed || upper_bound_changed);
}

void PresolveData::endBoundTightening() {
   syncPostsolveOfBoundsPropagatedByLinkingRows();

   if (postsolver)
      postsolver->endBoundTightening(store_linking_row_boundTightening_A, store_linking_row_boundTightening_C, getSystemMatrix(SystemType::EQUALITY_SYSTEM),
            getSystemMatrix(SystemType::INEQUALITY_SYSTEM));

   std::fill(store_linking_row_boundTightening_A.begin(), store_linking_row_boundTightening_A.end(), 0);
   std::fill(store_linking_row_boundTightening_C.begin(), store_linking_row_boundTightening_C.end(), 0);

   in_bound_tightening = false;
}

void PresolveData::checkBoundsInfeasible(const COL_INDEX& col, double xlow_new, double xupp_new) const {
   assert(xlow_new != INF_NEG || xupp_new != INF_POS);
   assert(!col.is_empty());

   /* get current bounds */
   const auto [xlow, xupp] = get_bounds(col);

   if (!PIPSisLEFeas(std::max(xlow_new, xlow), std::min(xupp_new, xupp))) {
      std::cout << "[" << std::max(xlow_new, xlow) << ", " << std::min(xupp_new, xupp) << "] not in [" << xlow << ", " << xupp << "] for " << col
                << "\n";
      PIPS_MPIabortInfeasible("Detected infeasible new bounds!", "PresolveData.C", "checkBoundsInfeasible");
   }
}

void PresolveData::syncPostsolveOfBoundsPropagatedByLinkingRows() {
   PIPS_MPIgetLogicOrInPlace(postsolve_linking_row_propagation_needed);

   if (!postsolve_linking_row_propagation_needed)
      return;

   // sync array of rows that propagated
   PIPS_MPIsumArrayInPlace(store_linking_row_boundTightening_A);
   PIPS_MPIsumArrayInPlace(store_linking_row_boundTightening_C);

   postsolve_linking_row_propagation_needed = false;
}

void PresolveData::transfrom_ineqalities_to_equalities()
{
   assert(reductionsEmpty());
   delete_transposed();

   // TODO : check if there is inequalities..
   if (postsolver) {
      postsolver->notifyTransformedInequalitiesIntoEqualties();
   }

   for (int node = -1; node < nChildren; ++node) {
      transform_inequalities_into_equalities(node);
   }
}

/** tightening row1's lhs and rhs via row2; row1 = factor * row2 */
void PresolveData::tightenRowBoundsParallelRow(const ROW_INDEX& row1, const ROW_INDEX& row2, double lhs_new, double rhs_new, double factor) {
   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(row1.is_node_valid(nChildren) && row2.is_node_valid(nChildren));
   assert(!row1.is_linking_row());
   assert(!row2.is_linking_row());
   assert(row1.is_inequality());
   assert(row2.is_inequality());
   assert(INF_NEG < lhs_new || rhs_new < INF_POS);
   assert(!was_removed(row1));
   assert(!was_removed(row2));
   assert(PIPSisLE(lhs_new, rhs_new));

   if (track_row && tracked_row == row1) {
      std::cout << "TRACKING_ROW: before RHS LHS adjustment\n";
      writeRowLocalToStreamDense(std::cout, row1);
   }

   const auto [lhs, rhs] = get_bounds(row1);

   assert(PIPSisLE(std::max(lhs, lhs_new), std::min(rhs, rhs_new)));

   assert_if_then(lhs_new != INF_NEG, PIPSisLT(lhs, lhs_new));
   assert_if_then(rhs_new != INF_POS, PIPSisLT(rhs_new, rhs));

   if (postsolver)
      postsolver->notifyParallelRowsBoundsTightened(row1, row2, lhs, rhs, lhs_new, rhs_new, factor);

   if (lhs_new != INF_NEG) {
      presol_get_ineq_lhs(row1) = lhs_new;
      presol_get_ineq_lhs_ind(row1) = 1.0;
   }

   if (rhs_new != INF_POS) {
      presol_get_ineq_rhs(row1) = rhs_new;
      presol_get_ineq_rhs_ind(row1) = 1.0;
   }

   if (track_row && tracked_row == row1) {
      std::cout << "TRACKING_ROW: after RHS LHS adjustment\n";
      writeRowLocalToStreamDense(std::cout, row1);
   }
}

/** this methods does not call any postsolve procedures but simply changes the bounds (lhs, rhs) by value */
void PresolveData::adjustMatrixRhsLhsBy(const ROW_INDEX& row, double value, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   if (track_row && tracked_row == row) {
      std::cout << "TRACKING_ROW: RHS LHS of row " << row << " being adjusted by " << value << "\n";
      writeRowLocalToStreamDense(std::cout, row);
   }

   if (PIPSisEQ(value, 0.0))
      return;

   if (row.is_linking_row() && !at_root) {
      outdated_lhsrhs = true;
      row.is_equality() ? (*bound_chgs_A)[row.index()] += value : (*bound_chgs_C)[row.index()] += value;
      return;
   }

   if (row.is_equality()) {
      presol_get_eq_rhs(row) += value;
   }
   else {
      if (presol_has_ineq_lhs(row))
         presol_get_ineq_lhs(row) += value;
      if (presol_has_ineq_rhs(row))
      presol_get_ineq_rhs(row) += value;
   }

   if (track_row && tracked_row == row) {
      std::cout << "TRACKING_ROW: after RHS LHS adjustment\n";
      writeRowLocalToStreamDense(std::cout, row);
   }
}

void PresolveData::reduceNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));
   assert_if_then(at_root, row.node() == -1);
   assert(0 <= amount);

   changeNnzCounterRow(row, -amount, at_root);
}

void PresolveData::increaseNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));
   assert_if_then(at_root, row.node() == -1);
   assert(0 <= amount);

   changeNnzCounterRow(row, amount, at_root);
}

void PresolveData::changeNnzCounterRow(const ROW_INDEX& row, int amount, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   if (amount == 0)
      return;

   /* linking constraints get stored */
   if (row.is_linking_row() && !at_root) {
      int& chgs = (row.is_equality() ? *nnzs_row_A_chgs : *nnzs_row_C_chgs)[row.index()];

      chgs += amount;
      outdated_nnzs = true;

      assert(0 <= get_nnz(row));
   }
   else {
      int& nnzs_row = presol_get_row_nnz(row);

      nnzs_row += amount;
      assert(0 <= nnzs_row);

      if (nnzs_row == 1)
         singleton_rows.push(row);
   }
}

void PresolveData::reduceNnzCounterColumnBy(const COL_INDEX& col, int amount, bool at_root) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(0 <= amount);

   changeNnzCounterColumn(col, -amount, at_root);
}

void PresolveData::increaseNnzCounterColumnBy(const COL_INDEX& col, int amount, bool at_root) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(0 <= amount);
   changeNnzCounterColumn(col, amount, at_root);
}

void PresolveData::changeNnzCounterColumn(const COL_INDEX& col, int amount, bool at_root) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));

   if (amount == 0)
      return;

   /* linking constraints get stored */
   if (col.is_linking_col() && !at_root) {
      int& chgs = (*nnzs_col_chgs)[col.index()];
      chgs += amount;
      assert(0 <= get_nnz(col));
      outdated_nnzs = true;
   }
   else {
      int& nnzs = presol_get_column_nnz(col);
      nnzs += amount;
      assert(0 <= nnzs);

      if (nnzs == 1)
         singleton_cols.push(col);
   }
}

/** removes a column from the whole system A, C by fixing x to fixation
 * updates non-zero counters, rhs, lhs, objective offset and activities
 * does not call postsolve routines
 */
void PresolveData::removeColumn(const COL_INDEX& col, double fixation) {
   assert(!col.is_empty());
   /* have to tell the postsolver first if existent */
   assert(was_removed(col));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));
   assert(col.is_node_valid(nChildren));

   // TODO : use BLOCK_INDEX instead
   if (col.is_linking_col()) {
      /* B0 */
      const BLOCK_INDEX B0_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1);
      removeColumnFromBlock(col, B0_block, fixation);

      /* D0 */
      const BLOCK_INDEX D0_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1);
      removeColumnFromBlock(col, D0_block, fixation);

      /* Bl0 */
      if (hasLinking(SystemType::EQUALITY_SYSTEM))
      {
         const BLOCK_INDEX BL0_block(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1);
         removeColumnFromBlock(col, BL0_block, fixation);
      }

      /* Dl0 */
      if (hasLinking(SystemType::INEQUALITY_SYSTEM))
      {
         const BLOCK_INDEX DL0_block(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1);
         removeColumnFromBlock(col, DL0_block, fixation);
      }

      for (int i = 0; i < nChildren; ++i) {
         /* Ai, Ci */
         if (!nodeIsDummy(i)) {
            const BLOCK_INDEX Ai_block(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, i);
            const BLOCK_INDEX Ci_block(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, i);

            removeColumnFromBlock(col, Ai_block, fixation);
            removeColumnFromBlock(col, Ci_block, fixation);
         }
      }
   }
   else {
      /* Bi and Di */
      const BLOCK_INDEX Bi_block(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node());
      const BLOCK_INDEX Di_block(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node());

      removeColumnFromBlock(col, Bi_block, fixation);
      removeColumnFromBlock(col, Di_block, fixation);

      if (hasLinking(SystemType::EQUALITY_SYSTEM))
      {
         /* Bli */
         const BLOCK_INDEX Bli_block(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node());
         removeColumnFromBlock(col, Bli_block, fixation);
      }
      if (hasLinking(SystemType::INEQUALITY_SYSTEM))
      {
         /* Dli */
         const BLOCK_INDEX Dli_block(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node());
         removeColumnFromBlock(col, Dli_block, fixation);
      }
   }

   /* adjust objective function */
   if (!col.is_linking_col() || my_rank == 0) {
      double objective_factor = presol_get_column_objective(col);
      obj_offset_chgs += objective_factor * fixation;
   }

   /* mark column as removed */
   markColumnRemoved(col);
}

/** remove column - adjust lhs, rhs and activity as well as nnz_counters */
void PresolveData::removeColumnFromBlock(const COL_INDEX& col, const BLOCK_INDEX& block, double fixation) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(block.is_node_valid(nChildren));

   const bool at_root = (block.node() == -1);

   if (at_root)
      assert(PIPS_MPIisValueEqual(col.index()));

   SparseMatrix* mat = getSparseGenMatrix(block);
   const SparseStorageDynamic& matrix_transp = mat->getStorageDynamicTransposed();

   assert(col.index() < matrix_transp.n_rows());

   const bool linking_row = (block.block_type() == BlockType::BL_MAT);
   /* remove all entries in column from the sparse storage dynamic */
   for (int j = matrix_transp.getRowPtr(col.index()).start; j < matrix_transp.getRowPtr(col.index()).end; j++) {
      const int row_index = matrix_transp.getJcolM(j);
      const double coeff = matrix_transp.getMat(j);

      const ROW_INDEX row = ROW_INDEX(block.system_type(), linking_row ? -1 : block.node(), row_index, linking_row);
      assert(!PIPSisEQ(0.0, coeff));

      if (track_row && tracked_row == row)
         std::cout << "TRACKING_ROW: fixation of " << col << " in " << row << "\n";

      /* remove the entry, adjust activity and row counters and rhs/lhs */
      if (postsolver) {
         postsolver->notifyRowModified(row);
         postsolver->notifyColModified(col);
      }

      reduceNnzCounterRowBy(row, 1, at_root);

      adjustMatrixRhsLhsBy(row, -coeff * fixation, at_root);

      adjustRowActivityFromDeletion(row, col, coeff);

      if (track_row && tracked_row == row) {
         std::cout << "TRACKING_ROW: after removal of column\n";
         writeRowLocalToStreamDense(std::cout, row);

         double act_min, act_max;
         int act_min_ubndd, act_max_ubndd;
         getRowActivities(row, act_max, act_min, act_max_ubndd, act_min_ubndd);

         std::cout << "TRACKING_ROW: New activity of row " << row << "\n";
         std::cout << "\tnew min/max activity is: " << act_min << "/" << act_max << ", min/max unbounded counters are " << act_min_ubndd << "/"
                   << act_max_ubndd << "\n";
      }
   }

   /* adjust column counters */
   reduceNnzCounterColumnBy(col, matrix_transp.getRowPtr(col.index()).end - matrix_transp.getRowPtr(col.index()).start, at_root);

   /* delete col in matrix and transposed */
   mat->removeCol(col.index());
}

/* tighten bounds of singleton column col1 in row implied via singleton column col2 in row2 */
void PresolveData::tightenBoundsNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double lb_new, double ub_new, double scalar, double translation, double parallel_factor) {
   // TODO track row and col..

   assert(!row1.is_empty());
   assert(!row2.is_empty());
   assert(!row1.is_linking_row());
   assert(!row2.is_linking_row());
   assert(row1.is_equality());
   assert(!was_removed(row1));
   assert(!was_removed(row2));

   assert_if_then(row2.is_inequality(), !col1.is_empty() && col2.is_empty() && scalar == INF_POS && translation == INF_POS);
   assert_if_then(row2.is_equality(), !col2.is_empty());
   assert_if_then(!col1.is_empty(), !was_removed(col1));
   assert_if_then(!col2.is_empty(), !was_removed(col2));

   if (lb_new == INF_NEG && ub_new == INF_POS)
      return;

   const double lb1 = !col1.is_empty() ? presol_get_column_lb(col1) : INF_NEG;
   const double ub1 = !col1.is_empty() ? presol_get_column_ub(col1) : INF_POS;

   if(lb_new < lb1 && ub1 < ub_new)
      return;

   if (postsolver) {
      const double lb2 = !col2.is_empty() ? presol_get_column_lb(col2) : INF_NEG;
      const double ub2 = !col2.is_empty() ? presol_get_column_ub(col2) : INF_POS;

      /* one of the bounds has to be a tightening one */
      assert(PIPSisLE(lb1, lb_new) || PIPSisLE(ub_new, ub1));

      const double coef1 = !col1.is_empty() ? getRowCoeff(row1, col1) : 0.0;
      const double coef2 = !col2.is_empty() ? getRowCoeff(row2, col2) : 0.0;

      assert_if_then(!col2.is_empty(), !PIPSisZero(coef2));

      const double rhs1 = row2.is_inequality() ? presol_get_row_rhs(row1) : 0.0;

      const double lhs2 = row2.is_inequality() ? presol_get_ineq_lhs(row2) : 0.0;
      const double rhs2 = row2.is_inequality() ? presol_get_ineq_rhs(row2) : 0.0;

      assert_if_then(!presol_has_row_lhs(row2), lhs2 == INF_NEG);
      assert_if_then(!presol_has_row_rhs(row2), rhs2 == INF_POS);

      postsolver->notifyNearlyParallelRowBoundsTightened(row1, row2, col1, col2, lb1, ub1, lb2, ub2, coef1, coef2,
            scalar, translation, parallel_factor, rhs1, lhs2, rhs2);
   }

   /* adjust bounds and remove inequality row */
   updateColBounds(col1, lb_new, ub_new);
}

void PresolveData::startParallelRowPresolve() {
   if (postsolver)
      postsolver->putLinkingVarsSyncEvent();
}

/* a singleton variable is substituted out of the problem and then it's original row can be removed from the problem */
void PresolveData::substituteVariableNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double scalar,
      double translation, double parallelity) {
   assert(!row1.is_empty() && !row2.is_empty());
   assert_if_then(col1.is_empty(), row1.is_equality());
   assert(!col2.is_empty());
   assert(row1.node() == row2.node());
   assert_if_then(row1.is_inequality(), PIPSisZero(translation));

   // TODO: track row
   const double obj_col1 = !col1.is_empty() ? presol_get_column_objective(col1) : INF_POS;
   const double obj_col2 = presol_get_column_objective(col2);

   if (postsolver) {
      const auto [lb_col2, ub_col2] = get_bounds(col2);

      const double coeff_col1 = !col1.is_empty() ? getRowCoeff(row1, col1) : 0.0;
      const double coeff_col2 = getRowCoeff(row2, col2);

      postsolver->notifyNearlyParallelRowSubstitution(row1, row2, col1, col2, scalar, translation, obj_col1, obj_col2, lb_col2, ub_col2,
            coeff_col1, coeff_col2, parallelity);
   }

   /* adapt the objective vector and the row2 */
   const double val_offset = translation * obj_col2;
   const double change_obj_var1 = scalar * obj_col2;

   bool col1_at_root = col1.is_empty() ? false : (col1.is_linking_col() && row1.node() == -1);
   bool col2_at_root = (col2.is_linking_col() && row1.node() == -1);

   const double coeff_col2 = getRowCoeff(row2, col2);

   /* add col1 with coefficient scalar * coeff_col2 to row */
   if (!col1.is_empty()) {
      const double coeff_col1_row2 = scalar * coeff_col2;
      addCoeffColToRow(coeff_col1_row2, col1, row2);
   }

   /* remove old entry from matrix */
   const double offset = translation * coeff_col2;

   getSparseGenMatrix(row2, col2)->removeEntryAtRowCol(row2.index(), col2.index());
   reduceNnzCounterRowBy(row2, 1, false);
   reduceNnzCounterColumnBy(col2, 1, col2_at_root);

   /* adjust right hand side / left hand side by  -d * coeff_col2 */
   if (row2.is_inequality()) {
      if (!PIPSisZero(getSimpleVecFromRowStochVec(*presProb->inequality_lower_bound_indicators, row2)))
         getSimpleVecFromRowStochVec(*presProb->primal_lower_bounds, row2) -= offset;
      if (!PIPSisZero(getSimpleVecFromRowStochVec(*presProb->inequality_upper_bound_indicators, row2)))
         getSimpleVecFromRowStochVec(*presProb->primal_upper_bounds, row2) -= offset;
   }
   else
      getSimpleVecFromRowStochVec(*presProb->equality_rhs, row2) -= offset;

   if (!col1.is_empty()) {
      if (!col1.is_linking_col() || col1_at_root) {
         presol_get_column_objective(col1) += change_obj_var1;
         objOffset += val_offset;
      }
      else {
         /* var1 is a linking variable - store objective adaption and allreduce them */
         (*objective_vec_chgs)[col1.index()] += change_obj_var1;
         outdated_obj_vector = true;
         obj_offset_chgs += val_offset;
      }
   }

   if (!col2.is_linking_col() || col2_at_root)
      presol_get_column_objective(col2) = 0.0;
   else {
      (*objective_vec_chgs)[col2.index()] -= presol_get_column_objective(col2);
      assert(PIPSisZero((*objective_vec_chgs)[col2.index()] + presol_get_column_objective(col2)));
      outdated_obj_vector = true;
   }
}

void PresolveData::removeRedundantParallelRow(const ROW_INDEX& rm_row, const ROW_INDEX& par_row) {
   assert(!rm_row.is_empty());
   assert(!par_row.is_empty());
   assert(!was_removed(rm_row));
   assert(!was_removed(par_row));

   if (postsolver) {
      const auto [lhs_row1, rhs_row1] = get_bounds(rm_row);
      const auto [lhs_ind_row1, rhs_ind_row1] = row_get_bound_indicators(rm_row);

#ifndef NDEBUG
      // TODO : assert that rows are actually parallel...
#endif
      postsolver->notifyRedundantRow(rm_row, lhs_ind_row1, rhs_ind_row1, lhs_row1, rhs_row1, getSystemMatrix(rm_row.system_type()));
      assert(was_removed(rm_row));
   }

   if (track_row && tracked_row == rm_row)
      std::cout << "TRACKING_ROW: removal of tracked row as parallel and redundant row to " << par_row << "\n";

   removeRow(rm_row);
}

void PresolveData::removeRedundantSide(const ROW_INDEX& row, bool is_upper_side) {
   assert(!row.is_empty());
   assert(row.is_inequality());
   assert(!was_removed(row));

   /** The row should have two sides - elsewise removing its only bound makes it redundant. */
   assert(presol_has_row_lhs(row));
   assert(presol_has_row_rhs(row));

   postsolver->notifyRedundantSide(row, is_upper_side, presol_get_row_lhs(row), presol_get_row_rhs(row));

   if (track_row && tracked_row == row)
      std::cout << "TRACKING_ROW: removal of " << (is_upper_side ? "rhs" : "lhs") << "of tracked row as redundant" << std::endl;
}

void PresolveData::removeRedundantRow(const ROW_INDEX& row) {
   assert(!row.is_empty());

   if (postsolver) {
      assert(!was_removed(row));
      assert(presol_has_row_lhs(row) || presol_has_row_rhs(row));

      const auto [lhs, rhs] = get_bounds(row);

#ifndef NDEBUG
      /// singelton rows can get removed as redundant even when the bounds on x do not seem to match the current rhs/lhs
      /// this is the case when we are first locally collect all singleton rows with linking variable entries
      if (get_nnz(row) != 1) {
         double max_act = 0;
         double min_act = 0;

         int max_ubndd = 0;
         int min_ubndd = 0;

         getRowActivities(row, max_act, min_act, max_ubndd, min_ubndd);

         if (presol_has_row_lhs(row)) {
            assert(min_ubndd <= 1);

            if (min_ubndd == 0)
               assert(PIPSisLEFeas(lhs, min_act));
         }
         if (presol_has_row_rhs(row)) {
            assert(max_ubndd <= 1);

            if (max_ubndd == 0)
               assert(PIPSisLEFeas(max_act, rhs));
         }
      }
#endif

      postsolver->notifyRedundantRow(row, lhs != INF_NEG, rhs != INF_POS, lhs, rhs, getSystemMatrix(row.system_type()));
      assert(postsolver->was_removed(row));
   }

   if (track_row && tracked_row == row)
      std::cout << "TRACKING_ROW: removal of tracked row as redundant row\n";

   removeRow(row);
}

void PresolveData::startSingletonColumnPresolve() {
   if (postsolver) {
      postsolver->putLinkingVarsSyncEvent();
      postsolver->putLinkingRowIneqSyncEvent();
   }
}

/** dual fixing for a singleton column */
void PresolveData::fixColumnInequalitySingleton(const COL_INDEX& col, const ROW_INDEX& row, double value, double coeff) {
   assert(!col.is_empty());
   assert(!row.is_empty());

   const auto [lb, ub] = get_bounds(col);

   assert(std::fabs(value) != INF_POS);
   assert(PIPSisLE(lb, value));
   assert(PIPSisLE(value, ub));

   if (postsolver)
      postsolver->notifyFixedSingletonFromInequalityColumn(col, row, value, coeff, lb, ub);

   updateColBounds(col, value, value);
}

void PresolveData::removeFreeColumnSingletonInequalityRow(const ROW_INDEX& row, const COL_INDEX& col, double coeff) {
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(row.is_inequality());
   assert(!was_removed(col));
   assert(!was_removed(row));
   assert_if_then (row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));

   const auto [clow, cupp] = get_bounds(row);
   const double rhs = presol_has_row_lhs(row) ? -clow : cupp;

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: tracked column removed as free column singleton\n";
   if (track_row && tracked_row == row)
      std::cout << "TRACKING_ROW: removal of " << row << " since it contained a free column singleton\n";

   double& ixlow = presol_has_column_lb(col);
   double& xlow = presol_get_column_lb(col);
   double& ixupp = presol_has_column_ub(col);
   double& xupp = presol_get_column_ub(col);

   if (PIPSisZero(ixlow))
      assert(xlow == INF_NEG);
   if (PIPSisZero(ixupp))
      assert(xupp == INF_POS);

   if (postsolver)
      postsolver->notifyFreeColumnSingletonInequalityRow(row, col, rhs, coeff, xlow, xupp, getSystemMatrix(row.system_type()));

   removeRow(row);

   /* remove col and mark it for the fix empty columns presolver */
   ixlow = ixupp = 0.0;
   xlow = INF_NEG;
   xupp = INF_POS;
   if (col.node() == -1)
      outdated_linking_var_bounds = true;

   assert(get_nnz(col) == 0);
   assert_if_then(col.is_linking_col() && my_rank == 0, PIPSisZero(presol_get_column_objective(col) + (*objective_vec_chgs)[col.index()]));
   assert_if_then(!col.is_linking_col(), PIPSisZero(presol_get_column_objective(col)));
}

void PresolveData::removeFreeColumnSingletonInequalityRowSynced(const ROW_INDEX& row, const COL_INDEX& col, double coeff) {
   assert(!row.is_empty());
#ifndef NDEBUG
   const int my_col = !col.is_empty();
   assert(1 == PIPS_MPIgetSum(my_col));
#endif
   MPI_Barrier(MPI_COMM_WORLD);
   assert(PIPS_MPIisValueEqual(row.index()));

   assert_if_then (!col.is_empty(), !was_removed(col));
   assert(!was_removed(row));
   assert(row.is_linking_row());
   assert_if_then(col.is_empty(), coeff == 0.0);

   const double clow = presol_get_ineq_lhs(row);
   const double cupp = presol_get_ineq_rhs(row);

   assert(clow != INF_NEG || cupp != INF_POS);
   assert_if_then(clow != INF_NEG, cupp == INF_POS);
   assert_if_then(cupp != INF_POS, clow == INF_NEG);

   const double rhs = (clow != INF_NEG) ? -clow : cupp;

   if (!col.is_empty()) {
      if (track_col && tracked_col == col)
         std::cout << "TRACKING_COLUMN: tracked column removed as free column singleton\n";
      if (track_row && tracked_row == row)
         std::cout << "TRACKING_ROW: removal of " << row << " since it contained a free column singleton\n";
   }

   PIPS_MPIgetSumInPlace(coeff);

   if (!col.is_empty()) {
      double& ixlow = presol_has_column_lb(col);
      double& xlow = presol_get_column_lb(col);
      double& ixupp = presol_has_column_ub(col);
      double& xupp = presol_get_column_ub(col);

      assert_iff(PIPSisZero(ixlow), xlow == INF_NEG);
      assert_iff(PIPSisZero(ixupp), xupp == INF_POS);

      if (postsolver)
         postsolver->notifyFreeColumnSingletonInequalityRow(row, col, rhs, coeff, xlow, xupp, getSystemMatrix(row.system_type()));

      removeRow(row);

      /* remove col and mark it for the fix empty columns presolver */
      ixlow = xlow = xupp = ixupp = 0;

      assert(PIPSisZero(presol_get_column_objective(col)));
      assert(presol_get_column_nnz(col) == 0);

      if (col.is_linking_col())
         outdated_linking_var_bounds = true;
   }
   else {
      if (postsolver)
         postsolver->notifyFreeColumnSingletonInequalityRow(row, col, rhs, coeff, INF_NEG, INF_POS, getSystemMatrix(row.system_type()));

      removeRow(row);
   }
}

/* for linking rows with non-linking singleton columns this presolver must be called simultaneously - if col is on another process col should an empty index */
void PresolveData::removeImpliedFreeColumnSingletonEqualityRowSynced(const ROW_INDEX& row, const COL_INDEX& col) {
   assert(!row.is_empty());
   assert(row.is_linking_row());
   assert(!was_removed(row));
   assert_if_then(!col.is_empty(), !col.is_linking_col() && !was_removed(col));

#ifndef NDEBUG
   /* only one process has a local linking column */
   const int my_col = !col.is_empty();
   assert(PIPS_MPIgetSum(my_col) == 1);
#endif
   assert(PIPS_MPIisValueEqual(row.index()));

   if (!col.is_empty()) {
      assert(presol_get_column_nnz(col) == 1);

      if (track_col && tracked_col == col)
         std::cout << "TRACKING_COLUMN: tracked column removed as (implied) free column singleton\n";
   }

   if (track_row && tracked_row == row) {
      std::cout << "TRACKING_ROW: removal of " << row << " since it contained an (implied) free column singleton\n";
      writeRowLocalToStreamDense(std::cout, row);
   }

   if (row.is_inequality()) {
      assert(PIPSisEQ(presol_get_ineq_lhs(row), presol_get_ineq_rhs(row)));
      assert(!PIPSisZero(presol_has_ineq_lhs(row)));
      assert(!PIPSisZero(presol_has_ineq_rhs(row)));
   }

   const double rhs = row.is_equality() ? presol_get_eq_rhs(row) : presol_get_ineq_lhs(row);

   double obj_coeff = 0.0;
   double col_coeff = 0.0;

   if (!col.is_empty()) {
      assert(!nodeIsDummy(col.node()));
      obj_coeff = col.is_linking_col() ? presol_get_column_objective(col) + (*objective_vec_chgs)[col.index()]
                                       : presol_get_column_objective(col);
      col_coeff = getRowCoeff(row, col);
   }

   // TODO: make more efficient
   PIPS_MPIgetSumInPlace(col_coeff);
   PIPS_MPIgetSumInPlace(obj_coeff);

   if (!col.is_empty()) {
      const double& xlow = presol_get_column_lb(col);
      const double& xupp = presol_get_column_ub(col);

      assert_iff (PIPSisZero(presol_has_column_lb(col)), xlow == INF_NEG);
      assert_iff (PIPSisZero(presol_has_column_ub(col)), xupp == INF_POS);

      postsolver->notifyFreeColumnSingletonEquality(row, col, rhs, obj_coeff, col_coeff, xlow, xupp, getSystemMatrix(row.system_type()));
   }
   else
      postsolver->notifyFreeColumnSingletonEquality(row, col, rhs, obj_coeff, col_coeff, INF_NEG, INF_POS, getSystemMatrix(row.system_type()));

   /* adapt objective from substitution */
   adaptObjectiveSubstitutedRow(row, col, obj_coeff, col_coeff);

   /* remove row and mark column as empty - will be removed in model cleanup on all processes */
   removeRow(row);

   if (!col.is_empty()) {

      /* remove col and mark it for the fix empty columns presolver */
      presol_has_column_lb(col) = presol_has_column_ub(col) = 0.0;
      presol_get_column_lb(col) = presol_get_column_ub(col) = 0.0;

      assert(PIPSisZero(presol_get_column_objective(col)));
      assert(presol_get_column_nnz(col) == 0);
   }
}

void PresolveData::removeImpliedFreeColumnSingletonEqualityRow(const ROW_INDEX& row, const COL_INDEX& col) {
   /* removing multiple linking variables in one run is possible since they get communicated only when the objective changes get communicated too
    * thus no process will remove a linking variable as singleton column with outdated objective vector information
    */
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(!nodeIsDummy(row.node()));
   assert(!was_removed(row));
   assert(!was_removed(col));

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: tracked column removed as (implied) free column singleton\n";

   if (track_row && tracked_row == row) {
      std::cout << "TRACKING_ROW: removal of " << row << " since it contained an (implied) free column singleton\n";
      writeRowLocalToStreamDense(std::cout, row);
   }

   if (row.is_inequality()) {
      assert(PIPSisEQ(presol_get_ineq_lhs(row), presol_get_ineq_rhs(row)));
      assert(!PIPSisZero(presol_has_ineq_lhs(row)));
      assert(!PIPSisZero(presol_has_ineq_rhs(row)));
   }

   const double rhs = row.is_equality() ? presol_get_eq_rhs(row) : presol_get_ineq_lhs(row);
   const double obj_coeff = col.is_linking_col() ? presol_get_column_objective(col) + (*objective_vec_chgs)[col.index()]
                                               : presol_get_column_objective(col);
   const double col_coeff = getRowCoeff(row, col);

   double& ixlow = presol_has_column_lb(col);
   double& xlow = presol_get_column_lb(col);
   double& ixupp = presol_has_column_ub(col);
   double& xupp = presol_get_column_ub(col);

   assert_iff(PIPSisZero(ixlow), xlow == INF_NEG);
   assert_iff(PIPSisZero(ixupp), xupp == INF_POS);

   if (postsolver)
      postsolver->notifyFreeColumnSingletonEquality(row, col, rhs, obj_coeff, col_coeff, xlow, xupp, getSystemMatrix(row.system_type()));

   /* adapt objective from substitution */
   adaptObjectiveSubstitutedRow(row, col, obj_coeff, col_coeff);

   /* remove row and mark column as empty - will be removed in model cleanup on all processes */
   removeRow(row);

   /* remove col and mark it for the fix empty columns presolver */
   ixlow = ixupp = 0.0;
   xlow = INF_NEG;
   xupp = INF_POS;

   if (col.node() == -1)
      outdated_linking_var_bounds = true;

   assert(get_nnz(col) == 0);
   assert_if_then(col.is_linking_col() && my_rank == 0, PIPSisZero(presol_get_column_objective(col) + (*objective_vec_chgs)[col.index()]));
   assert_if_then(!col.is_linking_col(), PIPSisZero(presol_get_column_objective(col)));
}

/* column col getting substituted with row - must be called simultaneously for linking rows */
void PresolveData::adaptObjectiveSubstitutedRow(const ROW_INDEX& row, const COL_INDEX& col, double obj_coeff, double col_coeff) {
   assert(!row.is_empty());
   assert_if_then (!col.is_empty(), col.is_node_valid(nChildren));
   assert_if_then (!col.is_empty() && col.is_linking_col() && row.node() == -1 && !row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert_if_then (col.is_empty(), row.is_linking_row());
   assert_if_then(row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert(row.is_node_valid(nChildren));

   const BLOCK_INDEX block = BLOCK_INDEX::get_block_index_from_row_col(row, col);

#ifndef NDEBUG
   if (!col.is_empty()) {
      const SparseStorageDynamic& col_mat_tp = getSparseGenMatrix(row, col)->getStorageDynamicTransposed();
      assert((col_mat_tp.getRowPtr(col.index()).end - col_mat_tp.getRowPtr(col.index()).start) == 1);
      assert(row.index() == col_mat_tp.getJcolM(col_mat_tp.getRowPtr(col.index()).start));
      assert(col_coeff == col_mat_tp.getMat(col_mat_tp.getRowPtr(col.index()).start));
      assert(obj_coeff == presol_get_column_objective(col));
   }
#endif

   assert(!PIPSisZero(col_coeff));

   if (!row.is_linking_row()) {
      /* Bmat */
      const BLOCK_INDEX bmat_block(row.system_type(), BlockType::B_MAT, row.node());
      const SparseStorageDynamic& b_mat = getSparseGenMatrix(bmat_block)->getStorageDynamic();

      for (int i = b_mat.getRowPtr(row.index()).start; i < b_mat.getRowPtr(row.index()).end; ++i) {
         const int col_idx = b_mat.getJcolM(i);

         if (col_idx != col.index() || block.block_type() == BlockType::A_MAT)
         {
            COL_INDEX col{row.node(), col_idx};
            presol_get_column_objective(col) -= obj_coeff * b_mat.getMat(i) / col_coeff;
         }
      }

      /* Amat */
      if (row.node() != -1) {
         const BLOCK_INDEX amat_block(row.system_type(), BlockType::A_MAT, row.node());

         const SparseStorageDynamic& a_mat = getSparseGenMatrix(amat_block)->getStorageDynamic();

         for (int i = a_mat.getRowPtr(row.index()).start; i < a_mat.getRowPtr(row.index()).end; ++i) {
            const int col_idx = a_mat.getJcolM(i);

            if (col_idx != col.index() || block.block_type() == BlockType::B_MAT) {
               (*objective_vec_chgs)[col_idx] -= obj_coeff * a_mat.getMat(i) / col_coeff;
               outdated_obj_vector = true;
            }
         }
      }
   }
   else {
      /* Bl0 */
      const BLOCK_INDEX b0mat_block(row.system_type(), BlockType::BL_MAT, -1);
      const SparseStorageDynamic& bl0_mat = getSparseGenMatrix(b0mat_block)->getStorageDynamic();

      for (int i = bl0_mat.getRowPtr(row.index()).start; i < bl0_mat.getRowPtr(row.index()).end; ++i) {
         const int col_ptr = bl0_mat.getJcolM(i);
         const double aij = bl0_mat.getMat(i);
         COL_INDEX col_updated{-1, col_ptr};

         if (col.is_empty())
            presol_get_column_objective(col_updated) -= obj_coeff * aij / col_coeff;
         else if (col_ptr != col.index() || !col.is_linking_col())
            presol_get_column_objective(col_updated) -= obj_coeff * aij / col_coeff;
      }

      /* Bl_i */
      for (int node = 0; node < nChildren; ++node) {
         if (!nodeIsDummy(node)) {
            const BLOCK_INDEX blimat_block(row.system_type(), BlockType::BL_MAT, node);
            const SparseStorageDynamic& bli_mat = getSparseGenMatrix(blimat_block)->getStorageDynamic();

            for (int i = bli_mat.getRowPtr(row.index()).start; i < bli_mat.getRowPtr(row.index()).end; ++i) {
               const int col_ptr = bli_mat.getJcolM(i);
               const double aij = bli_mat.getMat(i);
               COL_INDEX col_updated{node, col_ptr};

               if (col.is_empty())
                  presol_get_column_objective(col_updated) -= obj_coeff * aij / col_coeff;
               else if (col_ptr != col.index() || col.node() != node)
                  presol_get_column_objective(col_updated) -= obj_coeff * aij / col_coeff;
            }
         }
      }
   }

   /* rhs/clow == cupp */
   if (row.is_inequality()) {
      assert(PIPSisEQ(presol_get_ineq_lhs(row), presol_get_ineq_rhs(row)));
      assert(!PIPSisZero(presol_has_ineq_lhs(row)));
      assert(!PIPSisZero(presol_has_ineq_rhs(row)));
   }

   const double rhs = presol_get_row_rhs(row);

   /* this is the case where everyone removes the same row in parallel */
   if (!col.is_empty()) {
      if ((col.is_linking_col() && row.node() == -1) || row.is_linking_row()) {
         if (my_rank == 0)
            obj_offset_chgs += obj_coeff * rhs / col_coeff;
      }
      else
         obj_offset_chgs += obj_coeff * rhs / col_coeff;

      /* if a liking column in a local row gets removed we have to communicate the changes */
      if (!col.is_empty() && col.is_linking_col() && row.node() != -1) {
         (*objective_vec_chgs)[col.index()] -= presol_get_column_objective(col);
         outdated_obj_vector = true;
      }
      else if (!col.is_empty())
         presol_get_column_objective(col) = 0.0;
   }
}

/** adds coeff * col to row */
void PresolveData::addCoeffColToRow(double coeff, const COL_INDEX& col, const ROW_INDEX& row) {
   assert(!PIPSisZero(coeff));

   assert(!row.is_empty());
   assert(!col.is_empty());

   assert(!row.is_linking_row());

   BLOCK_INDEX block = BLOCK_INDEX::get_block_index_from_row_col(row, col);
   const int node = row.is_linking_row() ? col.node() : row.node();

   SparseMatrix* sparse_mat = getSparseGenMatrixFromStochMat(getSystemMatrix(row.system_type()), node, block.block_type());
   assert(sparse_mat);

   const SparseStorageDynamic& mat = sparse_mat->getStorageDynamic();

   if (postsolver) {
      postsolver->notifyColModified(col);
      postsolver->notifyRowModified(row);
   }

   const int row_start = mat.getRowPtr(row.index()).start;
   const int row_end = mat.getRowPtr(row.index()).end;
   const bool new_coeff_in_row = (std::find(mat.getJcolM() + row_start, mat.getJcolM() + row_end, col.index()) == mat.getJcolM() + row_end);

   /* only increase non-zero counters if coeff has not been in the row before */
   if (new_coeff_in_row) {
      const bool at_root = row.node() == -1 && col.is_linking_col();
      increaseNnzCounterColumnBy(col, 1, at_root);
      increaseNnzCounterRowBy(row, 1, at_root);
   }

   sparse_mat->addColToRow(coeff, col.index(), row.index());
}

/* removes row from local system - sets rhs lhs and activities to zero */
void PresolveData::removeRow(const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(!nodeIsDummy(row.node()));

   /* the postsolver must have been notified before the actual removal of the row! */
   assert_if_then(postsolver, was_removed(row));

   if (row.is_linking_row()) {
      assert(row.node() == -1);

      /* Bl0 */
      const BLOCK_INDEX bl0_mat(row.system_type(), BlockType::BL_MAT, -1);
      removeRowFromBlock(row, bl0_mat);

      /* linking rows Bli */
      for (int child = 0; child < nChildren; ++child) {
         if (!nodeIsDummy(child)) {
            const BLOCK_INDEX bli_mat(row.system_type(), BlockType::BL_MAT, child);
            removeRowFromBlock(row, bli_mat);
         }
      }
   }
   else {
      /* Bmat */
      const BLOCK_INDEX b_mat(row.system_type(), BlockType::B_MAT, row.node());
      removeRowFromBlock(row, b_mat);

      /* Amat */
      if (row.node() != -1) {
         const BLOCK_INDEX a_mat(row.system_type(), BlockType::A_MAT, row.node());
         removeRowFromBlock(row, a_mat);
      }
   }

   /* set lhs rhs to zero */
   presol_get_row_rhs(row) = presol_get_row_lhs(row) = 0.0;

   /* set activities and unbounded counters to zero */
   if (row.is_equality()) {
      getSimpleVecFromRowStochVec(*actmax_eq_part, row) = 0.0;
      getSimpleVecFromRowStochVec(*actmin_eq_part, row) = 0.0;
      getSimpleVecFromRowStochVec(*actmax_eq_ubndd, row) = 0;
      getSimpleVecFromRowStochVec(*actmin_eq_ubndd, row) = 0;

      if (row.is_linking_row()) {
         const int row_index = row.index();
         (*actmax_eq_chgs)[row_index] = 0.0;
         (*actmin_eq_chgs)[row_index] = 0.0;
         (*actmax_eq_ubndd_chgs)[row_index] = 0;
         (*actmin_eq_ubndd_chgs)[row_index] = 0;
      }
   }
   else {
      getSimpleVecFromRowStochVec(*actmax_ineq_part, row) = 0.0;
      getSimpleVecFromRowStochVec(*actmin_ineq_part, row) = 0.0;
      getSimpleVecFromRowStochVec(*actmax_ineq_ubndd, row) = 0;
      getSimpleVecFromRowStochVec(*actmin_ineq_ubndd, row) = 0;

      if (row.is_linking_row()) {
         const int row_index = row.index();
         (*actmax_ineq_chgs)[row_index] = 0.0;
         (*actmin_ineq_chgs)[row_index] = 0.0;
         (*actmax_ineq_ubndd_chgs)[row_index] = 0;
         (*actmin_ineq_ubndd_chgs)[row_index] = 0;
      }
   }


#ifndef NDEBUG
   /* assert non-zero counters of row are zero - only works for non-linking rows */
   assert_if_then(!row.is_linking_row(), presol_get_row_nnz(row) == 0);
#endif
}

/** Appends row to system A0 or C0 block and returns its index in the block (e.g. nRowsOld);
 *
 * Appending a row to A0/C0 must be done by all processes at once!
 * TODO: allow append to A_i B_i blocks as well.
 */
int PresolveData::appendRow(SystemType system, const std::vector<double>& rowVal, const std::vector<int>& rowIdx, double lhs, double rhs) {
   assert(rowVal.size() == rowIdx.size());
   assert(lhs != INF_NEG || rhs != INF_POS);
   assert_if_then(system == SystemType::EQUALITY_SYSTEM, lhs == rhs);

   if (rowVal.size() == 0)
      return -1;

   /* Get A0 or C0 depending on the system type. We also need to modify B0/D0 (with empty rows) as the code assumes matching rownnz. */
   int new_row = appendRowToMatrix(system, -1, BlockType::B_MAT, rowVal, rowIdx);
   appendEmptyRowToMatrix(system, -1, BlockType::A_MAT);

   /* Extend and set lhs/rhs. */
   /* set lhs rhs to zero */
   if (system == SystemType::EQUALITY_SYSTEM)
   {
      dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs).append_to_back(-1, false, 1, rhs);

      nnzs_row_A->append_to_back(-1, false, 1, rowVal.size());

      actmax_eq_part->append_to_back(-1, false, 1, 0.0);
      actmin_eq_part->append_to_back(-1, false, 1, 0.0);
      actmax_eq_ubndd->append_to_back(-1, false, 1, 0.0);
      actmin_eq_ubndd->append_to_back(-1, false, 1, 0.0);
   }
   else
   {
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bound_indicators).append_to_back(-1, false, 1, lhs != INF_NEG);
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bound_indicators).append_to_back(-1, false, 1, rhs != INF_POS);

      dynamic_cast<DistributedVector<int>&>(*nnzs_row_C).append_to_back(-1, false, 1, rowVal.size());

      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bounds).append_to_back(-1, false, 1, lhs);
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bounds).append_to_back(-1, false, 1, rhs);

      actmax_ineq_part->append_to_back(-1, false, 1, 0.0);
      actmin_ineq_part->append_to_back(-1, false, 1, 0.0);
      actmax_ineq_ubndd->append_to_back(-1, false, 1, 0.0);
      actmin_ineq_ubndd->append_to_back(-1, false, 1, 0.0);
   }

   compute_row_activity(ROW_INDEX(system, -1, new_row, false));

   return new_row;
}

int PresolveData::appendRowToMatrix(SystemType system, int node, BlockType block_type, const std::vector<double>& rowVal, const std::vector<int>& rowIdx)
{
   assert(rowVal.size() == rowIdx.size());
   assert(block_type == BlockType::B_MAT);

   SparseMatrix* mat = getSparseGenMatrixFromStochMat(getSystemMatrix(system), -1, block_type);

   assert(mat);
   assert(mat->hasDynamicStorage());

   /* Change non-zero counters and mark the columns modified. */
   for (auto col : rowIdx)
   {
      const COL_INDEX col_modified(-1, col);

      if (postsolver)
         postsolver->notifyColModified(col_modified);

      increaseNnzCounterColumnBy(col_modified, 1, true);
   }

   return mat->append_matrix_row(rowVal, rowIdx);
}

void PresolveData::appendEmptyRowToMatrix(SystemType system, int node, BlockType block_type)
{
   assert(block_type == BlockType::A_MAT);
   SparseMatrix* mat = dynamic_cast<SparseMatrix*>(getSystemMatrix(system).Amat.get());

   assert(mat);
   assert(mat->hasDynamicStorage());

   mat->append_empty_rows(1);
}

/** Removes row from the matrix block specified by block. */
void PresolveData::removeRowFromBlock(const ROW_INDEX& row, const BLOCK_INDEX& block) {
   assert(!nodeIsDummy(block.node()));
   assert(!nodeIsDummy(row.node()));

   SparseMatrix* mat = getSparseGenMatrix(block);
   int row_index = row.index();

   assert(mat);
   assert(mat->hasDynamicStorage());
   assert(0 <= row_index && row_index < mat->n_rows());

   const SparseStorageDynamic& mat_storage = mat->getStorageDynamic();

   /* update non-zero counters and tell postsolver which rows/cols changed */
   const int row_start = mat_storage.getRowPtr(row_index).start;
   const int row_end = mat_storage.getRowPtr(row_index).end;
   const int col_node = block.block_type() == BlockType::A_MAT ? -1 : block.node();
   const bool at_root = (block.node() == -1);
   reduceNnzCounterRowBy(row, row_end - row_start, at_root);

   /* Update the non-zero counters and notify the postsolver about the changes. */
   for (int k = row_start; k < row_end; k++) {
      const int col_idx = mat_storage.getJcolM(k);

      const COL_INDEX col_modified(col_node, col_idx);
      if (postsolver) {
         postsolver->notifyColModified(col_modified);
         postsolver->notifyRowModified(row);
      }
      reduceNnzCounterColumnBy(col_modified, 1, at_root);
   }

   /* Acutally remove the row form the block. */
   mat->removeRow(row.index());
}

bool PresolveData::verifyActivities() const {
   assert(!outdated_activities && linking_rows_need_act_computation == 0);

   bool activities_correct = true;

   std::unique_ptr<DistributedVector<double>> actmax_eq_part_new(dynamic_cast<DistributedVector<double>*>(actmax_eq_part->clone()));
   std::unique_ptr<DistributedVector<double>> actmin_eq_part_new(dynamic_cast<DistributedVector<double>*>(actmin_eq_part->clone()));

   std::unique_ptr<DistributedVector<int>> actmax_eq_ubndd_new(dynamic_cast<DistributedVector<int>*>(actmax_eq_ubndd->clone()));
   std::unique_ptr<DistributedVector<int>> actmin_eq_ubndd_new(dynamic_cast<DistributedVector<int>*>(actmin_eq_ubndd->clone()));

   std::unique_ptr<DistributedVector<double>> actmax_ineq_part_new(dynamic_cast<DistributedVector<double>*>(actmax_ineq_part->clone()));
   std::unique_ptr<DistributedVector<double>> actmin_ineq_part_new(dynamic_cast<DistributedVector<double>*>(actmin_ineq_part->clone()));

   std::unique_ptr<DistributedVector<int>> actmax_ineq_ubndd_new(dynamic_cast<DistributedVector<int>*>(actmax_ineq_ubndd->clone()));
   std::unique_ptr<DistributedVector<int>> actmin_ineq_ubndd_new(dynamic_cast<DistributedVector<int>*>(actmin_ineq_ubndd->clone()));

   actmax_eq_part_new->setToZero();
   actmin_eq_part_new->setToZero();

   actmax_eq_ubndd_new->setToZero();
   actmin_eq_ubndd_new->setToZero();

   actmax_ineq_part_new->setToZero();
   actmin_ineq_part_new->setToZero();

   actmax_ineq_ubndd_new->setToZero();
   actmin_ineq_ubndd_new->setToZero();

   recomputeActivities(false, *actmax_eq_part_new, *actmin_eq_part_new, *actmax_eq_ubndd_new, *actmin_eq_ubndd_new, *actmax_ineq_part_new,
         *actmin_ineq_part_new, *actmax_ineq_ubndd_new, *actmin_ineq_ubndd_new);

   const int tracked_rank = 0;
   if (!actmax_eq_part_new->componentEqual(*actmax_eq_part, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmax_eq_part not correct\n";
      activities_correct = false;
   }

   if (!actmin_eq_part_new->componentEqual(*actmin_eq_part, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmin_eq_part not correct\n";
      activities_correct = false;
   }

   if (!actmax_eq_ubndd_new->componentEqual(*actmax_eq_ubndd, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmax_eq_ubndd not correct\n";
      activities_correct = false;
   }

   if (!actmin_eq_ubndd_new->componentEqual(*actmin_eq_ubndd, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmin_eq_ubndd not correct\n";
      activities_correct = false;
   }

   if (!actmax_ineq_part_new->componentEqual(*actmax_ineq_part, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmax_ineq_part not correct\n";
      activities_correct = false;
   }

   if (!actmin_ineq_part_new->componentEqual(*actmin_ineq_part, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmin_ineq_part not correct\n";
      activities_correct = false;
   }

   if (!actmax_ineq_ubndd_new->componentEqual(*actmax_ineq_ubndd, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmax_ineq_ubndd not correct\n";
      activities_correct = false;
   }

   if (!actmin_ineq_ubndd_new->componentEqual(*actmin_ineq_ubndd, feastol)) {
      if (my_rank == tracked_rank)
         std::cout << "on rank " << my_rank << " found actmin_ineq_ubndd not correct\n";
      activities_correct = false;
   }

   return activities_correct;
}


/** Verifies if the nnzCounters are still correct. */
bool PresolveData::verifyNnzcounters() const {
   assert(!outdated_nnzs);

   bool nnzCorrect = true;
   std::unique_ptr<DistributedVector<int> > nnzs_col_new(dynamic_cast<DistributedVector<int>*>(nnzs_col->clone_full()));
   std::unique_ptr<DistributedVector<int> > nnzs_row_A_new(dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone_full()));
   std::unique_ptr<DistributedVector<int> > nnzs_row_C_new(dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone_full()));

   nnzs_col_new->setToZero();
   nnzs_row_A_new->setToZero();
   nnzs_row_C_new->setToZero();

   initNnzCounter(*nnzs_row_A_new, *nnzs_row_C_new, *nnzs_col_new);

   // linking variables:
   auto* nColOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_col_new->first.get());
   auto* nColUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_col->first.get());
   assert(nColUpdatedSimple->length() == nColOrigSimple->length());
   for (int i = 0; i < nColUpdatedSimple->length(); i++) {
      if ((*nColUpdatedSimple)[i] != (*nColOrigSimple)[i]) {
         std::cout << "Nnz Counter linking column " << i << " not correct: " << (*nColUpdatedSimple)[i] << " vs. " << (*nColOrigSimple)[i] << "\n";
         nnzCorrect = false;
         break;
      }
   }
   // non linking variables:
   for (int it = 0; it < nChildren; it++) {
      if (nodeIsDummy(it))
         continue;

      nColOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_col_new->children[it]->first.get());
      nColUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_col->children[it]->first.get());
      assert(nColOrigSimple);
      assert(nColUpdatedSimple);
      assert(nColUpdatedSimple->length() == nColOrigSimple->length());
      for (int i = 0; i < nColUpdatedSimple->length(); i++) {
         if ((*nColUpdatedSimple)[i] != (*nColOrigSimple)[i]) {
            std::cout << "Nnz Counter non-linking column " << i << " of child " << it << " not correct: " << (*nColUpdatedSimple)[i] << " vs. "
                      << (*nColOrigSimple)[i] << "\n";
            nnzCorrect = false;
            break;
         }
      }
   }

   // rows A:
   auto* nRowAOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_A_new->first.get());
   auto* nRowAUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_A->first.get());
   assert(nRowAUpdatedSimple->length() == nRowAOrigSimple->length());
   for (int i = 0; i < nRowAUpdatedSimple->length(); i++) {

      if ((*nRowAUpdatedSimple)[i] != (*nRowAOrigSimple)[i]) {
         std::cout << "Nnz Counter root A row " << i << " not correct: " << (*nRowAUpdatedSimple)[i] << " vs. " << (*nRowAOrigSimple)[i] << "\n";
         nnzCorrect = false;
         break;
      }
   }
   // child rows:
   for (int it = 0; it < nChildren; it++) {
      if (nodeIsDummy(it))
         continue;

      nRowAOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_A_new->children[it]->first.get());
      nRowAUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_A->children[it]->first.get());
      assert(nRowAUpdatedSimple->length() == nRowAOrigSimple->length());
      for (int i = 0; i < nRowAUpdatedSimple->length(); i++) {
         if ((*nRowAUpdatedSimple)[i] != (*nRowAOrigSimple)[i]) {
            std::cout << "Nnz Counter non-linking A row " << i << " of child " << it << " not correct: " << (*nRowAUpdatedSimple)[i] << " vs. "
                      << (*nRowAOrigSimple)[i] << "\n";
            nnzCorrect = false;
            break;
         }
      }
   }
   if (nnzs_row_A_new->last) // linking rows:
   {
      nRowAOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_A_new->last.get());
      nRowAUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_A->last.get());
      assert(nRowAUpdatedSimple->length() == nRowAOrigSimple->length());
      for (int i = 0; i < nRowAUpdatedSimple->length(); i++) {
         if ((*nRowAUpdatedSimple)[i] != (*nRowAOrigSimple)[i]) {
            std::cout << "Nnz Counter linking row of A " << i << " not correct: " << (*nRowAUpdatedSimple)[i] << " vs. " << (*nRowAOrigSimple)[i]
                      << "\n";
            nnzCorrect = false;
            break;
         }
      }
   }
   // rows C:
   auto* nRowCOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_C_new->first.get());
   auto* nRowCUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_C->first.get());
   assert(nRowCUpdatedSimple->length() == nRowCOrigSimple->length());
   for (int i = 0; i < nRowCUpdatedSimple->length(); i++) {
      if ((*nRowCUpdatedSimple)[i] != (*nRowCOrigSimple)[i]) {
         std::cout << "Nnz Counter root C row " << i << " not correct: " << (*nRowCUpdatedSimple)[i] << " vs. " << (*nRowCOrigSimple)[i] << "\n";
         nnzCorrect = false;
         break;
      }
   }
   // child rows:
   for (int it = 0; it < nChildren; it++) {
      if (nodeIsDummy(it))
         continue;

      nRowCOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_C_new->children[it]->first.get());
      nRowCUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_C->children[it]->first.get());
      assert(nRowCUpdatedSimple->length() == nRowCOrigSimple->length());
      for (int i = 0; i < nRowCUpdatedSimple->length(); i++) {
         if ((*nRowCUpdatedSimple)[i] != (*nRowCOrigSimple)[i]) {
            std::cout << "Nnz Counter non-linking C row " << i << " of child " << it << " not correct: " << (*nRowCUpdatedSimple)[i] << " vs. "
                      << (*nRowCOrigSimple)[i] << "\n";
            nnzCorrect = false;
            break;
         }
      }
   }
   if (nnzs_row_C_new->last) // linking rows:
   {
      nRowCOrigSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_C_new->last.get());
      nRowCUpdatedSimple = dynamic_cast<DenseVector<int>*>(nnzs_row_C->last.get());
      assert(nRowCUpdatedSimple->length() == nRowCOrigSimple->length());
      for (int i = 0; i < nRowCUpdatedSimple->length(); i++) {
         if ((*nRowCUpdatedSimple)[i] != (*nRowCOrigSimple)[i]) {
            std::cout << "Nnz Counter linking row of C " << i << " not correct: " << (*nRowCUpdatedSimple)[i] << " vs. " << (*nRowCOrigSimple)[i]
                      << "\n";
            nnzCorrect = false;
            break;
         }
      }
   }
   return nnzCorrect;
}

bool PresolveData::nodeIsDummy(int node) const {
   assert(-1 <= node && node < nChildren);

   if (node == -1)
      return false;

   assert(getSystemMatrix(SystemType::EQUALITY_SYSTEM).children[node]->is_a(kStochGenDummyMatrix) ==
          getSystemMatrix(SystemType::INEQUALITY_SYSTEM).children[node]->is_a(kStochGenDummyMatrix));

   DistributedMatrix& matrix = getSystemMatrix(SystemType::EQUALITY_SYSTEM);
   // todo : asserts
   if (matrix.children[node]->is_a(kStochGenDummyMatrix)) {
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->primal_upper_bounds)).children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->primal_lower_bounds)).children[node]->isKindOf(kStochDummy));

      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->equality_rhs)).children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->primal_upper_bounds)).children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->primal_lower_bounds)).children[node]->isKindOf(kStochDummy));
      assert(nnzs_row_A->children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->inequality_upper_bounds)).children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->inequality_lower_bounds)).children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->inequality_upper_bound_indicators)).children[node]->isKindOf(kStochDummy));
      assert(dynamic_cast<DistributedVector<double>&>(*(presProb->inequality_lower_bound_indicators)).children[node]->isKindOf(kStochDummy));
      assert(nnzs_row_C->children[node]->isKindOf(kStochDummy));

      return true;
   }

   return false;
}

bool PresolveData::hasLinking(SystemType system_type) const {

   if (system_type == SystemType::EQUALITY_SYSTEM)
      return nnzs_row_A->last && nnzs_row_A->last->length() > 0;
   else
      return nnzs_row_C->last && nnzs_row_C->last->length() > 0;
}

/** adjusts unbounded counters of row as well as activity (if applicable)
 *  assumes col has been fixed to coeff
 */ // todo refactor
void PresolveData::adjustRowActivityFromDeletion(const ROW_INDEX& row, const COL_INDEX& col, double coeff) {
   assert(!row.is_empty());
   assert(!col.is_empty());

   assert(!PIPSisZero(coeff));
   assert(!nodeIsDummy(row.node()));
   assert(!nodeIsDummy(col.node()));

   const bool local_linking_row = (row.is_linking_row() && !col.is_linking_col());

   /* get upper and lower bound on variable */
   const auto [xlow, xupp] = get_bounds(col);

   /* get unbounded counters */
   int* actmax_ubndd = row.is_equality() ? &getSimpleVecFromRowStochVec(*actmax_eq_ubndd, row) : &getSimpleVecFromRowStochVec(*actmax_ineq_ubndd, row);
   int* actmin_ubndd = row.is_equality() ? &getSimpleVecFromRowStochVec(*actmin_eq_ubndd, row) : &getSimpleVecFromRowStochVec(*actmin_ineq_ubndd, row);

   /* sum of reduction and counters */
   int actmax_ubndd_val = *actmax_ubndd;
   int actmin_ubndd_val = *actmin_ubndd;

   if (local_linking_row) {
      actmax_ubndd = row.is_equality() ? &(*actmax_eq_ubndd_chgs)[row.index()] : &(*actmax_ineq_ubndd_chgs)[row.index()];
      actmin_ubndd = row.is_equality() ? &(*actmin_eq_ubndd_chgs)[row.index()] : &(*actmin_ineq_ubndd_chgs)[row.index()];

      actmax_ubndd_val += *actmax_ubndd;
      actmin_ubndd_val += *actmin_ubndd;
   }

   assert(0 <= actmax_ubndd_val);
   assert(0 <= actmin_ubndd_val);

   /* get partial activities */
   double* actmax_part = row.is_equality() ? &getSimpleVecFromRowStochVec(*actmax_eq_part, row) : &getSimpleVecFromRowStochVec(*actmax_ineq_part, row);
   double* actmin_part = row.is_equality() ? &getSimpleVecFromRowStochVec(*actmin_eq_part, row) : &getSimpleVecFromRowStochVec(*actmin_ineq_part, row);

   if (local_linking_row) {
      actmax_part = row.is_equality() ? &(*actmax_eq_chgs)[row.index()] : &(*actmax_ineq_chgs)[row.index()];
      actmin_part = row.is_equality() ? &(*actmin_eq_chgs)[row.index()] : &(*actmin_ineq_chgs)[row.index()];
   }

   assert(actmin_part);
   assert(actmax_part);
   assert(actmin_ubndd);
   assert(actmax_ubndd);

   /* depending on the sign of coeff add / substract lbx * coeff/ ubx * coeff from actmin and actmax */
   if (PIPSisLT(0.0, coeff)) {
      if (xupp != INF_POS)
         (*actmax_part) -= coeff * xupp;
      else {
         assert(1 <= actmax_ubndd_val);
         --(*actmax_ubndd);
         if (actmax_ubndd_val == 2)
            computeRowMinOrMaxActivity(row, true);
      }

      if (xlow != INF_NEG)
         (*actmin_part) -= coeff * xlow;
      else {
         assert(1 <= actmin_ubndd_val);
         --(*actmin_ubndd);
         if (actmin_ubndd_val == 2)
            computeRowMinOrMaxActivity(row, false);
      }
   }
   else {
      if (xlow != INF_NEG)
         (*actmax_part) -= coeff * xlow;
      else {
         assert(1 <= actmax_ubndd_val);
         --(*actmax_ubndd);
         if (actmax_ubndd_val == 2)
            computeRowMinOrMaxActivity(row, true);
      }

      if (xupp != INF_POS)
         (*actmin_part) -= coeff * xupp;
      else {
         assert(1 <= actmin_ubndd_val);
         --(*actmin_ubndd);
         if (actmin_ubndd_val == 2)
            computeRowMinOrMaxActivity(row, false);
      }
   }

   if (local_linking_row)
      outdated_activities = true;
}

/// computes min or max activity of linking row regardless of unbounded counters
double PresolveData::computeLocalLinkingRowMinOrMaxActivity(const ROW_INDEX& row, bool upper) const {
   assert(!row.is_empty());
   assert(row.is_linking_row());
   double act_part = 0.0;

   for (int node = -1; node < nChildren; ++node) {
      /* Bl0 block is added only if my_rank == 0 */
      if (node == -1 && my_rank != 0)
         continue;

      if (nodeIsDummy(node))
         continue;

      /* get upper, lower bounds */
      const DenseVector<double>& ixlow = getSimpleVecFromColStochVec(*(presProb->primal_lower_bound_indicators), node);
      const DenseVector<double>& xlow = getSimpleVecFromColStochVec(*(presProb->primal_lower_bounds), node);
      const DenseVector<double>& ixupp = getSimpleVecFromColStochVec(*(presProb->primal_upper_bound_indicators), node);
      const DenseVector<double>& xupp = getSimpleVecFromColStochVec(*(presProb->primal_upper_bounds), node);

      /* get matrix */
      const BLOCK_INDEX blmat_block(row.system_type(), BlockType::BL_MAT, node);
      const SparseStorageDynamic& mat = getSparseGenMatrix(blmat_block)->getStorageDynamic();

      for (int j = mat.getRowPtr(row.index()).start; j < mat.getRowPtr(row.index()).end; j++) {
         const int col = mat.getJcolM(j);
         const double entry = mat.getMat(j);

         assert(0 <= col && col < ixlow.length());
         assert(!PIPSisZero(entry));

         if (PIPSisLT(0.0, entry)) {
            if (!upper && !PIPSisZero(ixlow[col]))
               act_part += entry * xlow[col];
            if (upper && !PIPSisZero(ixupp[col]))
               act_part += entry * xupp[col];
         }
         else {
            if (!upper && !PIPSisZero(ixupp[col]))
               act_part += entry * xupp[col];
            if (upper && !PIPSisZero(ixlow[col]))
               act_part += entry * xlow[col];
         }
      }
   }

   return act_part;
}

/// recomputes and updates the activity of a locally available row or increases the recompute counter for linking constraints
/// does not compute activities for linking rows
void PresolveData::computeRowMinOrMaxActivity(const ROW_INDEX& row, bool upper) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   if (track_row && tracked_row == row) {
      if (row.is_linking_row())
         std::cout << "TRACKING_ROW: " << row << " is linking constraint and needs " << (upper ? "upper" : "lower") << " activity recomputation\n";
      else
         std::cout << "TRACKING_ROW: computing " << (upper ? "upper" : "lower") << " activity of " << row << "\n";
   }

   /* single linking rows that have to be computed for the first time */
   if (row.is_linking_row()) {
      ++linking_rows_need_act_computation;
      return;
   }

   /* upper lower bounds linking vars */
   const DenseVector<double>& ixlow_root = getSimpleVecFromColStochVec(*(presProb->primal_lower_bound_indicators), -1);
   const DenseVector<double>& xlow_root = getSimpleVecFromColStochVec(*(presProb->primal_lower_bounds), -1);
   const DenseVector<double>& ixupp_root = getSimpleVecFromColStochVec(*(presProb->primal_upper_bound_indicators), -1);
   const DenseVector<double>& xupp_root = getSimpleVecFromColStochVec(*(presProb->primal_upper_bounds), -1);

   /* get upper, lower bounds */
   const DenseVector<double>& ixlow = getSimpleVecFromColStochVec(*(presProb->primal_lower_bound_indicators), row.node());
   const DenseVector<double>& xlow = getSimpleVecFromColStochVec(*(presProb->primal_lower_bounds), row.node());
   const DenseVector<double>& ixupp = getSimpleVecFromColStochVec(*(presProb->primal_upper_bound_indicators), row.node());
   const DenseVector<double>& xupp = getSimpleVecFromColStochVec(*(presProb->primal_upper_bounds), row.node());

   /* get matrix */
   BLOCK_INDEX Bmat_block(row.system_type(), BlockType::B_MAT, row.node());
   const SparseStorageDynamic& Bmat = getSparseGenMatrix(Bmat_block)->getStorageDynamic();

   /* get activity vector */
   DenseVector<double>* act_vec;
   if (row.is_equality()) {
      act_vec = (!upper) ? &getSimpleVecFromRowStochVec(*actmin_eq_part, row.node(), row.is_linking_row()) : &getSimpleVecFromRowStochVec(
            *actmax_eq_part, row.node(), row.is_linking_row());
   }
   else {
      act_vec = (!upper) ? &getSimpleVecFromRowStochVec(*actmin_ineq_part, row.node(), row.is_linking_row()) : &getSimpleVecFromRowStochVec(
            *actmax_ineq_part, row.node(), row.is_linking_row());
   }

   double& act_part = (*act_vec)[row.index()];
   act_part = 0;

   /* Bmat */
   for (int j = Bmat.getRowPtr(row.index()).start; j < Bmat.getRowPtr(row.index()).end; j++) {
      const int col = Bmat.getJcolM(j);
      const double entry = Bmat.getMat(j);

      assert(0 <= col && col < ixlow.length());
      assert(!PIPSisZero(entry));

      if (PIPSisLT(0.0, entry)) {
         if (!upper && !PIPSisZero(ixlow[col]))
            act_part += entry * xlow[col];
         if (upper && !PIPSisZero(ixupp[col]))
            act_part += entry * xupp[col];
      }
      else {
         if (!upper && !PIPSisZero(ixupp[col]))
            act_part += entry * xupp[col];
         if (upper && !PIPSisZero(ixlow[col]))
            act_part += entry * xlow[col];
      }
   }

   /* Amat */
   if (row.node() != -1) {
      BLOCK_INDEX Amat_block(row.system_type(), BlockType::A_MAT, row.node());
      const SparseStorageDynamic& Amat = getSparseGenMatrix(Amat_block)->getStorageDynamic();
      for (int j = Amat.getRowPtr(row.index()).start; j < Amat.getRowPtr(row.index()).end; j++) {
         const int col = Amat.getJcolM(j);
         const double entry = Amat.getMat(j);

         assert(0 <= col && col < ixlow_root.length());
         assert(!PIPSisZero(entry));

         if (PIPSisLT(0.0, entry)) {
            if (!upper && !PIPSisZero(ixlow_root[col]))
               act_part += entry * xlow_root[col];
            if (upper && !PIPSisZero(ixupp_root[col]))
               act_part += entry * xupp_root[col];
         }
         else {
            if (!upper && !PIPSisZero(ixupp_root[col]))
               act_part += entry * xupp_root[col];
            if (upper && !PIPSisZero(ixlow_root[col]))
               act_part += entry * xlow_root[col];
         }
      }
   }

   if (track_row && tracked_row == row)
      std::cout << "TRACKING_ROW: new " << (upper ? "upper" : "lower") << " activity is " << act_part << "\n";
}

/** goes through given column and adjusts activities by a_ij * (old_ubx - ubx)
 *  If the variable previously was unbounded in upper/lower direction unbounded_counters
 *  get adjusted and the row activity is computed for the first time if necessary
 */
void PresolveData::updateRowActivities(const COL_INDEX& col, double xlow_new, double xupp_new, double xlow_old, double xupp_old) {
   assert(col.is_node_valid(nChildren));
   assert(xlow_new != INF_NEG || xupp_new != INF_POS);

   if (track_col && tracked_col == col) {
      std::cout << "TRACKING_COLUMN: " << col << " gets it's activities updated\n";
      std::cout << "\t bounds changed from [" << xlow_old << ", " << xupp_old << "] to [" << std::max(xlow_new, xlow_old) << ", "
                << std::min(xupp_old, xupp_new) << "]\n";
   }

   /* if node == -1 go through all linking var blocks of both systems */
   if (col.is_linking_col()) {
      if (track_col && tracked_col == col)
         std::cout << "TRACKING_COLUMN: the column is linking (root node)\n";
      /* B0 and D0 block */
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1), col, xlow_new, xupp_new, xlow_old, xupp_old);
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1), col, xlow_new, xupp_new, xlow_old, xupp_old);

      /* Bl0 and Dl0 */
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1), col, xlow_new, xupp_new, xlow_old, xupp_old);
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1), col, xlow_new, xupp_new, xlow_old, xupp_old);

      for (int child = 0; child < nChildren; ++child) {
         if (!nodeIsDummy(child)) {
            /* Ai and Ci */
            updateRowActivitiesBlock(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, child), col, xlow_new, xupp_new, xlow_old, xupp_old);
            updateRowActivitiesBlock(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, child), col, xlow_new, xupp_new, xlow_old, xupp_old);
         }
      }
   }
   else {
      if (track_col && tracked_col == col)
         std::cout << "TRACKING_COLUMN: the column is non-linking (non-root)\n";
      /* Bmat, Blmat */
      /* Bmat */
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col, xlow_new, xupp_new, xlow_old, xupp_old);

      /* Blmat */
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), col, xlow_new, xupp_new, xlow_old, xupp_old);

      /* Dmat Dlmat */

      /* Dmat */
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col, xlow_new, xupp_new, xlow_old, xupp_old);

      /* Dlmat */
      updateRowActivitiesBlock(BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), col, xlow_new, xupp_new, xlow_old, xupp_old);
   }
}


void PresolveData::updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double xlow_new, double xupp_new, double xlow_old, double xupp_old) {
   assert(block.is_node_valid(nChildren));

   if (xlow_new != INF_NEG && PIPSisLT(xlow_old, xlow_new))
      updateRowActivitiesBlock(block, col, xlow_new, xlow_old, false);
   if (xupp_new != INF_POS && PIPSisLT(xupp_new, xupp_old))
      updateRowActivitiesBlock(block, col, xupp_new, xupp_old, true);
}


void PresolveData::updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double bound, double old_bound, bool upper) {
   assert(block.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   /* dummies do not adjust anything */
   if (nodeIsDummy(block.node()))
      return;

   /* we do not have to adjust activities if no new bound was found */
   if (bound == INF_NEG || bound == INF_POS)
      return;

   /* no changes if a worse bound has been found */
   if ((upper && !PIPSisLT(bound, old_bound)) || (!upper && PIPSisLT(bound, old_bound)))
      return;

   const SparseStorageDynamic& mat_transp = getSparseGenMatrix(block)->getStorageDynamicTransposed();
   const bool is_equality = (block.system_type() == SystemType::EQUALITY_SYSTEM);
   const bool is_linking_row = (block.block_type() == BlockType::BL_MAT);

   assert(col.index() < mat_transp.n_rows());

   DenseVector<int>& actmax_ubndd = is_equality ? getSimpleVecFromRowStochVec(*actmax_eq_ubndd, block.node(), is_linking_row)
                                                   : getSimpleVecFromRowStochVec(*actmax_ineq_ubndd, block.node(), is_linking_row);
   DenseVector<int>& actmin_ubndd = is_equality ? getSimpleVecFromRowStochVec(*actmin_eq_ubndd, block.node(), is_linking_row)
                                                   : getSimpleVecFromRowStochVec(*actmin_ineq_ubndd, block.node(), is_linking_row);
   DenseVector<double>& actmax_part = is_equality ? getSimpleVecFromRowStochVec(*actmax_eq_part, block.node(), is_linking_row)
                                                     : getSimpleVecFromRowStochVec(*actmax_ineq_part, block.node(), is_linking_row);
   DenseVector<double>& actmin_part = is_equality ? getSimpleVecFromRowStochVec(*actmin_eq_part, block.node(), is_linking_row)
                                                     : getSimpleVecFromRowStochVec(*actmin_ineq_part, block.node(), is_linking_row);

   /* we always set these variables but only use them in case an actual linking row gets it's activities updated */
   DenseVector<int>& actmax_ubndd_chgs = is_equality ? *actmax_eq_ubndd_chgs : *actmax_ineq_ubndd_chgs;
   DenseVector<int>& actmin_ubndd_chgs = is_equality ? *actmin_eq_ubndd_chgs : *actmin_ineq_ubndd_chgs;
   DenseVector<double>& actmax_part_chgs = is_equality ? *actmax_eq_chgs : *actmax_ineq_chgs;
   DenseVector<double>& actmin_part_chgs = is_equality ? *actmin_eq_chgs : *actmin_ineq_chgs;

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: updating activities of " << col << " in " << block << " with new " << (upper ? "upper" : "lower") << " bound "
                << bound << " from " << old_bound << "\n";

   for (int j = mat_transp.getRowPtr(col.index()).start; j < mat_transp.getRowPtr(col.index()).end; ++j) {
      const int row_index = mat_transp.getJcolM(j);
      const int row_node = (block.block_type() == BlockType::BL_MAT) ? -1 : block.node();
      const ROW_INDEX row_INDEX(block.system_type(), row_node, row_index, is_linking_row);
      const double entry = mat_transp.getMat(j);

      assert(!PIPSisZero(entry));

      /* get affected partial activity and act_ubndd */
      bool switch_upperlower = upper;
      if (PIPSisLT(entry, 0.0))
         switch_upperlower = !upper;

      DenseVector<double>& act_part = (switch_upperlower) ? actmax_part : actmin_part;
      DenseVector<double>& act_part_chgs = (switch_upperlower) ? actmax_part_chgs : actmin_part_chgs;
      DenseVector<int>& act_ubndd = (switch_upperlower) ? actmax_ubndd : actmin_ubndd;
      DenseVector<int>& act_ubndd_chgs = (switch_upperlower) ? actmax_ubndd_chgs : actmin_ubndd_chgs;

      if (track_row && tracked_row == row_INDEX) {
         std::cout << "TRACKING_ROW: activities of " << row_INDEX << " are getting updated. Current state:\n";
         if (row_INDEX.is_linking_row()) {
            std::cout << "\twas linking row with " << (switch_upperlower ? "upper" : "lower") << " activity " << act_part[row_index] << " + "
                      << act_part_chgs[row_index] << "(changes) and " << (switch_upperlower ? "upper" : "lower") << " unbounded counters "
                      << act_ubndd[row_index] << " + " << act_ubndd_chgs[row_index] << "(changes)\n";
         }
         else {
            std::cout << "\twas non-linking row with " << (switch_upperlower ? "upper" : "lower") << " activity " << act_part[row_index] << " and "
                      << (switch_upperlower ? "upper" : "lower") << " unbounded counters " << act_ubndd[row_index] << "\n";
         }
      }

      /* if the old bound was not set we have to modify the unbounded counters */
      if (old_bound == INF_NEG || old_bound == INF_POS) {
         if (track_row && tracked_row == row_INDEX)
            std::cout << "TRACKING_ROW: ubndd counters are being changed\n";

         /* every process works the root node - even in the linking row case */
         if (!col.is_linking_col() && row_INDEX.is_linking_row()) {
            assert(act_ubndd[row_index] + act_ubndd_chgs[row_index] > 0);
            --act_ubndd_chgs[row_index];
            outdated_activities = true;
         }
         else {
            if (row_INDEX.is_linking_row())
               assert(act_ubndd[row_index] + act_ubndd_chgs[row_index] > 0);
            else
               assert(act_ubndd[row_index] > 0);

            --act_ubndd[row_index];
         }

         /* from now on activity of row has to be computed */
         if ((row_INDEX.is_linking_row() && (act_ubndd[row_index] + act_ubndd_chgs[row_index] == 1)) ||
             (act_ubndd[row_index] == 1 && !row_INDEX.is_linking_row())) {

            if (track_row && tracked_row == row_INDEX) {
               if (row_INDEX.is_linking_row())
                  std::cout << "TRACKING_ROW: " << (switch_upperlower ? "upper" : "lower") << " now needs act computation\n";
               else
                  std::cout << "TRACKING_ROW: first time computation of " << (switch_upperlower ? "upper" : "lower") << " activity\n";
            }

            if (row_INDEX.is_linking_row())
               ++linking_rows_need_act_computation;
            else
               computeRowMinOrMaxActivity(row_INDEX, switch_upperlower);

         }
         else if ((row_INDEX.is_linking_row() && act_ubndd[row_index] + act_ubndd_chgs[row_index] == 0) ||
                  (!row_INDEX.is_linking_row() && act_ubndd[row_index] == 0)) {
            if (track_row && tracked_row == row_INDEX)
               std::cout << "TRACKING_ROW: adjusting activities\n";

            if (!col.is_linking_col() && row_INDEX.is_linking_row()) {
               outdated_activities = true;
               act_part_chgs[row_index] += bound * entry;
            }
            else
               act_part[row_index] += bound * entry;
         }
      }
      else {
         assert(old_bound != INF_NEG && old_bound != INF_POS);

         if (track_row && tracked_row == row_INDEX)
            std::cout << "TRACKING_ROW: " << " no changes in ubndd counters - only adjust activities\n";

         /* better bound was found */
         if ((row_INDEX.is_linking_row() && act_ubndd[row_index] + act_ubndd_chgs[row_index] <= 1) ||
             (!row_INDEX.is_linking_row() && act_ubndd[row_index] <= 1)) {

            if (!col.is_linking_col() && row_INDEX.is_linking_row()) {
               outdated_activities = true;
               act_part_chgs[row_index] += (bound - old_bound) * entry;
            }
            else
               act_part[row_index] += (bound - old_bound) * entry;
         }
      }

      if (track_row && tracked_row == row_INDEX) {
         std::cout << "TRACKING_ROW: activities of tracked row have been updated:\n";
         if (row_INDEX.is_linking_row()) {
            std::cout << "\tnow linking row with " << (switch_upperlower ? "upper" : "lower") << " activity " << act_part[row_index] << " + "
                      << act_part_chgs[row_index] << "(changes) and " << (switch_upperlower ? "upper" : "lower") << " unbounded counters "
                      << act_ubndd[row_index] << " + " << act_ubndd_chgs[row_index] << "(changes)\n";
         }
         else {
            std::cout << "\tnow non-linking row with " << (switch_upperlower ? "upper" : "lower") << " activity " << act_part[row_index] << " and "
                      << (switch_upperlower ? "upper" : "lower") << " unbounded counters " << act_ubndd[row_index] << "\n";
         }
      }
   }
}

/// returns known activity and unbounded counters for specified row
/// +/- infinity if there are two or more unbouded entries in a row
void PresolveData::getRowActivities(const ROW_INDEX& row, double& max_act, double& min_act, int& max_ubndd, int& min_ubndd) const {
   assert(!row.is_empty());

   assert(!nodeIsDummy(row.node()));

   max_ubndd = row.is_equality() ? getSimpleVecFromRowStochVec(*actmax_eq_ubndd, row) : getSimpleVecFromRowStochVec(*actmax_ineq_ubndd, row);
   min_ubndd = row.is_equality() ? getSimpleVecFromRowStochVec(*actmin_eq_ubndd, row) : getSimpleVecFromRowStochVec(*actmin_ineq_ubndd, row);

   if (row.is_linking_row()) {
      max_ubndd += row.is_equality() ? (*actmax_eq_ubndd_chgs)[row.index()] : (*actmax_ineq_ubndd_chgs)[row.index()];
      min_ubndd += row.is_equality() ? (*actmin_eq_ubndd_chgs)[row.index()] : (*actmin_ineq_ubndd_chgs)[row.index()];
   }

   max_act = row.is_equality() ? getSimpleVecFromRowStochVec(*actmax_eq_part, row) : getSimpleVecFromRowStochVec(*actmax_ineq_part, row);
   min_act = row.is_equality() ? getSimpleVecFromRowStochVec(*actmin_eq_part, row) : getSimpleVecFromRowStochVec(*actmin_ineq_part, row);

   if (row.is_linking_row()) {
      max_act += row.is_equality() ? (*actmax_eq_chgs)[row.index()] : (*actmax_ineq_chgs)[row.index()];
      min_act += row.is_equality() ? (*actmin_eq_chgs)[row.index()] : (*actmin_ineq_chgs)[row.index()];
   }

   if (max_ubndd >= 2)
      assert(max_act == INF_POS);
   else {
      if (!row.is_linking_row()) {
         assert(max_act < INF_POS);
      }
   }

   if (min_ubndd >= 2)
      assert(min_act == INF_NEG);
   else {
      if (!row.is_linking_row()) {
         assert(INF_NEG < min_act);
      }
   }
}

/** Returns {lhs, rhs} the lower and upper bound of any row. Returns lhs == rhs for equality rows.
 * @note adds the current bound_chgs buffers to the returned bounds.
 * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
 */
std::pair<double,double> PresolveData::get_bounds(const ROW_INDEX& row) const {
   assert(!row.is_empty());

   double lhs, rhs;

   if (row.is_equality()) {
      rhs = presol_get_eq_rhs(row);

      if (row.is_linking_row() && outdated_lhsrhs) {
         rhs += (*bound_chgs_A)[row.index()];
      }

      lhs = rhs;
      assert(std::fabs(rhs) != INF_POS);
   }
   else {
      rhs = presol_get_ineq_rhs(row);
      lhs = presol_get_ineq_lhs(row);

      if (row.is_linking_row() && outdated_lhsrhs) {
         rhs += (*bound_chgs_C)[row.index()];
         lhs += (*bound_chgs_C)[row.index()];
      }

#ifndef NDEBUG
      assert(lhs != INF_NEG || rhs != INF_POS);

      if (PIPSisZero(presol_get_ineq_lhs_ind(row)))
         assert(lhs == INF_NEG);
      else
         assert(std::fabs(lhs) != INF_POS);

      if (PIPSisZero(presol_get_ineq_rhs_ind(row)))
         assert(rhs == INF_POS);
      else
         assert(std::fabs(rhs) != INF_POS);
#endif
   }

   return std::make_pair(lhs, rhs);
}

/** Returns the lower/upper bound indicators for any row. Returns {1,1} for equality rows.
 * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
 */
std::pair<int, int> PresolveData::row_get_bound_indicators(const ROW_INDEX& row) const {
   assert(!row.is_empty());

   if (row.is_equality())
      return std::make_pair(1,1);
   else
      return std::make_pair(presol_get_ineq_lhs_ind(row), presol_get_ineq_rhs_ind(row));
}

void PresolveData::setRowBounds(const ROW_INDEX& row, double clow, double cupp) {
   assert(!row.is_empty());
   assert(PIPSisLE(clow, cupp));
   assert(clow != INF_NEG || cupp != INF_POS);

   if (row.is_equality()) {
      assert(clow == cupp);
      if (row.is_linking_row()) {
         const int row_index = row.index();
         const double old_clow = presol_get_eq_rhs(row);
         double& clow_chgs = (*bound_chgs_A)[row_index];

         clow_chgs = clow - old_clow;

         outdated_lhsrhs = true;
         assert(PIPSisEQ(presol_get_eq_rhs(row) + clow_chgs, clow));
      }
      else
         presol_get_eq_rhs(row) = clow;
   }
   else {
      if (row.is_linking_row()) {
         const int row_index = row.index();
         // TODO : this needs tow arrays for synchronization if it is supposed to work..
         if (clow != INF_NEG) {
            const double old_clow = presol_get_ineq_lhs(row);
            double& clow_chgs = (*bound_chgs_C)[row_index];

            if (old_clow == INF_NEG) {
               presol_has_ineq_lhs(row) = 1.0;
               clow_chgs = clow;
            }
            else
               clow_chgs = clow - old_clow;

            outdated_lhsrhs = true;
         }

         if (cupp != INF_POS) {
            const double old_cupp = presol_get_ineq_rhs(row);
            double& cupp_chgs = (*bound_chgs_C)[row_index];

            if (old_cupp == INF_NEG) {
               presol_has_ineq_rhs(row) = 1.0;
               cupp_chgs = cupp;
            }
            else
               cupp_chgs = cupp - old_cupp;

            outdated_lhsrhs = true;
         }

         assert_if_then_else (presol_get_ineq_lhs(row) != INF_NEG, PIPSisEQ(presol_get_ineq_lhs(row) + (*bound_chgs_C)[row_index], clow),
            PIPSisEQ((*bound_chgs_C)[row_index], clow));

         assert_if_then_else (presol_get_ineq_rhs(row) != INF_POS, PIPSisEQ(presol_get_ineq_lhs(row) + (*bound_chgs_C)[row_index], clow),
            PIPSisEQ((*bound_chgs_C)[row_index], cupp));
      }
      else {
         if (clow != INF_NEG) {
            presol_has_ineq_lhs(row) = 1.0;
            presol_get_ineq_lhs(row) = clow;
         }

         if (cupp != INF_POS) {
            presol_has_ineq_rhs(row) = 1.0;
            presol_get_ineq_rhs(row) = cupp;
         }
      }
   }
}

/** Returns {lb, ub} for given column. */
std::pair<double,double> PresolveData::get_bounds(const COL_INDEX& col) const {
   assert(!col.is_empty());

   const double lb = presol_get_column_lb(col);
   const double ub = presol_get_column_ub(col);

   assert_iff(presol_has_column_ub(col), ub != INF_POS);
   assert_iff(presol_has_column_lb(col), lb != INF_NEG);

   return std::make_pair(lb, ub);
}

/** updates the bounds on a variable as well as activities */
bool PresolveData::updateColBounds(const COL_INDEX& col, double xlow, double xupp) {
   assert(xlow != INF_NEG || xupp != INF_POS);
   assert(!col.is_empty());

   const auto [xlow_old, xupp_old] = get_bounds(col);

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: updating column bounds from [" << xlow_old << ", " << xupp_old << "] for " << col << " to ["
                << std::max(xlow, xlow_old) << ", " << std::min(xupp, xupp_old) << "]\n";

   checkBoundsInfeasible(col, xlow, xupp);

   bool updated = false;
   if (xupp < INF_POS && xupp < xupp_old) {
      updated = true;

      presol_get_column_ub(col) = xupp;
      presol_has_column_ub(col) = 1.0;
   }

   if (INF_NEG < xlow && xlow_old < xlow) {
      updated = true;

      presol_get_column_lb(col) = xlow;
      presol_has_column_lb(col) = 1.0;
   }

   if (updated) {
      if (track_col && tracked_col == col) {
         std::cout << "TRACKING_COLUMN: bounds are now [" << xlow << ", " << xupp << "]\n";
         std::cout << "TRACKING_COLUMN: moving on to update activities\n";
      }
      updateRowActivities(col, xlow, xupp, xlow_old, xupp_old);
   }
   else {
      if (track_col && tracked_col == col)
         std::cout << "TRACKING_COLUMN: " << col << " was not updated\n";
   }

#ifndef NDEBUG
   const auto [xlow_new, xupp_new] = get_bounds(col);

   if (xlow != INF_NEG)
      assert(xlow_new != INF_NEG);
   if (xupp != INF_POS)
      assert(xupp_new != INF_POS);
#endif

   if (updated && col.is_linking_col())
      outdated_linking_var_bounds = true;

   return updated;
}


double PresolveData::getRowCoeff(const ROW_INDEX& row, const COL_INDEX& col) const {
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(!nodeIsDummy(col.node()));

   const SparseStorageDynamic& mat = getSparseGenMatrix(row, col)->getStorageDynamic();

   const int row_start = mat.getRowPtr(row.index()).start;
   const int row_end = mat.getRowPtr(row.index()).end;

   assert(row_start != row_end);

   for (int i = row_start; i < row_end; ++i) {
      if (mat.getJcolM(i) == col.index())
         return mat.getMat(i);
   }
   assert(false && "could not find coefficient");
   return 0.0;
}


DistributedMatrix& PresolveData::getSystemMatrix(SystemType system_type) const {
   if (system_type == SystemType::EQUALITY_SYSTEM)
      return dynamic_cast<DistributedMatrix&>(*presProb->equality_jacobian);
   else
   {
      assert(system_type == SystemType::INEQUALITY_SYSTEM);
      return dynamic_cast<DistributedMatrix&>(*presProb->inequality_jacobian);
   }
}

/** Return the SparseMatrix defined by the given block index. */
SparseMatrix* PresolveData::getSparseGenMatrix(const BLOCK_INDEX& block) const {
   assert(block.is_node_valid(nChildren));

   const DistributedMatrix& sMat = getSystemMatrix(block.system_type());
   SparseMatrix* res = getSparseGenMatrixFromStochMat(sMat, block.node(), block.block_type());

   return res;
}

/** Return the SparseMatrix defined by the intersection of row and col. */
SparseMatrix* PresolveData::getSparseGenMatrix(const ROW_INDEX& row, const COL_INDEX& col) const {
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   const int mat_node = row.is_linking_row() ? col.node() : row.node();
   const BLOCK_INDEX block = BLOCK_INDEX::get_block_index_from_row_col(row, col);
   assert(!nodeIsDummy(mat_node));

   const DistributedMatrix& sMat = getSystemMatrix(row.system_type());
   SparseMatrix* res = getSparseGenMatrixFromStochMat(sMat, mat_node, block.block_type());

   return res;
}

/* only prints the part of a linking constraint the current process knows about */
// todo so far only prints linking constraints on MPI proc 1
void PresolveData::writeRowLocalToStreamDense(std::ostream& out, const ROW_INDEX& row) const {
   assert(!row.is_empty());

   const int node = row.node();
   const int row_index = row.index();
   const SystemType system_type = row.system_type();
   const bool linking = row.is_linking_row();

   if (nodeIsDummy(node))
      return;

   if (node == -1 && my_rank != 0)
      return;

   out << "SystemType: " << system_type << "\tnode: " << node << "\tLinkingCons: " << linking << "\trow: " << row_index << "\n";

   if (row.is_equality())
      out << presol_get_eq_rhs(row) << " = ";
   else {
      double lb = presol_get_ineq_lhs(row);
      out << lb << " <= ";
   }

   if (!row.is_linking_row()) {
      if (node != -1) {
         writeMatrixRowToStreamDense(out, *getSparseGenMatrix(BLOCK_INDEX(row.system_type(), BlockType::A_MAT, row.node())), -1, row_index,
               getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, -1), getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, -1),
               getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, -1), getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, -1));
      }

      writeMatrixRowToStreamDense(out, *getSparseGenMatrix(BLOCK_INDEX(row.system_type(), BlockType::B_MAT, row.node())), node, row_index,
            getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, node), getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, node),
            getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, node), getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, node));
   }
   else if (row.is_linking_row()) {
      assert(node == -1);
      for (int child = -1; child < nChildren; ++child) {
         if (!nodeIsDummy(child))
            writeMatrixRowToStreamDense(out, *getSparseGenMatrix(BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, child)), child, row_index,
                  getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, child), getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, child),
                  getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, child), getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, child));
      }
   }

   if (system_type == SystemType::INEQUALITY_SYSTEM) {
      double ub = presol_get_ineq_rhs(row);
      out << " <= " << ub;
   }
   out << "\n";
}

void PresolveData::writeMatrixRowToStreamDense(std::ostream& out, const SparseMatrix& mat, int node, int row, const DenseVector<double>& ixupp,
      const DenseVector<double>& xupp, const DenseVector<double>& ixlow, const DenseVector<double>& xlow) const {
   const SparseStorageDynamic& storage = mat.getStorageDynamic();

   const int start = storage.getRowPtr(row).start;
   const int end = storage.getRowPtr(row).end;

   for (int k = start; k < end; ++k) {
      const double val = storage.getMat(k);
      const int col = storage.getJcolM(k);

      out << " + " << val << " * x_" << node << "_" << col << " € ["
          << (PIPSisZero(ixlow[col]) ? -std::numeric_limits<double>::infinity() : xlow[col]) << ", "
          << (PIPSisZero(ixupp[col]) ? std::numeric_limits<double>::infinity() : xupp[col]) << "]";
   }
}

void PresolveData::printVarBoundStatistics(std::ostream& out) const {
   const auto& xupp = dynamic_cast<const DistributedVector<double>&>(*presProb->primal_upper_bounds);
   const auto& xlow = dynamic_cast<const DistributedVector<double>&>(*presProb->primal_lower_bounds);
   const auto& ixupp = dynamic_cast<const DistributedVector<double>&>(*presProb->primal_upper_bound_indicators);
   const auto& ixlow = dynamic_cast<const DistributedVector<double>&>(*presProb->primal_lower_bound_indicators);

   std::unique_ptr<DistributedVector<double>> xlow_def (dynamic_cast<DistributedVector<double>*>(xlow.clone_full()));
   std::unique_ptr<DistributedVector<double>> xupp_def (dynamic_cast<DistributedVector<double>*>(xupp.clone_full()));

   xlow_def->componentMult(ixlow);
   xupp_def->componentMult(ixupp);

   double nr_bounds_upper = ixupp.dotProductSelf(1.0);
   double nr_bounds_lower = ixlow.dotProductSelf(1.0);

   double xupp_twonorm = xupp_def->two_norm();
   double xupp_infnorm = xupp_def->inf_norm();
   double xupp_onenorm = xupp_def->one_norm();

   double xlow_twonorm = xlow_def->two_norm();
   double xlow_infnorm = xlow_def->inf_norm();
   double xlow_onenorm = xlow_def->one_norm();

   double min_low;
   double max_low;
   double min_upp;
   double max_upp;
   int a;

   xupp_def->min(min_upp, a);
   xupp_def->max(max_upp, a);
   xlow_def->min(min_low, a);
   xlow_def->max(max_low, a);

   if (distributed && my_rank == 0) {
      out << "_____________________________________________________\n";
      out << "____________________Stats__Bounds____________________\n";
      out << "_____________________________________________________\n";

      out << "xlow:\n";
      out << "nr_bounds\t" << nr_bounds_lower << "\n";
      out << "two_norm  \t" << xlow_twonorm << "\n";
      out << "one_norm  \t" << xlow_onenorm << "\n";
      out << "inf_norm  \t" << xlow_infnorm << "\n";
      out << "min      \t" << max_low << "\n";
      out << "max      \t" << max_low << "\n";
      out << "\n";
      out << "xupp:\n";
      out << "nr_bounds\t" << nr_bounds_upper << "\n";
      out << "two_norm  \t" << xupp_twonorm << "\n";
      out << "one_norm  \t" << xupp_onenorm << "\n";
      out << "inf_norm  \t" << xupp_infnorm << "\n";
      out << "min      \t" << min_upp << "\n";
      out << "max      \t" << max_upp << "\n";

      out << "_____________________________________________________\n";
      out << "_____________________________________________________\n";
   }
}

void PresolveData::printRowColStats() const {
   const int nnzs_cols = nnzs_col->one_norm();

#ifndef NDEBUG
   const int nnzs_A = nnzs_row_A->one_norm();
   const int nnzs_C = nnzs_row_C->one_norm();

   assert(nnzs_cols == nnzs_A + nnzs_C);
#endif

   const int cols = nnzs_col->get_nnz();
   const int rows_A = nnzs_row_A->get_nnz();
   const int rows_C = nnzs_row_C->get_nnz();

   if (my_rank == 0) {
      std::cout << "Problem Dimensions:\n";
      std::cout << nnzs_cols << " non-zeros\n";
      std::cout << cols << " cols\t" << rows_A << " rows A\t" << rows_C << " rows C\n";
   }
}

int PresolveData::countEmptyRowsBDmat() {
   int n_empty_eqs_loc{};
   int n_empty_ineqs_loc{};
   int nnz_empyt_eqs{};
   int nnz_empty_ineqs{};

   /* Count empty Bmat rows and Dmat rows. */
   for (int child = 0; child < nChildren; ++child) {
      if (nodeIsDummy(child))
         continue;
      const SparseStorageDynamic& bmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();
      const SparseStorageDynamic& dmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();

      for (int row = 0; row < bmat.n_rows(); ++row) {
         const ROW_INDEX row_INDEX(SystemType::EQUALITY_SYSTEM, child, row, false);
         if (bmat.getRowPtr(row).start == bmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
         {
            nnz_empyt_eqs += get_nnz(row_INDEX);
            ++n_empty_eqs_loc;
         }
      }

      for (int row = 0; row < dmat.n_rows(); ++row) {
         const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, child, row, false);
         if (dmat.getRowPtr(row).start == dmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
         {
            nnz_empty_ineqs += get_nnz(row_INDEX);
            ++n_empty_ineqs_loc;
         }
      }
   }

   int n_empty_eqs = PIPS_MPIgetSum(n_empty_eqs_loc);
   int n_empty_ineqs = PIPS_MPIgetSum(n_empty_ineqs_loc);

   if (n_empty_eqs + n_empty_ineqs == 0)
      return 0;

   /* Initialize storaged for moving the rows to the A0 block. */
   std::vector<double> a_row_val;
   std::vector<double> a_row_rhs;
   std::vector<int> a_row_idx;
   std::vector<int> a_row_ptr;
   std::vector<ROW_INDEX> my_a_rows;

   a_row_val.reserve(nnz_empyt_eqs);
   a_row_rhs.reserve(n_empty_eqs_loc);
   a_row_idx.reserve(nnz_empyt_eqs);
   a_row_ptr.reserve(n_empty_eqs_loc + 1);
   my_a_rows.reserve(n_empty_eqs_loc);

   std::vector<double> c_row_val;
   std::vector<double> c_row_lhs;
   std::vector<double> c_row_rhs;
   std::vector<int> c_row_idx;
   std::vector<int> c_row_ptr;
   std::vector<ROW_INDEX> my_c_rows;

   c_row_val.reserve(nnz_empty_ineqs);
   c_row_lhs.reserve(n_empty_ineqs_loc);
   c_row_rhs.reserve(n_empty_ineqs_loc);
   c_row_idx.reserve(nnz_empty_ineqs);
   c_row_ptr.reserve(n_empty_ineqs_loc + 1);
   my_c_rows.reserve(n_empty_ineqs_loc);

   /* Repeat the above loop and collect the A_i/C_i part of the empty B_i/D_i rows in CSR. Directly delete the rows from this process. */
   a_row_ptr.push_back(0);
   c_row_ptr.push_back(0);

   for (int child = 0; child < nChildren; ++child) {
      if (nodeIsDummy(child))
         continue;
      const SparseStorageDynamic& amat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child, BlockType::A_MAT)->getStorageDynamic();
      const SparseStorageDynamic& bmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();

      for (int row = 0; row < bmat.n_rows(); ++row) {
         const ROW_INDEX row_INDEX(SystemType::EQUALITY_SYSTEM, child, row, false);
         if (bmat.getRowPtr(row).start == bmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
         {
            auto row_ptr = amat.getRowPtr(row);
            const auto* mat = amat.getMat();
            const auto* idx = amat.getJcolM();

            /* Push back A's elements into the buffers. */
            a_row_val.insert(a_row_val.end(), mat + row_ptr.start, mat + row_ptr.end);
            a_row_idx.insert(a_row_idx.end(), idx + row_ptr.start, idx + row_ptr.end);
            a_row_ptr.push_back(a_row_ptr.back() + row_ptr.end - row_ptr.start);

            my_a_rows.push_back(row_INDEX);

            const auto [lhs, rhs] = get_bounds(row_INDEX);
            assert(lhs == rhs);
            a_row_rhs.push_back(rhs);
         }
      }

      const SparseStorageDynamic& cmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child, BlockType::A_MAT)->getStorageDynamic();
      const SparseStorageDynamic& dmat = getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child, BlockType::B_MAT)->getStorageDynamic();

      for (int row = 0; row < dmat.n_rows(); ++row) {
         const ROW_INDEX row_INDEX(SystemType::INEQUALITY_SYSTEM, child, row, false);
         if (dmat.getRowPtr(row).start == dmat.getRowPtr(row).end && get_nnz(row_INDEX) != 0)
         {
            auto row_ptr = cmat.getRowPtr(row);
            const auto* mat = cmat.getMat();
            const auto* idx = cmat.getJcolM();

            /* Push back C's elements into the buffers. */
            c_row_val.insert(c_row_val.end(), mat + row_ptr.start, mat + row_ptr.end);
            c_row_idx.insert(c_row_idx.end(), idx + row_ptr.start, idx + row_ptr.end);
            c_row_ptr.push_back(c_row_ptr.back() + row_ptr.end - row_ptr.start);

            my_c_rows.push_back(row_INDEX);

            const auto [lhs, rhs] = get_bounds(row_INDEX);
            assert(lhs <= rhs);
            c_row_lhs.push_back(lhs);
            c_row_rhs.push_back(rhs);
         }
      }
   }

   /* Allreduce the local vectors. */
   double* a_row_val_gathered;
   double* a_row_rhs_gathered;
   int* a_row_idx_gathered;
   int* a_row_ptr_gathered;
   int n_a_ptr_gathered;
   int a_nnz_gathered;
   int my_a_row_ptr_pos;

   PIPS_MPIallgather(a_row_val.data(), a_row_val.size(), a_nnz_gathered, a_row_val_gathered);
   PIPS_MPIallgather(a_row_rhs.data(), a_row_rhs.size(), n_empty_eqs, a_row_rhs_gathered);
   PIPS_MPIallgather(a_row_idx.data(), a_row_idx.size(), a_nnz_gathered, a_row_idx_gathered);
   PIPS_MPIallgatherMyPos(a_row_ptr.data(), a_row_ptr.size(), n_a_ptr_gathered, a_row_ptr_gathered, my_a_row_ptr_pos);

   if (PIPS_MPIgetRank() == 0)
      std::cout << "Gathered " << n_a_ptr_gathered - PIPS_MPIgetSize() << " new A0 rows.\n";

   /* Append rows to A_0. */
   int offset = 0;
   int a_rows_appended{};
   int my_a_rows_appended{};
   for (int row_ptr = 0; row_ptr < n_a_ptr_gathered - 1; ++row_ptr)
   {
      int row_beg = a_row_ptr_gathered[row_ptr];
      int row_end = a_row_ptr_gathered[row_ptr + 1];

      /* If we are starting from 0 again, then we are treating the row's of the next process. */
      if (row_end == 0)
      {
         offset += row_beg;
         continue;
      }

      row_beg += offset;
      row_end += offset;

      const ROW_INDEX target(SystemType::EQUALITY_SYSTEM, -1, nnzs_row_A->first->length(), false);

      /* Append the row in row_beg...row_end. If this was one of our rows, then we will be required to postsolve this properly. */
      if (my_a_row_ptr_pos == row_ptr && my_a_rows_appended < n_empty_eqs_loc)
      {
         const ROW_INDEX& source = my_a_rows[my_a_rows_appended];

         /* Call postsolver and register that this row has been moved. */
         postsolver->notifyRowMoved(source, target);
         removeRow(source);

         /* The postsolve operation will take the reduced solution, got to this row in A0 and simply copy the values. Still, we need to mark this row as 'skip'
          * for padding.
          */
         ++my_a_rows_appended;
         my_a_row_ptr_pos = row_ptr + 1;
      }
      else
      {
         const ROW_INDEX& source = ROW_INDEX::EMPTY_ROW();
         /* Call postsolver and mark this row as appended. */
         postsolver->notifyRowMoved(source, target);
      }

      assert(row_beg < row_end);
      std::vector<double> vals(a_row_val_gathered + row_beg, a_row_val_gathered + row_end);
      std::vector<int> ind(a_row_idx_gathered + row_beg, a_row_idx_gathered + row_end);
      /* Append row to A_0. */
      appendRow(SystemType::EQUALITY_SYSTEM, vals, ind, a_row_rhs_gathered[a_rows_appended], a_row_rhs_gathered[a_rows_appended]);
      ++a_rows_appended;
   }
   assert(a_rows_appended == n_empty_eqs);
   assert(my_a_rows_appended == n_empty_eqs_loc);

   if (n_empty_eqs > 0)
   {
      dynamic_cast<SparseMatrix&>(*getSystemMatrix(SystemType::EQUALITY_SYSTEM).Bmat).updateTransposed();
   }

   /* These have been allocated in PIPS_MPIallgather. */
   free(a_row_val_gathered);
   free(a_row_rhs_gathered);
   free(a_row_idx_gathered);
   free(a_row_ptr_gathered);

   double* c_row_val_gathered;
   double* c_row_lhs_gathered;
   double* c_row_rhs_gathered;
   int* c_row_idx_gathered;
   int* c_row_ptr_gathered;
   int n_c_ptr_gathered;
   int c_nnz_gathered;
   int my_c_row_ptr_pos;

   PIPS_MPIallgather(c_row_val.data(), c_row_val.size(), c_nnz_gathered, c_row_val_gathered);
   PIPS_MPIallgather(c_row_lhs.data(), c_row_lhs.size(), n_empty_ineqs, c_row_lhs_gathered);
   PIPS_MPIallgather(c_row_rhs.data(), c_row_rhs.size(), n_empty_ineqs, c_row_rhs_gathered);
   PIPS_MPIallgather(c_row_idx.data(), c_row_idx.size(), c_nnz_gathered, c_row_idx_gathered);
   PIPS_MPIallgatherMyPos(c_row_ptr.data(), c_row_ptr.size(), n_c_ptr_gathered, c_row_ptr_gathered, my_c_row_ptr_pos);
   if (PIPS_MPIgetRank() == 0)
      std::cout << "Gathered " << n_c_ptr_gathered - PIPS_MPIgetSize() << " new C0 rows.\n";

   /* Append rows to C_0. */
   offset = 0;
   int c_rows_appended{};
   int my_c_rows_appended{};
   for (int row_ptr = 0; row_ptr < n_c_ptr_gathered - 1; ++row_ptr)
   {
      int row_beg = c_row_ptr_gathered[row_ptr];
      int row_end = c_row_ptr_gathered[row_ptr + 1];

      /* If we are starting from 0 again, then we are treating the row's of the next process. */
      if (row_end == 0)
      {
         offset += row_beg;
         continue;
      }

      row_beg += offset;
      row_end += offset;

      const ROW_INDEX target(SystemType::INEQUALITY_SYSTEM, -1, nnzs_row_C->first->length(), false);

      /* Append the row in row_beg...row_end. If this was one of our rows, then we will be required to postsolve this properly. */
      if (my_c_row_ptr_pos == row_ptr && my_c_rows_appended < n_empty_ineqs_loc)
      {
         const ROW_INDEX& source = my_c_rows[my_c_rows_appended];

         /* Call postsolver and register that this row has been moved. */
         postsolver->notifyRowMoved(source, target);
         removeRow(source);
         /* The postsolve operation will take the reduced solution, got to this row in A0 and simply copy the values. Still, we need to mark this row as 'skip'
          * for padding.
          */
         ++my_c_rows_appended;
         my_c_row_ptr_pos = row_ptr + 1;
      }
      else
      {
         const ROW_INDEX source = ROW_INDEX::EMPTY_ROW();

         /* Call postsolver and register that this row has been moved. */
         postsolver->notifyRowMoved(source, target);
      }

      assert(row_beg < row_end);

      std::vector<double> vals(c_row_val_gathered + row_beg, c_row_val_gathered + row_end);
      std::vector<int> ind(c_row_idx_gathered + row_beg, c_row_idx_gathered + row_end);
      /* Append row to C_0. */
      appendRow(SystemType::INEQUALITY_SYSTEM, vals, ind, c_row_lhs_gathered[c_rows_appended], c_row_rhs_gathered[c_rows_appended]);
      ++c_rows_appended;
   }
   assert(c_rows_appended == n_empty_ineqs);
   assert(my_c_rows_appended == n_empty_ineqs_loc);

   if (n_empty_ineqs > 0)
   {
      dynamic_cast<SparseMatrix&>(*getSystemMatrix(SystemType::INEQUALITY_SYSTEM).Bmat).updateTransposed();
   }

   /* These have been allocated in PIPS_MPIallgather. */
   free(c_row_val_gathered);
   free(c_row_lhs_gathered);
   free(c_row_rhs_gathered);
   free(c_row_idx_gathered);
   free(c_row_ptr_gathered);

   return n_empty_eqs + n_empty_ineqs;
}

void PresolveData::transform_inequalities_into_equalities(int node)
{
   if (node == -1) {
      if (hasLinking(SystemType::INEQUALITY_SYSTEM) ) {
         transform_inequalities_into_equalities(node, true);
      }
      transform_inequalities_into_equalities(node, false);
   } else {
      transform_inequalities_into_equalities(node, false);
   }
}

void PresolveData::transform_inequalities_into_equalities(int node, bool linking) {
   assert(-1 <= node && node < nChildren);
   if(nodeIsDummy(node)) {
      return;
   }

   std::vector<int> diagonal_for_identity = get_slack_diagonal_for_inequality_equality_tranformation(node, linking);
   const int n_new_slacks = static_cast<int>(diagonal_for_identity.size());

   if (n_new_slacks == 0)
      return;

   if (linking) {
      transform_linking_matrices_inequalities_into_equalities(n_new_slacks, diagonal_for_identity);
   } else {
      transform_matrices_inequalities_into_equalities(node, n_new_slacks, diagonal_for_identity);
   }

   std::transform(diagonal_for_identity.begin(), diagonal_for_identity.end(), diagonal_for_identity.begin(), static_cast<double (*)(double)>(&std::abs));
   DenseVector<int> nonzero_pattern_slacks(diagonal_for_identity.data(), diagonal_for_identity.size(), true);

   adjust_nonzeros_after_inequalities_to_equalities_transformation(node, linking, nonzero_pattern_slacks);

   append_bounds_inequalities_to_equalities_transformation(node, linking, n_new_slacks);

   append_new_slacks_to_objective_vector(node, n_new_slacks);

   extend_q_matrix_by_new_variables(node, n_new_slacks);
}

void PresolveData::append_bounds_inequalities_to_equalities_transformation(int node, bool linking, int n_slack_variables) {
   /* extend variable bounds and row bounds */
   DenseVector<double>& bA = getSimpleVecFromRowStochVec(*presProb->equality_rhs, node, linking);
   bA.append_to_back(n_slack_variables, 0.0);

   DenseVector<double>& ixlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, node);
   DenseVector<double>& ixupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, node);
   DenseVector<double>& xlow = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, node);
   DenseVector<double>& xupp = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, node);

   DenseVector<double>& iclow = getSimpleVecFromRowStochVec(*presProb->inequality_lower_bound_indicators, node, linking);
   DenseVector<double>& icupp = getSimpleVecFromRowStochVec(*presProb->inequality_upper_bound_indicators, node, linking);
   DenseVector<double>& clow = getSimpleVecFromRowStochVec(*presProb->inequality_lower_bounds, node, linking);
   DenseVector<double>& cupp = getSimpleVecFromRowStochVec(*presProb->inequality_upper_bounds, node, linking);

   ixlow.append_to_back(iclow);
   xlow.append_to_back(clow);
   ixupp.append_to_back(icupp);
   xupp.append_to_back(cupp);
}

void PresolveData::append_new_slacks_to_objective_vector(int node, int n_slack_variables) {
   DenseVector<double>& obj = getSimpleVecFromColStochVec(*presProb->objective_gradient, node);
   obj.append_to_back(n_slack_variables, 0.0);
}

void PresolveData::extend_q_matrix_by_new_variables(int node, int n_variables) {
   SparseSymmetricMatrix& Q_diag = getSparseSymmetricDiagFromStochMat(dynamic_cast<DistributedSymmetricMatrix&>(*presProb->hessian), node);
   Q_diag.append_empty_diagonal(n_variables);

   if (node == -1) {
      for (int i = 0; i < nChildren; ++i ) {
         SparseMatrix& border = getSparseBorderFromStochMat(dynamic_cast<DistributedSymmetricMatrix&>(*presProb->hessian), i);
         border.append_empty_columns(n_variables);
      }
   } else {
      SparseMatrix& Q_border = getSparseBorderFromStochMat(dynamic_cast<DistributedSymmetricMatrix&>(*presProb->hessian), node);
      Q_border.append_empty_rows(n_variables);
   }
}


void PresolveData::adjust_nonzeros_after_inequalities_to_equalities_transformation(int node, bool linking, const DenseVector<int>& nonzero_pattern_slacks) {
   /* extend the non_zeros vectors and recompute non_zeros in the equality matrix - set inequalities to zero */
   DenseVector<int>& nnzs_row_A = getSimpleVecFromRowStochVec(get_nnzRow(SystemType::EQUALITY_SYSTEM), node, linking);
   DenseVector<int>& nnzs_row_C = getSimpleVecFromRowStochVec(get_nnzRow(SystemType::INEQUALITY_SYSTEM), node, linking);
   DenseVector<int>& nnzs_col = getSimpleVecFromColStochVec(get_nnzCol(), node);

   nnzs_row_C.add_constant(1, nonzero_pattern_slacks);
   nnzs_row_A.append_to_back(nnzs_row_C);
   nnzs_row_C.setToZero();

   nnzs_col.append_to_back(nonzero_pattern_slacks);
}

void PresolveData::transform_linking_matrices_inequalities_into_equalities(int n_new_slack_variables, const std::vector<int>& diagonal_for_identity){
   extend_linking_variable_child_matrices_by(n_new_slack_variables);

   getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), -1, BlockType::B_MAT)->append_empty_columns(n_new_slack_variables);
   getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), -1, BlockType::B_MAT)->append_empty_columns(n_new_slack_variables);

   getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), -1, BlockType::BL_MAT)->append_diagonal_matrix_columns(diagonal_for_identity);

   for (int node = -1; node < nChildren; ++node) {
      if (!nodeIsDummy(node)) {
         SparseMatrix& eq_mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), node, BlockType::BL_MAT);
         SparseMatrix& ineq_mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), node, BlockType::BL_MAT);
         eq_mat.append_matrix_rows(ineq_mat);
         ineq_mat.clear_matrix();
      }
   }
}

void PresolveData::transform_matrices_inequalities_into_equalities(int node, int n_new_slack_variables, const std::vector<int>& diagonal_for_identity) {
   if (node == -1) {
      extend_linking_variable_child_matrices_by(n_new_slack_variables);
      dynamic_cast<SparseMatrix&>(*getSystemMatrix(SystemType::EQUALITY_SYSTEM).Amat).append_empty_rows(n_new_slack_variables);
   } else {
      /* take c_mat and d_mat and append them to a_mat and b_mat + add slack variables to the system with bounds = bounds of inequalities */
      SparseMatrix& a_mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), node, BlockType::A_MAT);
      SparseMatrix& c_mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), node, BlockType::A_MAT);

      assert(a_mat.n_columns() == c_mat.n_columns());
      a_mat.append_matrix_rows(c_mat);

      c_mat.clear_matrix();
   }

   getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), node, BlockType::BL_MAT)->append_empty_columns(n_new_slack_variables);
   getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), node, BlockType::BL_MAT)->append_empty_columns(n_new_slack_variables);

   SparseMatrix& d_mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), node, BlockType::B_MAT);
   d_mat.append_diagonal_matrix_columns(diagonal_for_identity);
   getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), node, BlockType::B_MAT)->append_matrix_rows(d_mat);
   d_mat.clear_matrix();
}

void PresolveData::extend_linking_variable_child_matrices_by(int n_new_slack_variables){
   for (int child_node = 0; child_node < nChildren; ++child_node) {
      if (!nodeIsDummy(child_node)) {
         getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::EQUALITY_SYSTEM), child_node, BlockType::A_MAT)->append_empty_columns(n_new_slack_variables);
         getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), child_node, BlockType::A_MAT)->append_empty_columns(n_new_slack_variables);
      }
   }
}

std::vector<int> PresolveData::get_slack_diagonal_for_inequality_equality_tranformation(int node, bool linking) {
   SparseMatrix& mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), node, linking ? BlockType::BL_MAT : BlockType::B_MAT);
   const int n_new_slack_variables = mat.n_rows();

   assert(n_new_slack_variables >= 0);
   std::vector<int> diagonal_for_identity(n_new_slack_variables, 0);
   for (int i = 0; i < mat.n_rows(); ++i) {
      if (!was_removed(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, node, i, linking))) {
         diagonal_for_identity[i] = -1;
      }
   }
   return diagonal_for_identity;
}
