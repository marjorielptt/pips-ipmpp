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

bool PresolveData::isTrackedColumn(const COL_INDEX col) const {
   return track_col && (tracked_col == col);
}

bool PresolveData::isTrackedRow(const ROW_INDEX row) const {
   return track_row && (tracked_row == row);
}

PresolveData::PresolveData(const DistributedProblem& sorigprob, StochPostsolver* postsolver)
    : postsolver(postsolver), array_outdated_indicators(new bool[length_array_outdated_indicators]), outdated_lhsrhs(array_outdated_indicators[0]),
      outdated_nnzs(array_outdated_indicators[1]), outdated_linking_var_bounds(array_outdated_indicators[2]),
      outdated_activities(array_outdated_indicators[3]), outdated_obj_vector(array_outdated_indicators[4]),
      nnzs_row_A{cloneStochVector<double, int>(*sorigprob.equality_rhs)},
      nnzs_row_C{cloneStochVector<double, int>(*sorigprob.inequality_upper_bound_indicators)},
      nnzs_col{cloneStochVector<double, int>(*sorigprob.objective_gradient)}, actmax_eq_part{cloneStochVector<int, double>(*nnzs_row_A)},
      actmin_eq_part{dynamic_cast<DistributedVector<double>*>(actmax_eq_part->clone())},
      actmax_eq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone())},
      actmin_eq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone())}, actmax_ineq_part{cloneStochVector<int, double>(*nnzs_row_C)},
      actmin_ineq_part{dynamic_cast<DistributedVector<double>*>(actmax_ineq_part->clone())},
      actmax_ineq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone())},
      actmin_ineq_ubndd{dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone())},
      eq_marked_for_propagation{dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone())},
      ineq_marked_for_propagation{dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone())},
      INF_NEG(-pipsipmpp_options::get_double_parameter("PRESOLVE_INFINITY")), INF_POS(pipsipmpp_options::get_double_parameter("PRESOLVE_INFINITY")),
      nChildren(nnzs_col->children.size()), track_row(pipsipmpp_options::get_bool_parameter("PRESOLVE_TRACK_ROW")),
      track_col(pipsipmpp_options::get_bool_parameter("PRESOLVE_TRACK_COL")),
      tracked_row(
            (pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_ROW_SYSTEM") == 0 ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM),
            pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_ROW_NODE"), pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_ROW_INDEX"),
            pipsipmpp_options::get_bool_parameter("PRESOLVE_TRACK_ROW_LINKING")),
      tracked_col(pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_COL_NODE"), pipsipmpp_options::get_int_parameter("PRESOLVE_TRACK_COL_INDEX")),
      lower_bound_implied_by_system{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      lower_bound_implied_by_row{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      lower_bound_implied_by_node{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      upper_bound_implied_by_system{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      upper_bound_implied_by_row{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      upper_bound_implied_by_node{dynamic_cast<DistributedVector<int>*>(nnzs_col->clone())},
      absmin_col{dynamic_cast<DistributedVector<double>*>(sorigprob.objective_gradient->clone())},
      absmax_col{dynamic_cast<DistributedVector<double>*>(sorigprob.objective_gradient->clone())} {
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

   presProb = sorigprob.clone_full(true).release();

   const int n_linking_vars = (nnzs_col->first) ? nnzs_col->first->length() : 0;

   const int n_linking_A = (nnzs_row_A->last) ? nnzs_row_A->last->length() : 0;
   const int n_linking_C = (nnzs_row_C->last) ? nnzs_row_C->last->length() : 0;

   objective_vec_chgs = std::make_unique<DenseVector<double>>(n_linking_vars);

   nnzs_col_chgs = std::make_unique<DenseVector<int>>(n_linking_vars);
   nnzs_row_A_chgs = std::make_unique<DenseVector<int>>(n_linking_A);
   nnzs_row_C_chgs = std::make_unique<DenseVector<int>>(n_linking_C);

   actmax_eq_chgs = std::make_unique<DenseVector<double>>(n_linking_A);
   actmin_eq_chgs = std::make_unique<DenseVector<double>>(n_linking_A);
   actmax_ineq_chgs = std::make_unique<DenseVector<double>>(n_linking_C);
   actmin_ineq_chgs = std::make_unique<DenseVector<double>>(n_linking_C);

   actmax_eq_ubndd_chgs = std::make_unique<DenseVector<int>>(n_linking_A);
   actmin_eq_ubndd_chgs = std::make_unique<DenseVector<int>>(n_linking_A);
   actmax_ineq_ubndd_chgs = std::make_unique<DenseVector<int>>(n_linking_C);
   actmin_ineq_ubndd_chgs = std::make_unique<DenseVector<int>>(n_linking_C);

   bound_chgs_A = std::make_unique<DenseVector<double>>(n_linking_A);
   bound_chgs_C = std::make_unique<DenseVector<double>>(n_linking_C);

   objective_vec_chgs->setToZero();

   nnzs_col_chgs->setToZero();
   nnzs_row_A_chgs->setToZero();
   nnzs_row_C_chgs->setToZero();

   actmax_eq_chgs->setToZero();
   actmin_eq_chgs->setToZero();
   actmax_ineq_chgs->setToZero();
   actmin_ineq_chgs->setToZero();

   actmax_eq_ubndd_chgs->setToZero();
   actmin_eq_ubndd_chgs->setToZero();
   actmax_ineq_ubndd_chgs->setToZero();
   actmin_ineq_ubndd_chgs->setToZero();

   bound_chgs_A->setToZero();
   bound_chgs_C->setToZero();

   // initialize all dynamic transposed sub matrices
   getSystemMatrix(SystemType::EQUALITY_SYSTEM).initTransposed(true);
   getSystemMatrix(SystemType::INEQUALITY_SYSTEM).initTransposed(true);

   /* Set lhs = INF_NEG/rhs = INF_POS (clow/cupp) for rows where the indicator array (iclow/icupp) is 0.0 (implying no lower/upper bound). Set lb = INF_NEG/ub = INF_POS (xlow/xupp) for
    * columns where the respective indicator array (ixlow/ixupp) is 0.0. Throughout presolve, we have
    *
    *   iclow[i] == 0.0 <=> clow[i] == INF_NEG
    *   icupp[i] == 0.0 <=> cupp[i] == INF_POS
    *   ixlow[i] == 0.0 <=> xlow[i] == INF_NEG
    *   ixupp[i] == 0.0 <=> xupp[i] == INF_POS
    *
    * TODO: get rid of the indicator arrays during presolve.
    */
   setUndefinedVarboundsTo(INF_POS);
   setUndefinedRowboundsTo(INF_POS);

   /* Initialize activities and unbounded counters. This relies on calling setUndefinedVarboundsTo/setUndefinedRowboundsTo first. */
   recompute_activities();

   initNnzCounter(*nnzs_row_A, *nnzs_row_C, *nnzs_col);

   initAbsminAbsmaxInCols(*absmin_col, *absmax_col);

   if (track_row && !iTrackRow())
      track_row = false;

   if (track_col && !iTrackColumn())
      track_col = false;

   if (track_col) {
      const auto [xlow, xupp] = get_bounds(tracked_col);

      std::cout << "TRACKING_COLUMN: " << tracked_col << "\n";
      std::cout << "\tbound x € [" << xlow << ", " << xupp << "]\n";
   }

   if (track_row) {
      std::cout << "TRACKING_ROW: " << tracked_row << "\n";
      writeRowLocalToStreamDense(std::cout, tracked_row);
   }
}

PresolveData::~PresolveData() {
   delete[] array_outdated_indicators;
}

/** Communicate the local changes made by the presolvers. */
void PresolveData::synchronize_statistics() {
   /* Allreduce the local statistics, add them to the global statistics and reset the local statistics. */
   statistics_local.reduce_statistics();

   statistics_global += statistics_local;
   statistics_local = PresolveStatistics();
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
   assert(!outdated_activities && !outdated_lhsrhs && !outdated_nnzs && !outdated_linking_var_bounds && !outdated_obj_vector);
#endif

   /* theoretically it should not matter but there is an assert later which needs all these to be zero */
   setUndefinedVarboundsTo(0.0);
   setUndefinedRowboundsTo(0.0);

   // this removes all columns and rows that are now empty from the problem
   presProb->cleanUpPresolvedData(*nnzs_row_A, *nnzs_row_C, *nnzs_col);

   return presProb;
}

/** Returns the row non-zeros associated with a given block */
const DenseVector<int>& PresolveData::get_nnz(const BLOCK_INDEX& block) {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*nnzs_row_A, block);
   else
      return getSimpleVecFromRowStochVec(*nnzs_row_C, block);
}

int PresolveData::get_nnz(const ROW_INDEX& row, bool with_buffered_changes) const {
   if (with_buffered_changes)
      return presol_get_row_nnz(row) + presol_get_row_nnz_changes(row);
   else
     return presol_get_row_nnz(row);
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

bool PresolveData::was_removed(const ROW_INDEX& row) const {
   if (postsolver)
      return postsolver->was_removed(row);
   else
      return false;
}

/** Computes all partial row activities and unbounded counters. If linking_only, only recomputes linking rows. Sets activity/unbounded changes
 * arrays to zero. After calling this, all linking row activities/unbounded counters in sync. */
void PresolveData::recompute_activities(bool linking_only) {

   /* Recompute the activities for each matrix. */
   recompute_activities(SystemType::EQUALITY_SYSTEM, linking_only);
   recompute_activities(SystemType::INEQUALITY_SYSTEM, linking_only);

   /* All activities are in sync now, set changes arrays to zero and outdated_activities to false. */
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

/** Computes all partial activities and unbounded counters of given system. */
void PresolveData::recompute_activities(SystemType system, bool linking_only) {
   auto& actmin_part = (system == SystemType::EQUALITY_SYSTEM) ? *actmin_eq_part : *actmin_ineq_part;
   auto& actmax_part = (system == SystemType::EQUALITY_SYSTEM) ? *actmax_eq_part : *actmax_ineq_part;
   auto& actmin_unbounded = (system == SystemType::EQUALITY_SYSTEM) ? *actmin_eq_ubndd : *actmin_ineq_ubndd;
   auto& actmax_unbounded = (system == SystemType::EQUALITY_SYSTEM) ? *actmax_eq_ubndd : *actmax_ineq_ubndd;

   recompute_activities(system, linking_only, actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);

   eq_marked_for_propagation->setToZero();
   ineq_marked_for_propagation->setToZero();
}

/** Computes all partial activities and unbounded counters of given system. */
void PresolveData::recompute_activities(SystemType system, bool linking_only, DistributedVector<double>& actmin_part,
      DistributedVector<double>& actmax_part, DistributedVector<int>& actmin_unbounded, DistributedVector<int>& actmax_unbounded) const {
   if (!linking_only) {
      /* B0/D0 */
      BLOCK_INDEX B0_block(system, BlockType::B_MAT, -1);
      add_activity_of_block(B0_block, actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
   }

   for (int node = 0; node < nChildren; ++node) {

      if (!linking_only) {
         /* Ai/Ci */
         BLOCK_INDEX Ai_block(system, BlockType::A_MAT, node);
         add_activity_of_block(Ai_block, actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);

         /* Bi */
         BLOCK_INDEX Bi_block(system, BlockType::B_MAT, node);
         add_activity_of_block(Bi_block, actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
      }

      /* Bli */
      BLOCK_INDEX Bli_block(system, BlockType::BL_MAT, node);
      add_activity_of_block(Bli_block, actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);
   }

   /* Allreduce linking constraint activities if we have linking constraints. */
   if (distributed && hasLinking(system)) {
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<double>&>(*actmin_part.last).elements(), actmin_part.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<double>&>(*actmax_part.last).elements(), actmax_part.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<int>&>(*actmin_unbounded.last).elements(), actmin_unbounded.last->length());
      PIPS_MPIsumArrayInPlace(dynamic_cast<DenseVector<int>&>(*actmax_unbounded.last).elements(), actmax_unbounded.last->length());
   }

   /* Bl0. Done after allreduce to not add its impact multiple times. */
   BLOCK_INDEX Bl0_block(system, BlockType::BL_MAT, -1);
   add_activity_of_block(Bl0_block, actmin_part, actmax_part, actmin_unbounded, actmax_unbounded);

   if (iTrackRow()) {
      const auto [act_min, act_max, act_min_unbounded, act_max_unbounded] = getRowActivities(tracked_row);
      std::cout << "TRACKING_ROW: Recomputed activity of tracked row\n";
      std::cout << "\tnew min/max activity is: " << act_min << "/" << act_max << ", min/max unbounded counters are " << act_min_unbounded << "/"
                << act_max_unbounded << "\n";
   }
}

/** For a given block, add activities and unbounded variables to act*_part and act*_unbounded arrays. */
void PresolveData::add_activity_of_block(const BLOCK_INDEX& block, DistributedVector<double>& actmin_part, DistributedVector<double>& actmax_part,
      DistributedVector<int>& actmin_unbounded, DistributedVector<int>& actmax_unbounded) const {

   if (nodeIsDummy(block.node()))
      return;

   if (block.block_type() == BlockType::BL_MAT && !hasLinking(block.system_type()))
      return;

   const auto& matrix = getSparseGenMatrix(block)->getStorageDynamic();

   const auto& lb = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, block);
   const auto& ub = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, block);

   auto& actmin_part_block = getSimpleVecFromRowStochVec(actmin_part, block);
   auto& actmax_part_block = getSimpleVecFromRowStochVec(actmax_part, block);

   auto& actmin_unbounded_block = getSimpleVecFromRowStochVec(actmin_unbounded, block);
   auto& actmax_unbounded_block = getSimpleVecFromRowStochVec(actmax_unbounded, block);

   for (int row = 0; row < matrix.n_rows(); ++row) {
      add_row_activity_of_block(
            matrix, row, actmin_part_block[row], actmin_unbounded_block[row], actmax_part_block[row], actmax_unbounded_block[row], lb, ub);
   }
}

/** Computes the activity of a single row. For linking rows, the partial activities get buffered and the caller needs to make sure that all
 * processes call this method for the same linking row at some point and afterwards, synchronize their activities via
 * 'allreduceAndApplyLinkingRowActivities'. */
void PresolveData::compute_row_activity(const ROW_INDEX& row) {
   const SystemType system = row.system_type();
   double actmin = 0.0;
   double actmax = 0.0;
   int unbounded_min = 0;
   int unbounded_max = 0;

   int row_idx = row.index();

   if (row.is_linking_row()) {
      /* Compute Bl0 on all processes and do not buffer it. Bli are local to the processes and get buffered. */
      BLOCK_INDEX Bl0_block(system, BlockType::BL_MAT, -1);
      add_row_activity_of_block(Bl0_block, row_idx, actmin, unbounded_min, actmax, unbounded_max);

      double actmin_bli = 0.0;
      double actmax_bli = 0.0;
      int unbounded_min_bli = 0;
      int unbounded_max_bli = 0;

      /* Buffer the local linking row contributions. */
      for (int node = 0; node < nChildren; ++node) {
         BLOCK_INDEX Bli_block(system, BlockType::BL_MAT, node);

         add_row_activity_of_block(Bli_block, row_idx, actmin_bli, unbounded_min_bli, actmax_bli, unbounded_max_bli);
      }

      outdated_activities = true;
      auto& actmin_changes = presol_get_linkrow_minact_changes(row);
      auto& actmax_changes = presol_get_linkrow_maxact_changes(row);
      actmin_changes = actmin_bli;
      actmax_changes = actmax_bli;

      auto& actmin_unbounded_changes = presol_get_linkrow_minact_unbounded_changes(row);
      auto& actmax_unbounded_changes = presol_get_linkrow_maxact_unbounded_changes(row);
      actmin_unbounded_changes = unbounded_min_bli;
      actmax_unbounded_changes = unbounded_max_bli;
   }
   else {
      int node = row.node();

      if (node != -1) {
         BLOCK_INDEX Ai_block(system, BlockType::A_MAT, node);
         add_row_activity_of_block(Ai_block, row_idx, actmin, unbounded_min, actmax, unbounded_max);
      }

      BLOCK_INDEX Bi_block(system, BlockType::B_MAT, node);
      add_row_activity_of_block(Bi_block, row_idx, actmin, unbounded_min, actmax, unbounded_max);
   }

   auto& actmin_row = presol_get_row_minact(row);
   auto& actmax_row = presol_get_row_maxact(row);
   actmin_row = actmin;
   actmax_row = actmax;

   auto& unbounded_min_row = presol_get_row_minact_unbounded(row);
   auto& unbounded_max_row = presol_get_row_maxact_unbounded(row);
   unbounded_min_row = unbounded_min;
   unbounded_max_row = unbounded_max;

   auto& row_propagation_status = presol_get_row_propagates(row);

   /* Potentially mark both activities for propagation after a recomputation. */
   if (presol_has_row_lhs(row)) {
      propagation_set_actmin(row_propagation_status);
   }

   if (presol_has_row_rhs(row)) {
      propagation_set_actmax(row_propagation_status);
   }
}

/** For a given block, add the partial row activities and unbounded variabels to act*_part and act*_unbounded. */
void PresolveData::add_row_activity_of_block(
      const BLOCK_INDEX& block, int row, double& actmin_part, int& actmin_unbounded, double& actmax_part, int& actmax_unbounded) const {
   if (nodeIsDummy(block.node()))
      return;

   const auto& matrix = getSparseGenMatrix(block)->getStorageDynamic();
   const auto& lb = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, block);
   const auto& ub = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, block);

   add_row_activity_of_block(matrix, row, actmin_part, actmin_unbounded, actmax_part, actmax_unbounded, lb, ub);
}

/** For a given matrix and column bounds, add the partial row activities and unbounded variabels to act*_part and act*_unbounded. */
void PresolveData::add_row_activity_of_block(const SparseStorageDynamic& matrix, int row, double& actmin_part, int& actmin_unbounded,
      double& actmax_part, int& actmax_unbounded, const DenseVector<double>& lb, const DenseVector<double>& ub) const {
   const auto row_ptr = matrix.getRowPtr(row);

   for (int64_t inz = row_ptr.start; inz < row_ptr.end; ++inz) {
      const int col = matrix.get_idx(inz);
      const double entry = matrix.get_coef(inz);
      assert(!PIPSisZero(entry));

      if (entry > 0.0) {
         if (lb[col] != INF_NEG)
            actmin_part += entry * lb[col];
         else
            ++actmin_unbounded;
         if (ub[col] != INF_POS)
            actmax_part += entry * ub[col];
         else
            ++actmax_unbounded;
      }
      else {
         if (ub[col] != INF_POS)
            actmin_part += entry * ub[col];
         else
            ++actmin_unbounded;
         if (lb[col] != INF_NEG)
            actmax_part += entry * lb[col];
         else
            ++actmax_unbounded;
      }
   }
}

/** Communicate linking variable bounds to all other processes. This method assumes that a linking variable bound change was got tighter. If
 * linking variable bound is lifted, this either needs to be done by all processes at the same time in update_bound or communicated by the
 * presolver differently. */
void PresolveData::allreduceLinkingVarBounds() {
   PIPS_MPIgetLogicOrInPlace(outdated_linking_var_bounds);

   if (!outdated_linking_var_bounds)
      return;

   if (distributed) {
      DenseVector<double>& xlow_new_vec = getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, -1);
      DenseVector<double>& xupp_new_vec = getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, -1);
      DenseVector<double>& ixlow_new_vec = getSimpleVecFromColStochVec(*presProb->primal_lower_bound_indicators, -1);
      DenseVector<double>& ixupp_new_vec = getSimpleVecFromColStochVec(*presProb->primal_upper_bound_indicators, -1);

      /* copy old values for later comparison */
      std::unique_ptr<DenseVector<double>> xlow_old_vec{dynamic_cast<DenseVector<double>*>(xlow_new_vec.clone_full())};
      std::unique_ptr<DenseVector<double>> xupp_old_vec{dynamic_cast<DenseVector<double>*>(xupp_new_vec.clone_full())};

      PIPS_MPImaxArrayInPlace(xlow_new_vec.elements(), xlow_new_vec.length());
      PIPS_MPImaxArrayInPlace(ixlow_new_vec.elements(), ixlow_new_vec.length());
      PIPS_MPIminArrayInPlace(xupp_new_vec.elements(), xupp_new_vec.length());
      PIPS_MPImaxArrayInPlace(ixupp_new_vec.elements(), ixupp_new_vec.length());

      // this will affect the activities of basically all rows - use with care
      for (int col = 0; col < xlow_new_vec.length(); ++col) {
         double xupp_old = (*xupp_old_vec)[col];
         double xlow_old = (*xlow_old_vec)[col];
         double xupp_new = xupp_new_vec[col];
         double xlow_new = xlow_new_vec[col];

         const COL_INDEX col_idx(-1, col);

         if (xupp_new != xupp_old)
            updateRowActivities(col_idx, xupp_new, xupp_old, BoundChangeType::UPPER, nullptr);
         if (xlow_new != xlow_old)
            updateRowActivities(col_idx, xlow_new, xlow_old, BoundChangeType::LOWER, nullptr);
      }
   }
   outdated_linking_var_bounds = false;
}

/** Allreduce changes in the activities of linking rows and update the respective linking row activities. */
void PresolveData::allreduceAndApplyLinkingRowActivities() {
   /* check for new linking rows that have to be computed */
   PIPS_MPIgetLogicOrInPlace(outdated_activities);

   if (!outdated_activities)
      return;

   if (distributed)
   {
      PIPS_MPIsumArrayInPlace(actmax_eq_chgs->elements(), actmax_eq_chgs->length());
      PIPS_MPIsumArrayInPlace(actmin_eq_chgs->elements(), actmin_eq_chgs->length());
      PIPS_MPIsumArrayInPlace(actmax_ineq_chgs->elements(), actmax_ineq_chgs->length());
      PIPS_MPIsumArrayInPlace(actmin_ineq_chgs->elements(), actmin_ineq_chgs->length());

      PIPS_MPIsumArrayInPlace(actmax_eq_ubndd_chgs->elements(), actmax_eq_ubndd_chgs->length());
      PIPS_MPIsumArrayInPlace(actmin_eq_ubndd_chgs->elements(), actmin_eq_ubndd_chgs->length());
      PIPS_MPIsumArrayInPlace(actmax_ineq_ubndd_chgs->elements(), actmax_ineq_ubndd_chgs->length());
      PIPS_MPIsumArrayInPlace(actmin_ineq_ubndd_chgs->elements(), actmin_ineq_ubndd_chgs->length());

      /* Logic or the propagation flags. */
      if (hasLinking(SystemType::EQUALITY_SYSTEM)) {
         PIPS_MPIlogicOrArrayInPlace(
               dynamic_cast<DenseVector<int>*>(eq_marked_for_propagation->last.get())->elements(), eq_marked_for_propagation->last->length());
      }

      if (hasLinking(SystemType::INEQUALITY_SYSTEM)) {
         PIPS_MPIlogicOrArrayInPlace(
               dynamic_cast<DenseVector<int>*>(ineq_marked_for_propagation->last.get())->elements(), ineq_marked_for_propagation->last->length());
      }
   }

   if (hasLinking(SystemType::EQUALITY_SYSTEM)) {
      assert(actmin_eq_ubndd->last != nullptr && actmin_eq_part->last != nullptr && actmax_eq_ubndd->last != nullptr &&
             actmax_eq_part->last != nullptr);

      actmin_eq_ubndd->last->add(1.0, *actmin_eq_ubndd_chgs);
      actmax_eq_ubndd->last->add(1.0, *actmax_eq_ubndd_chgs);

      actmin_eq_part->last->add(1.0, *actmin_eq_chgs);
      actmax_eq_part->last->add(1.0, *actmax_eq_chgs);
   }

   if (hasLinking(SystemType::INEQUALITY_SYSTEM))
   {
      assert(actmin_ineq_ubndd->last != nullptr && actmin_ineq_part->last != nullptr && actmax_ineq_ubndd->last != nullptr &&
             actmax_ineq_part->last != nullptr);

      actmin_ineq_ubndd->last->add(1.0, *actmin_ineq_ubndd_chgs);
      actmax_ineq_ubndd->last->add(1.0, *actmax_ineq_ubndd_chgs);

      actmin_ineq_part->last->add(1.0, *actmin_ineq_chgs);
      actmax_ineq_part->last->add(1.0, *actmax_ineq_chgs);
   }

   /* Reset the changes. */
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

/** allreduce changes in the nnz counters and apply them locally */
void PresolveData::allreduceAndApplyNnzChanges() {
   PIPS_MPIgetLogicOrInPlace(outdated_nnzs);

   if (!outdated_nnzs)
      return;

   if (distributed) {
      PIPS_MPIsumArrayInPlace(nnzs_col_chgs->elements(), nnzs_col_chgs->length());
      PIPS_MPIsumArrayInPlace(nnzs_row_A_chgs->elements(), nnzs_row_A_chgs->length());
      PIPS_MPIsumArrayInPlace(nnzs_row_C_chgs->elements(), nnzs_row_C_chgs->length());
   }

   /* update local nnzCounters */
   nnzs_col->first->add(1, *nnzs_col_chgs);
   nnzs_row_A->last->add(1, *nnzs_row_A_chgs);
   nnzs_row_C->last->add(1, *nnzs_row_C_chgs);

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

   if (distributed) {
      PIPS_MPIsumArrayInPlace(bound_chgs_A->elements(), bound_chgs_A->length());
      PIPS_MPIsumArrayInPlace(bound_chgs_C->elements(), bound_chgs_C->length());
   }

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

   presProb->objective_constant += obj_offset_chgs;
   obj_offset_chgs = 0.0;
}

void PresolveData::initNnzCounter(DistributedVector<int>& nnzs_row_A, DistributedVector<int>& nnzs_row_C, DistributedVector<int>& nnzs_col) const {
   const DistributedMatrix& A = getSystemMatrix(SystemType::EQUALITY_SYSTEM);
   const DistributedMatrix& C = getSystemMatrix(SystemType::INEQUALITY_SYSTEM);

   std::unique_ptr<DistributedVector<int> > colClone(dynamic_cast<DistributedVector<int>*>(nnzs_col.clone()));

   A.getNnzPerRow(nnzs_row_A);
   C.getNnzPerRow(nnzs_row_C);
   A.getNnzPerCol(nnzs_col);
   C.getNnzPerCol(*colClone);

   nnzs_col.add(1, *colClone);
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

   return !outdated_obj_vector && !outdated_activities && !outdated_lhsrhs && !outdated_linking_var_bounds && !outdated_nnzs && (recv == 0.0);
}

bool PresolveData::presolve_dataInSync() const {
   return presProb->isRootNodeInSync() && verifyNnzcounters() && verifyActivities();
}

// todo : if small entry was removed from system no postsolve is necessary - if coefficient was removed because impact of changes in variable are
// small also rhs lhs will be adjusted - this has to be reversed later - there will also be a problem with the reduced costs in than particular row ?
// todo : postsolve if bounds adjusted because of deleted matrix entry simply reverse the adjustment - no changes in multipliers
//- row stays active / inactive ? not true..
/* call whenever a single entry has been deleted from the matrix; deletion is assumed to be of low impact */
void PresolveData::delete_tiny_entry_at_index(const ROW_INDEX& row, const COL_INDEX& col, int64_t col_index) {
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   const SparseStorageDynamic& storage = getSparseGenMatrix(row, col)->getStorageDynamic();

   const double val = storage.get_coef(col_index);
   assert(col.index() == storage.get_idx(col_index));
   assert(storage.getRowPtr(row.index()).start <= col_index && col_index < storage.getRowPtr(row.index()).end);

   const bool at_root = (row.node() == -1 && col.node() == -1);

   /* Update presolver statistics. Changes to B/D/Bl/Dl_0 are only tracked by rank 0. */
   if (!at_root || my_rank == 0) {
      ++statistics_local.num_coefs_changed;
   }

   if (postsolver) {
      postsolver->notifyColModified(col);
      postsolver->notifyRowModified(row);
   }

   getSparseGenMatrix(row, col)->removeEntryAtRowColIndex(row.index(), col_index);

   double& xlow = presol_get_column_lb(col);

   if (row.is_linking_row() || col.is_linking_col())
      outdated_nnzs = true;

   /* adjust rhs and lhs; no need to mark for propagation as the impact should be small */
   adjustMatrixRhsLhsBy(row, -val * xlow, at_root);

   /* adjust activity */
   /* deletion of entry acts on activities like fixing it's value to zero */
   adjust_row_activity_from_coef_change(row, col, val, 0.0);

   /* adjust nnz counters */
   reduceNnzCounterRowBy(row, 1, at_root);
   reduceNnzCounterColumnBy(col, 1, at_root);
}

void PresolveData::resetOriginallyFreeVarsBounds(const DistributedProblem& orig_prob) {
   // todo : tell postsolver about released variables
   assert(0 && "not yet properly implemented");

   /* TODO: presolve statistics should we reactivate this .. */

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

   PIPS_MPIgetSumInPlace(n);
   if (my_rank == 0)
      std::cout << "Reset " << n << " bounds\n";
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

   if (0 == get_nnz(row) || (outdated_activities && row.is_linking_row()))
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
   auto [min_act, max_act, min_unbounded, max_unbounded] = getRowActivities(row);

   /* get matrix in order to get the coefficient of col in row */
   const SparseStorageDynamic& mat = getSparseGenMatrix(row, col)->getStorageDynamic();

   const int row_start = mat.getRowPtr(row.index()).start;
   const int row_end = mat.getRowPtr(row.index()).end;
   int64_t col_ptr;

   /* find coefficient and column */
   for (col_ptr = row_start; col_ptr < row_end; ++col_ptr) {
      int col_mat = mat.get_idx(col_ptr);
      if (col.index() == col_mat)
         break;
   }

   /* if nothing was found the column has already been removed from that row and nothing is implied anymore */
   if (col_ptr == row_end)
      return;

   /* coefficient of col in row */
   const double coeff = mat.get_coef(col_ptr);
   assert(!PIPSisZero(coeff));

   /* current bounds */
   const auto [xlow, xupp] = get_bounds(col);

   if (coeff > 0) {
      if (xlow != INF_NEG)
         min_act -= coeff * xlow;
      else
         --min_unbounded;

      if (xupp != INF_POS)
         max_act -= coeff * xupp;
      else
         --max_unbounded;
   }
   else if (coeff < 0) {
      if (xupp != INF_POS)
         min_act -= coeff * xupp;
      else
         --min_unbounded;

      if (xlow != INF_NEG)
         max_act -= coeff * xlow;
      else
         --max_unbounded;
   }

   const double lhs = presol_get_row_lhs(row);
   const double rhs = presol_get_row_rhs(row);

   /* check bound implied by row */
   /* calculate and check implied upper bound */
   if (max_unbounded == 0 && lhs != INF_NEG) {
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

   /* calculate and check implied lower bound */
   if (min_unbounded == 0 && rhs != INF_POS) {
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

#ifndef NDEBUG
   if (col.is_linking_col() && row.node() == -1) {
      const bool lower_implied_global_and = PIPS_MPIgetLogicAnd(lower_implied);
      const bool lower_implied_global_or = PIPS_MPIgetLogicOr(lower_implied);
      const bool upper_implied_global_and = PIPS_MPIgetLogicAnd(upper_implied);
      const bool upper_implied_global_or = PIPS_MPIgetLogicOr(upper_implied);

      assert(lower_implied_global_and == lower_implied);
      assert(lower_implied_global_or == lower_implied);
      assert(upper_implied_global_and == upper_implied);
      assert(upper_implied_global_or == upper_implied);
   }
#endif
}

/** Return whether a bound change is infeasible. */
void PresolveData::checkBoundInfeasible(const COL_INDEX& col, double new_bound, BoundChangeType type, bool& infeasible) const {
   assert(!col.is_empty());
   infeasible = false;

   const auto [xlow, xupp] = get_bounds(col);

   if (type == BoundChangeType::UPPER) {

      if (!PIPSisLEFeas(xlow, std::min(new_bound, xupp))) {
         infeasible = true;
      }
   }
   else {
      assert(type == BoundChangeType::LOWER);

      if (!PIPSisLEFeas(std::max(new_bound, xlow), xupp)) {
         infeasible = true;
      }
   }
}

/** Transform
 *
 *    min cTx
 *         Ax = b
 *  lhs <= Cx <= rhs
 *    l <=  x <= u
 *
 * into
 *
 *    min cTx
 *         Ax     = b
 *         Cx - s = 0
 *  lhs <=      s <= rhs
 *    l <=  x     <= u
 */
void PresolveData::transfrom_ineqalities_to_equalities()
{
   assert(reductionsEmpty());
   delete_transposed();

   /* TODO: update presolve statistics? */

   // TODO : check if there are inequalities..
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
   assert(row1.node() == row2.node());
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

   /* Update presolve statistics. If the row is in B/D/Bl/Dl_0, only count updates on rank 0. */
   const bool track_statistics = (row1.node() != -1 || my_rank == 0);

   if (lhs_new != INF_NEG) {
      if (track_statistics) {
         ++statistics_local.num_rows_rhs_changed;
      }

      propagation_set_actmin(presol_get_row_propagates(row1));
      presol_get_ineq_lhs(row1) = lhs_new;
      presol_get_ineq_lhs_ind(row1) = 1.0;
   }

   if (rhs_new != INF_POS) {
      if (track_statistics) {
         ++statistics_local.num_rows_rhs_changed;
      }

      propagation_set_actmax(presol_get_row_propagates(row1));
      presol_get_ineq_rhs(row1) = rhs_new;
      presol_get_ineq_rhs_ind(row1) = 1.0;
   }

   if (track_row && tracked_row == row1) {
      std::cout << "TRACKING_ROW: after RHS LHS adjustment\n";
      writeRowLocalToStreamDense(std::cout, row1);
   }
}

/** this methods does not call any postsolve procedures but simply changes the bounds (lhs, rhs) by value;
 * it does not mark affected rows for propagation */
void PresolveData::adjustMatrixRhsLhsBy(const ROW_INDEX& row, double value, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   /* Update presolve statistics. If the row is in B/D/Bl/Dl_0, only count updates on rank 0. */
   if (row.node() != -1 || (!at_root || my_rank == 0)) {
      statistics_local.num_rows_rhs_changed += 2;
   }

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
   assert(0 <= amount);

   changeNnzCounterRow(row, -amount, at_root);
}

void PresolveData::increaseNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(0 <= amount);

   changeNnzCounterRow(row, amount, at_root);
}

void PresolveData::changeNnzCounterRow(const ROW_INDEX& row, int amount, bool at_root) {
   assert(!row.is_empty());
   assert(row.is_node_valid(nChildren));

   if (amount == 0)
      return;

   /* non BL0 linking constraints get stored */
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
   }
}

void PresolveData::startParallelRowPresolve() {
   postsolver->putLinkingVarsSyncEvent();
}

void PresolveData::removeRedundantParallelRow(const ROW_INDEX& rm_row, const ROW_INDEX& par_row) {
   assert(!rm_row.is_empty());
   assert(!par_row.is_empty());
   assert(!was_removed(rm_row));
   assert(!was_removed(par_row));

   /* Presolve statistics are updated in remove_row. */

   if (postsolver) {
      const auto [lhs_row1, rhs_row1] = get_bounds(rm_row);
      const auto [lhs_ind_row1, rhs_ind_row1] = get_bound_indicators(rm_row);

#ifndef NDEBUG
      // TODO : assert that rows are actually parallel...
#endif
      postsolver->notifyRedundantRow(rm_row, lhs_ind_row1, rhs_ind_row1, lhs_row1, rhs_row1, getSystemMatrix(rm_row.system_type()));
      assert(was_removed(rm_row));
   }

   if (track_row && tracked_row == rm_row)
   {
      std::cout << "TRACKING_ROW: removal of tracked row as parallel and redundant row to " << par_row << "\n";
      writeRowLocalToStreamDense(std::cout, rm_row);
      writeRowLocalToStreamDense(std::cout, par_row);
   }

   remove_row(rm_row);
}

/* Column col is getting substituted with row; must be called simultaneously for linking rows.
 *
 * Objective changes from aggregating local columns get buffered and need to be synchornized later with allreduceAndApplyObjVecChanges().
 */
void PresolveData::multi_aggregate_in_objective(const ROW_INDEX& row, const COL_INDEX& col, double obj_coef, double col_coef, BoundChangeType dir) {
   assert(!row.is_empty());
   assert_if_then(!col.is_empty(), col.is_node_valid(nChildren));
   assert_if_then(!col.is_empty() && col.is_linking_col() && row.node() == -1 && !row.is_linking_row(), PIPS_MPIisValueEqual(row.index()));
   assert_if_then(col.is_empty(), row.is_linking_row());
   assert_if_then(row.node() == -1, PIPS_MPIisValueEqual(row.index()));
   assert(row.is_node_valid(nChildren));
   assert(!PIPSisZero(col_coef));

   /* Aggregations are counted in num_cols_fixed in the presolve statistics. */

   /* Nothing to do here. */
   if (PIPSisZero(obj_coef))
      return;

   if (track_col && tracked_col == col) {
      printf("TRACKING_COLUMN: tracked column multi-aggregated as (implied) free column singleton using %s\n", to_string(row).c_str());
      writeRowLocalToStreamDense(std::cout, row);
   }

#ifndef NDEBUG
   if (!col.is_empty()) {
      const SparseStorageDynamic& col_mat_tp = getSparseGenMatrix(row, col)->getStorageDynamicTransposed();
      assert((col_mat_tp.getRowPtr(col.index()).end - col_mat_tp.getRowPtr(col.index()).start) == 1);
      assert(row.index() == col_mat_tp.get_idx(col_mat_tp.getRowPtr(col.index()).start));
      assert(col_coef == col_mat_tp.get_coef(col_mat_tp.getRowPtr(col.index()).start));
      assert(obj_coef == get_objective(col));
   }
#endif

   assert(!PIPSisZero(col_coef));

   if (!row.is_linking_row()) {
      /* Bmat */
      const BLOCK_INDEX bmat_block(row.system_type(), BlockType::B_MAT, row.node());
      const SparseStorageDynamic& b_mat = getSparseGenMatrix(bmat_block)->getStorageDynamic();

      for (int64_t i = b_mat.getRowPtr(row.index()).start; i < b_mat.getRowPtr(row.index()).end; ++i) {
         const int col_idx = b_mat.get_idx(i);

         COL_INDEX col{row.node(), col_idx};
         presol_get_column_objective(col) -= obj_coef * b_mat.get_coef(i) / col_coef;
      }

      /* Amat */
      if (row.node() != -1) {
         const BLOCK_INDEX amat_block(row.system_type(), BlockType::A_MAT, row.node());

         const SparseStorageDynamic& a_mat = getSparseGenMatrix(amat_block)->getStorageDynamic();

         for (int64_t i = a_mat.getRowPtr(row.index()).start; i < a_mat.getRowPtr(row.index()).end; ++i) {
            const int col_idx = a_mat.get_idx(i);

            /* This is part of a local row, so the other processes need to be synchronized. */
            (*objective_vec_chgs)[col_idx] -= obj_coef * a_mat.get_coef(i) / col_coef;
            outdated_obj_vector = true;
         }
      }

      const double constant = (dir == BoundChangeType::LOWER) ? presol_get_row_lhs(row) : presol_get_row_rhs(row);
      if (row.node() != -1)
         obj_offset_chgs += obj_coef * constant / col_coef;
      else
         presProb->objective_constant += obj_coef * constant / col_coef;
   }
   else {
      /* Bl0 */
      const BLOCK_INDEX b0mat_block(row.system_type(), BlockType::BL_MAT, -1);
      const SparseStorageDynamic& bl0_mat = getSparseGenMatrix(b0mat_block)->getStorageDynamic();

      for (int64_t i = bl0_mat.getRowPtr(row.index()).start; i < bl0_mat.getRowPtr(row.index()).end; ++i) {
         const int col_ptr = bl0_mat.get_idx(i);
         const double aij = bl0_mat.get_coef(i);
         COL_INDEX col_updated{-1, col_ptr};

         if (col.is_empty())
            presol_get_column_objective(col_updated) -= obj_coef * aij / col_coef;
         else if (col_ptr != col.index() || !col.is_linking_col())
            presol_get_column_objective(col_updated) -= obj_coef * aij / col_coef;
      }

      /* Bl_i */
      for (int node = 0; node < nChildren; ++node) {
         if (!nodeIsDummy(node)) {
            const BLOCK_INDEX blimat_block(row.system_type(), BlockType::BL_MAT, node);
            const SparseStorageDynamic& bli_mat = getSparseGenMatrix(blimat_block)->getStorageDynamic();

            for (int64_t i = bli_mat.getRowPtr(row.index()).start; i < bli_mat.getRowPtr(row.index()).end; ++i) {
               const int col_ptr = bli_mat.get_idx(i);
               const double aij = bli_mat.get_coef(i);
               COL_INDEX col_updated{node, col_ptr};

               presol_get_column_objective(col_updated) -= obj_coef * aij / col_coef;
            }
         }
      }

      const double constant = (dir == BoundChangeType::LOWER) ? presol_get_row_lhs(row) : presol_get_row_rhs(row);
      presProb->objective_constant += obj_coef * constant / col_coef;
   }
}

/** adds coeff * col to row */
void PresolveData::addCoeffColToRow(double coeff, const COL_INDEX& col, const ROW_INDEX& row) {
   // TODO: this method does not seem to modify activites/unbounded counters?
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

   int64_t col_pos = mat.find_col_pos_in_row(row.index(), col.index());

   /* Update the presolve statistics. Only count coefs changes in root node for rank 0. */
   const bool track_statistics = (block.node() != -1 || my_rank == 0);

   /* only increase non-zero counters if coeff has not been in the row before */
   if (col_pos == -1) {
      const bool at_root = row.node() == -1 && col.is_linking_col();
      increaseNnzCounterColumnBy(col, 1, at_root);
      increaseNnzCounterRowBy(row, 1, at_root);

      if (track_statistics) {
         ++statistics_local.num_coefs_added;
      }

      sparse_mat->addColToRow(coeff, col.index(), row.index());
   }
   else {
      if (track_statistics) {
         ++statistics_local.num_coefs_changed;
      }

      sparse_mat->change_coef(coeff + mat.get_coef(col_pos), row.index(), col_pos);
   }
}

/** Given a non-linking row, append it to the system and node specified. Returns index of the newly appended row.
 *
 * Can only append rows to B_0 (node == -1) or [A_i B_i] (node != -1). If appending to the equality system, lhs needs to be equal to rhs.
 * For either operation, val_b, idx_b, and nnz_b are appended to B_i. When appending to [A_i B_i], val_a, idx_a, and nnz_a are appended to A_i.
 *
 * It is always required that val_b/idx_b != nullptr, nnz_b > 0.
 */
ROW_INDEX PresolveData::append_row(SystemType system, int node, const double* val_b, const int* idx_b, int nnz_b, const double* val_a,
      const int* idx_a, int nnz_a, double lhs, double rhs) {
   assert(val_b != nullptr && idx_b != nullptr && nnz_b > 0);
   assert_if_then(nnz_a > 0, val_a != nullptr && idx_a != nullptr && node != -1);

   /* Update the presolve statistics. Rows appended to B/D_0 and B/Dl_0 are only counted by rank 0. */
   if (node != -1 || my_rank == 0) {
      ++statistics_local.num_rows_added;
   }

   /* Append the b part to B_MAT. */
   BLOCK_INDEX b_mat(system, BlockType::B_MAT, node);
   int new_row_idx = append_row_to_block(b_mat, val_b, idx_b, nnz_b, 1.0);

   /* Append the a part to A_MAT if this is not the B0/D0 matrix we are appending to. */
   BLOCK_INDEX a_mat(system, BlockType::A_MAT, node);
   append_row_to_block(a_mat, val_a, idx_a, nnz_a, 1.0);

   /* Now, extend the vector data. This is lhs/rhs, non-zero counters, and arrays associated with activities. */
   if (system == SystemType::EQUALITY_SYSTEM) {
      dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs).append_to_back(node, false, 1, rhs);

      nnzs_row_A->append_to_back(node, false, 1, nnz_a + nnz_b);

      actmax_eq_part->append_to_back(node, false, 1, 0.0);
      actmin_eq_part->append_to_back(node, false, 1, 0.0);
      actmax_eq_ubndd->append_to_back(node, false, 1, 0.0);
      actmin_eq_ubndd->append_to_back(node, false, 1, 0.0);
      eq_marked_for_propagation->append_to_back(node, false, 1, PROPAGATES_BOTH);
   }
   else {
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bounds).append_to_back(node, false, 1, lhs);
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bounds).append_to_back(node, false, 1, rhs);

      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bound_indicators).append_to_back(node, false, 1, lhs != INF_NEG);
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bound_indicators).append_to_back(node, false, 1, rhs != INF_POS);

      dynamic_cast<DistributedVector<int>&>(*nnzs_row_C).append_to_back(node, false, 1, nnz_a + nnz_b);

      actmax_ineq_part->append_to_back(node, false, 1, 0.0);
      actmin_ineq_part->append_to_back(node, false, 1, 0.0);
      actmax_ineq_ubndd->append_to_back(node, false, 1, 0.0);
      actmin_ineq_ubndd->append_to_back(node, false, 1, 0.0);
      ineq_marked_for_propagation->append_to_back(node, false, 1, PROPAGATES_BOTH);
   }

   const ROW_INDEX new_row(system, node, new_row_idx, false);
   compute_row_activity(new_row);

   return new_row;
}

/** Given a source_row a'x, append lhs <= alpha * a'x <= rhs it to the target system. For equalities, requires lhs == rhs. */
ROW_INDEX PresolveData::append_row_to_system(SystemType target_system, const ROW_INDEX& source_row, double lhs, double rhs, double alpha) {
   assert(!source_row.is_empty());

   /* Update the presolve statistics. Rows appended to B/D_0 and B/Dl_0 are only counted by rank 0. */
   if (source_row.node() != -1 || my_rank == 0) {
      ++statistics_local.num_rows_added;
   }

   const int nnz = get_nnz(source_row);
   assert_if_then(target_system == SystemType::EQUALITY_SYSTEM, PIPSisEQ(lhs, rhs));

   const bool linking = source_row.is_linking_row();
   const auto source_system = source_row.system_type();
   const int source_node = source_row.node();
   const int irow_source = source_row.index();
   int irow_target = -1;

   if (linking) {
      assert(source_node == -1);
      irow_target = append_row_to_block(
            BLOCK_INDEX(target_system, BlockType::BL_MAT, source_node), BLOCK_INDEX(source_system, BlockType::BL_MAT, source_node), irow_source, alpha);

      /* Move all children. */
      for (int node = 0; node < nChildren; ++node) {
         if (!nodeIsDummy(node)) {
            const int irow_tmp = append_row_to_block(
                  BLOCK_INDEX(target_system, BlockType::BL_MAT, node), BLOCK_INDEX(source_system, BlockType::BL_MAT, node), irow_source, alpha);

            (void)irow_tmp;
            assert(irow_target == irow_tmp);
         }
      }
   }
   else {
      /* Move the B block. */
      irow_target = append_row_to_block(
            BLOCK_INDEX(target_system, BlockType::B_MAT, source_node), BLOCK_INDEX(source_system, BlockType::B_MAT, source_node), irow_source, alpha);

      /* Move the A block. */
      irow_target = append_row_to_block(
            BLOCK_INDEX(target_system, BlockType::A_MAT, source_node), BLOCK_INDEX(source_system, BlockType::A_MAT, source_node), irow_source, alpha);
   }

   /* Now, extend the vector data. This is lhs/rhs, non-zero counters, and arrays associated with activities. */
   if (target_system == SystemType::EQUALITY_SYSTEM) {
      dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs).append_to_back(source_node, linking, 1, rhs);

      nnzs_row_A->append_to_back(source_node, linking, 1, nnz);

      actmax_eq_part->append_to_back(source_node, linking, 1, 0.0);
      actmin_eq_part->append_to_back(source_node, linking, 1, 0.0);
      actmax_eq_ubndd->append_to_back(source_node, linking, 1, 0.0);
      actmin_eq_ubndd->append_to_back(source_node, linking, 1, 0.0);
      /* Set in compute_row_activity. */
      eq_marked_for_propagation->append_to_back(source_node, linking, 1, PROPAGATES_NONE);

      if (linking) {
         actmin_eq_chgs->append_to_back(1, 0.0);
         actmax_eq_chgs->append_to_back(1, 0.0);

         actmin_eq_ubndd_chgs->append_to_back(1, 0);
         actmax_eq_ubndd_chgs->append_to_back(1, 0);

         bound_chgs_A->append_to_back(1, 0);
         nnzs_row_A_chgs->append_to_back(1, 0);
      }
   }
   else {
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bounds).append_to_back(source_node, linking, 1, lhs);
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bounds).append_to_back(source_node, linking, 1, rhs);

      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bound_indicators).append_to_back(source_node, linking, 1, lhs != INF_NEG);
      dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bound_indicators).append_to_back(source_node, linking, 1, rhs != INF_POS);

      dynamic_cast<DistributedVector<int>&>(*nnzs_row_C).append_to_back(source_node, linking, 1, nnz);

      actmax_ineq_part->append_to_back(source_node, linking, 1, 0.0);
      actmin_ineq_part->append_to_back(source_node, linking, 1, 0.0);
      actmax_ineq_ubndd->append_to_back(source_node, linking, 1, 0.0);
      actmin_ineq_ubndd->append_to_back(source_node, linking, 1, 0.0);
      /* Set in compute_row_activity. */
      ineq_marked_for_propagation->append_to_back(source_node, linking, 1, PROPAGATES_NONE);

      if (linking) {
         actmin_ineq_chgs->append_to_back(1, 0.0);
         actmax_ineq_chgs->append_to_back(1, 0.0);

         actmin_ineq_ubndd_chgs->append_to_back(1, 0);
         actmax_ineq_ubndd_chgs->append_to_back(1, 0);

         bound_chgs_C->append_to_back(1, 0);
         nnzs_row_C_chgs->append_to_back(1, 0);
      }
   }

   assert(irow_source != -1);
   const ROW_INDEX new_row(target_system, source_row.node(), irow_target, source_row.is_linking_row());
   compute_row_activity(new_row);

   return new_row;
}

/** Append alpha * irow in source_block to target_block. Returns index of appended row in target block.
 * Both blocks need to have the same column length.
 *
 * The 'buffer_nonzero_changes' flag controls whether non-zero column changes caused by the removal of local rows get buffered or not.
 */
int PresolveData::append_row_to_block(
      const BLOCK_INDEX& target_block, const BLOCK_INDEX& source_block, int irow, double alpha) {
   assert(getSparseGenMatrix(target_block)->n_columns() == getSparseGenMatrix(source_block)->n_columns());

   const auto& source_mat = getSparseGenMatrix(source_block)->getStorageDynamic();
   const auto& row_ptr = source_mat.getRowPtr(irow);

   return append_row_to_block(target_block, source_mat.get_coef() + row_ptr.start, source_mat.get_idx() + row_ptr.start, row_ptr.end - row_ptr.start,
         alpha);
}

/** Append alpha * val, idx, and nnz to the matrix specified by block. If nnz = 0, require val = idx = nullptr and append an empty row. Returns
 * index of appended row in block.
 *
 * The 'buffer_nonzero_changes' flag controls whether non-zero column changes caused by the removal of local rows get buffered or not.
 */
int PresolveData::append_row_to_block(const BLOCK_INDEX& block, const double* val, const int* idx, int nnz, double alpha) {
   assert_if_then(val == nullptr || idx == nullptr, nnz == 0);

   SparseMatrix* mat = getSparseGenMatrix(block);
   assert(mat != nullptr);

   /* Change non-zero counters and mark the columns modified. */
   for (int inz = 0; inz < nnz; ++inz) {
      const int j_col = idx[inz];
      const auto col_modified = block.col_from_block(j_col);

      if (postsolver)
         postsolver->notifyColModified(col_modified);
      increaseNnzCounterColumnBy(col_modified, 1, block.node() == -1);
   }

   return mat->append_row(val, idx, nnz, alpha);
}

bool PresolveData::verifyActivities() const {
   assert(!outdated_activities);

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

   recompute_activities(SystemType::EQUALITY_SYSTEM, false, *actmin_eq_part_new, *actmax_eq_part_new, *actmin_eq_ubndd_new, *actmax_eq_ubndd_new);
   recompute_activities(
         SystemType::INEQUALITY_SYSTEM, false, *actmin_ineq_part_new, *actmax_ineq_part_new, *actmin_ineq_ubndd_new, *actmax_ineq_ubndd_new);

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
   std::unique_ptr<DistributedVector<int> > nnzs_col_new(dynamic_cast<DistributedVector<int>*>(nnzs_col->clone()));
   std::unique_ptr<DistributedVector<int> > nnzs_row_A_new(dynamic_cast<DistributedVector<int>*>(nnzs_row_A->clone()));
   std::unique_ptr<DistributedVector<int> > nnzs_row_C_new(dynamic_cast<DistributedVector<int>*>(nnzs_row_C->clone()));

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

   const DistributedMatrix& matrix = getSystemMatrix(SystemType::EQUALITY_SYSTEM);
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

/** Change the row activity given a coeficient change from coef_old to coef_new (and col \in [lb, ub]).
 *
 * @note Adjusts unbounded counters in case coef_old == 0.0 or coef_new == 0.0.
 * @note If row is a linking row and col is a linking column, these changes do not get buffered in the changes arrays. Only changes from local columns
 * to linking rows get buffered. */
void PresolveData::adjust_row_activity_from_coef_change(const ROW_INDEX& row, const COL_INDEX& col, double coef_old, double coef_new) {
   assert(!row.is_empty());
   assert(!col.is_empty());

   if (coef_old == coef_new)
      return;

   const bool local_linking_row = (row.is_linking_row() && !col.is_linking_col());
   const auto [lb, ub] = get_bounds(col);

   double actmax_change = 0.0;
   double actmin_change = 0.0;

   int actmax_unbounded_change = 0;
   int actmin_unbounded_change = 0;

   /* Remove coef_old's contribution to the activity. */
   if (0.0 < coef_old) {
      if (ub != INF_POS)
         actmax_change -= coef_old * ub;
      else {
         actmax_unbounded_change -= 1;
      }

      if (lb != INF_NEG)
         actmin_change -= coef_old * lb;
      else {
         actmin_unbounded_change -= 1;
      }
   }
   else if (coef_old < 0.0) {
      if (lb != INF_NEG)
         actmax_change -= coef_old * lb;
      else {
         actmax_unbounded_change -= 1;
      }

      if (ub != INF_POS)
         actmin_change -= coef_old * ub;
      else {
         actmin_unbounded_change -= 1;
      }
   }

   /* Add coef_new's contribution to the activity. */
   if (0.0 < coef_new) {
      if (ub != INF_POS)
         actmax_change += coef_new * ub;
      else {
         actmax_unbounded_change += 1;
      }

      if (lb != INF_NEG)
         actmin_change += coef_new * lb;
      else {
         actmin_unbounded_change += 1;
      }
   }
   else if (coef_new < 0.0) {
      if (lb != INF_NEG)
         actmax_change += coef_new * lb;
      else {
         actmax_unbounded_change += 1;
      }

      if (ub != INF_POS)
         actmin_change += coef_new * ub;
      else {
         actmin_unbounded_change += 1;
      }
   }

   if (local_linking_row) {
      outdated_activities = true;
      auto& actmax = presol_get_linkrow_maxact_changes(row);
      auto& actmin = presol_get_linkrow_minact_changes(row);
      actmax += actmax_change;
      actmin += actmin_change;

      auto& actmax_unbounded = presol_get_linkrow_maxact_unbounded_changes(row);
      auto& actmin_unbounded = presol_get_linkrow_minact_unbounded_changes(row);
      actmax_unbounded += actmax_unbounded_change;
      actmin_unbounded += actmin_unbounded_change;
   }
   else {
      auto& actmax = presol_get_row_maxact(row);
      auto& actmin = presol_get_row_minact(row);
      actmax += actmax_change;
      actmin += actmin_change;

      auto& actmax_unbounded = presol_get_row_maxact_unbounded(row);
      auto& actmin_unbounded = presol_get_row_minact_unbounded(row);
      actmax_unbounded += actmax_unbounded_change;
      actmin_unbounded += actmin_unbounded_change;
   }

   if (track_row && tracked_row == row) {
      auto [minact_new, maxact_new, min_unbounded_new, max_unbounded_new] = getRowActivities(row);
      std::cout << "TRACKING_ROW: coefficent of " << col << " changed from " << coef_old << " to " << coef_new
                << "; activities changed to [min,max]=[" << minact_new << "," << maxact_new << "] with unbounded counters [" << min_unbounded_new
                << "," << max_unbounded_new << "]\n";
   }
}

/** Goes through given column and adjusts row activities according to the given bound change.
 *
 * If col is a process local (non-linking) column, then activity and unbounded changes in linking rows get buffered and outdated_activities is set to
 * true. The updated activites and unbounded counters can synchronized by calling 'allreduceAndApplyLinkingRowActivities'.
 *
 * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
 */
void PresolveData::updateRowActivities(
      const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type, std::queue<ROW_INDEX>* propagation_queue) {
   assert(!col.is_empty());

   /* if the bound hasn't changed, then nothing needs to be updated; second check is for INF = INF */
   if (PIPSisEQ(old_bound, new_bound) || old_bound == new_bound)
      return;

   if (track_col && tracked_col == col) {
      std::cout << "TRACKING_COLUMN: " << col << " gets it's activities updated\n";
      std::cout << "\t " << type << " bound changed from " << old_bound << " to " << new_bound
                << "\n";
   }

   /* if node == -1 go through all linking var blocks of both systems */
   if (col.is_linking_col()) {
      /* B0 and D0 block */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1), col, new_bound, old_bound, type, propagation_queue);
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1), col, new_bound, old_bound, type, propagation_queue);

      /* Bl0 and Dl0 */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1), col, new_bound, old_bound, type, propagation_queue);
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1), col, new_bound, old_bound, type, propagation_queue);

      for (int child = 0; child < nChildren; ++child) {
         /* Ai and Ci */
         updateRowActivitiesBlock(
               BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, child), col, new_bound, old_bound, type, propagation_queue);
         updateRowActivitiesBlock(
               BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, child), col, new_bound, old_bound, type, propagation_queue);
      }
   }
   else {
      /* Bmat, Blmat */
      /* Bmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col, new_bound, old_bound, type, propagation_queue);

      /* Blmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), col, new_bound, old_bound, type, propagation_queue);

      /* Dmat Dlmat */

      /* Dmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col, new_bound, old_bound, type, propagation_queue);

      /* Dlmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), col, new_bound, old_bound, type, propagation_queue);
   }
}

/** Goes through given column in block and adjusts row activities according to the given bound change. If block is part of the linking rows and
 * column not a linking variable, outdated_activities potential changes get buffered and outdated_activities is set to true.
 *
 * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
 */
void PresolveData::updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type,
      std::queue<ROW_INDEX>* propagation_queue) {
   assert(!col.is_empty());
   /* Dummies do not adjust anything, */
   if (nodeIsDummy(block.node()))
      return;

   /* Changes from linking columns in linking rows do not get buffered. Changes from local column to linking rows always get buffered. */
   const bool is_local_linking_block = block.block_type() == BlockType::BL_MAT && !col.is_linking_col();
   const bool is_equality = block.system_type() == SystemType::EQUALITY_SYSTEM;

   DenseVector<int>& marked_for_propagation = is_equality ? getSimpleVecFromRowStochVec(*eq_marked_for_propagation, block)
                                                          : getSimpleVecFromRowStochVec(*ineq_marked_for_propagation, block);

   /* If this is a change to a linking row caused by a local column, always buffer the changes. If the linking row change is caused by a linking
    column, only buffer the changes if buffer_linking_col_changes is true. */
   if (is_local_linking_block) {
      DenseVector<int>& actmax_unbounded = is_equality ? *actmax_eq_ubndd_chgs : *actmax_ineq_ubndd_chgs;
      DenseVector<int>& actmin_unbounded = is_equality ? *actmin_eq_ubndd_chgs : *actmin_ineq_ubndd_chgs;
      DenseVector<double>& actmax = is_equality ? *actmax_eq_chgs : *actmax_ineq_chgs;
      DenseVector<double>& actmin = is_equality ? *actmin_eq_chgs : *actmin_ineq_chgs;

      bool updated = updateRowActivitiesBlock(
            block, col, new_bound, old_bound, type, actmin, actmax, actmin_unbounded, actmax_unbounded, marked_for_propagation, propagation_queue);
      if (updated)
         outdated_activities = true;
   }
   else {
      DenseVector<int>& actmax_unbounded =
            is_equality ? getSimpleVecFromRowStochVec(*actmax_eq_ubndd, block) : getSimpleVecFromRowStochVec(*actmax_ineq_ubndd, block);
      DenseVector<int>& actmin_unbounded =
            is_equality ? getSimpleVecFromRowStochVec(*actmin_eq_ubndd, block) : getSimpleVecFromRowStochVec(*actmin_ineq_ubndd, block);
      DenseVector<double>& actmax =
            is_equality ? getSimpleVecFromRowStochVec(*actmax_eq_part, block) : getSimpleVecFromRowStochVec(*actmax_ineq_part, block);
      DenseVector<double>& actmin =
            is_equality ? getSimpleVecFromRowStochVec(*actmin_eq_part, block) : getSimpleVecFromRowStochVec(*actmin_ineq_part, block);

      updateRowActivitiesBlock(
            block, col, new_bound, old_bound, type, actmin, actmax, actmin_unbounded, actmax_unbounded, marked_for_propagation, propagation_queue);
   }
}

/** Goes through given column in block and adds the changes to the row activities to the given arrays. Returns whether anything has been updated.
 * Marks affected rows for propagation.
 *
 * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
 */
bool PresolveData::updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type,
      DenseVector<double>& actmin, DenseVector<double>& actmax, DenseVector<int>& actmin_unbounded, DenseVector<int>& actmax_unbounded,
      DenseVector<int>& marked_for_propagation, std::queue<ROW_INDEX>* propagation_queue) {
   bool updated = false;

   /* Dummies do not adjust anything, */
   if (nodeIsDummy(block.node()))
      return updated;

   if (new_bound == old_bound)
      return updated;

   const SparseStorageDynamic& mat_transp = getSparseGenMatrix(block)->getStorageDynamicTransposed();
   assert(col.index() < mat_transp.n_rows());

   for (int64_t inz = mat_transp.getRowPtr(col.index()).start; inz < mat_transp.getRowPtr(col.index()).end; ++inz) {
      const int row = mat_transp.get_idx(inz);
      const double coef = mat_transp.get_coef(inz);

      assert(!PIPSisZero(coef));
      updated = true;

      if (0.0 < coef) {
         /* Either actmin or actmax contains coef * old_bound which needs to be replaced by coef * new_bound. */
         auto& act_row = (type == BoundChangeType::LOWER) ? actmin[row] : actmax[row];
         auto& act_unbounded_row = (type == BoundChangeType::LOWER) ? actmin_unbounded[row] : actmax_unbounded[row];

         /* Remove the old bound contribution from the row activity. */
         if (old_bound == INF_NEG || old_bound == INF_POS)
            act_unbounded_row -= 1;
         else
            act_row -= old_bound * coef;

         if (new_bound == INF_NEG || new_bound == INF_POS)
            act_unbounded_row += 1;
         else
            act_row += new_bound * coef;

         /* Only push the row if it has not yet been marked for propagation. */
         if (propagation_queue && propagates_none(marked_for_propagation[row])) {
            propagation_queue->push(block.row_from_block(row));
         }

         /* Mark the changed activity for propagation. */
         if (type == BoundChangeType::LOWER)
            propagation_set_actmin(marked_for_propagation[row]);
         else
            propagation_set_actmax(marked_for_propagation[row]);
      }
      else {
         /* Either actmin or actmax contains coef * old_bound which needs to be replaced by coef * new_bound. */
         auto& act_row = (type == BoundChangeType::LOWER) ? actmax[row] : actmin[row];
         auto& act_unbounded_row = (type == BoundChangeType::LOWER) ? actmax_unbounded[row] : actmin_unbounded[row];

         /* Remove the old bound contribution from the row activity. */
         if (old_bound == INF_NEG || old_bound == INF_POS)
            act_unbounded_row -= 1;
         else
            act_row -= old_bound * coef;

         if (new_bound == INF_NEG || new_bound == INF_POS)
            act_unbounded_row += 1;
         else
            act_row += new_bound * coef;

         /* Only push the row if it has not yet been marked for propagation. */
         if (propagation_queue && propagates_none(marked_for_propagation[row])) {
            propagation_queue->push(block.row_from_block(row));
         }

         /* Mark the changed activity for propagation. */
         if (type == BoundChangeType::LOWER)
            propagation_set_actmin(marked_for_propagation[row]);
         else
            propagation_set_actmax(marked_for_propagation[row]);
      }
   }

   if (track_row) {
      const int row_node = block.block_type() == BlockType::BL_MAT ? -1 : block.node();
      const bool is_linking_row = block.block_type() == BlockType::BL_MAT;

      /* The tracked row potentially lies in this block. */
      if (tracked_row.system_type() == block.system_type() && tracked_row.node() == row_node && tracked_row.is_linking_row() == is_linking_row) {
         /* Check whether column has a non-zero in the tracked row. */
         for (int64_t inz = mat_transp.getRowPtr(col.index()).start; inz < mat_transp.getRowPtr(col.index()).end; ++inz) {
            const int row = mat_transp.get_idx(inz);

            if (row != tracked_row.index())
               continue;

            auto [minact_new, maxact_new, min_unbounded_new, max_unbounded_new] = getRowActivities(tracked_row);

            std::cout << "TRACKING_ROW: " << col << " changed " << type << " bound from " << old_bound
                      << " to " << new_bound << "; activities changed to [min,max]=[" << minact_new << "," << maxact_new << "] with unbounded counters ["
                      << min_unbounded_new << "," << max_unbounded_new << "]\n";
         }
      }
   }

   return updated;
}

/** Mark the linking variable bounds as outdated. Setting this, will make a subsequent call to allreduceLinkingVarBounds min/max the linking
 * variable bound arrays over all processes and set the tightest lower and upper bounds as the new linking variable bounds.
 * Bounds communicated this way can only get tighter, communicating a bound lifting/increase is not possible. */
void PresolveData::mark_linking_var_bounds_outdated() {
   outdated_linking_var_bounds = true;
}

/** Returns {min_activity, max_activity, min_unbounded, max_unbounded} for given row; min/max_activity are +-INF if there are at least 2 unbounded
 * columns in the respective direction. If with_buffered_changes = false, then the current linking row activites do not contain the locally buffered
 * changes. */
std::tuple<double, double, int, int> PresolveData::getRowActivities(const ROW_INDEX& row, bool with_buffered_changes) const {
   assert(!row.is_empty());
   assert(!nodeIsDummy(row.node()));

   auto max_ubndd = presol_get_row_maxact_unbounded(row);
   auto min_ubndd = presol_get_row_minact_unbounded(row);

   auto max_act = presol_get_row_maxact(row);
   auto min_act = presol_get_row_minact(row);

   if (with_buffered_changes && row.is_linking_row()) {
      max_ubndd += presol_get_linkrow_maxact_unbounded_changes(row);
      min_ubndd += presol_get_linkrow_minact_unbounded_changes(row);
      max_act += presol_get_linkrow_maxact_changes(row);
      min_act += presol_get_linkrow_minact_changes(row);
   }

   return {min_act, max_act, min_ubndd, max_ubndd};
}

int PresolveData::n_linking_rows(SystemType system_type) const {
   if (system_type == SystemType::EQUALITY_SYSTEM)
      return nnzs_row_A_chgs->length();
   else
      return nnzs_row_C_chgs->length();
}

int PresolveData::n_linking_vars() const {
   return nnzs_col_chgs->length();
}

/** returns the objective coefficient for the given column; includes local changes */
double PresolveData::get_objective(const COL_INDEX& col) const {
   return col.is_linking_col() ? presol_get_column_objective(col) + presol_get_linkcol_obj_changes(col) : presol_get_column_objective(col);
}

/** Returns {lhs, rhs} the lower and upper bound of any row. Returns lhs == rhs for equality rows.
 * @note adds the current bound_chgs buffers to the returned bounds.
 * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
 */
std::pair<double,double> PresolveData::get_bounds(const ROW_INDEX& row, bool with_buffered_changes) const {
   assert(!row.is_empty());

   double lhs, rhs;

   if (row.is_equality()) {
      rhs = presol_get_eq_rhs(row);

      if (with_buffered_changes && row.is_linking_row() && outdated_lhsrhs) {
         rhs += (*bound_chgs_A)[row.index()];
      }

      lhs = rhs;
      assert(std::fabs(rhs) != INF_POS);
   }
   else {
      rhs = presol_get_ineq_rhs(row);
      lhs = presol_get_ineq_lhs(row);

      if (with_buffered_changes && row.is_linking_row() && outdated_lhsrhs) {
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
std::pair<int, int> PresolveData::get_bound_indicators(const ROW_INDEX& row) const {
   assert(!row.is_empty());

   if (row.is_equality())
      return std::make_pair(1,1);
   else
      return std::make_pair(presol_get_ineq_lhs_ind(row), presol_get_ineq_rhs_ind(row));
}

/** return the propagation status vector for a given block */
const DenseVector<int>& PresolveData::get_row_propagation_status(const BLOCK_INDEX& block) const {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*eq_marked_for_propagation, block);
   else
      return getSimpleVecFromRowStochVec(*ineq_marked_for_propagation, block);
}

/** return the propagation status for a given row */
int PresolveData::get_row_propagation_status(const ROW_INDEX& row) const {
   return presol_get_row_propagates(row);
}

/** reset the propagation status for a given row */
void PresolveData::reset_row_propagation_status(const ROW_INDEX& row) {
   propagation_reset(presol_get_row_propagates(row));
}

/** Returns the lhs vector for the given row block. */
const DenseVector<double>& PresolveData::get_left_hand_sides(const BLOCK_INDEX& block) const {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*presProb->equality_rhs, block);
   else
      return getSimpleVecFromRowStochVec(*presProb->inequality_lower_bounds, block);
}

/** Returns the rhs vector for the given row block. */
const DenseVector<double>& PresolveData::get_right_hand_sides(const BLOCK_INDEX& block) const {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*presProb->equality_rhs, block);
   else
      return getSimpleVecFromRowStochVec(*presProb->inequality_upper_bounds, block);
}

/** Returns the lower bounds vector for the given column block. */
const DenseVector<double>& PresolveData::get_lower_bounds(const BLOCK_INDEX& block) const {
   return getSimpleVecFromColStochVec(*presProb->primal_lower_bounds, block);
}

/** Returns the upper bounds vector for the given column block. */
const DenseVector<double>& PresolveData::get_upper_bounds(const BLOCK_INDEX& block) const {
   return getSimpleVecFromColStochVec(*presProb->primal_upper_bounds, block);
}

/** Returns the objective vector for the given column block. */
const DenseVector<double>& PresolveData::get_objective(const BLOCK_INDEX& block) const {
   return getSimpleVecFromColStochVec(*presProb->objective_gradient, block);
}

/** Returns the non-zero vector for the given column block. */
const DenseVector<int>& PresolveData::get_nnz_col(int node) const {
   return getSimpleVecFromColStochVec(*nnzs_col, node);
}

/** Returns the non-zero vector for the given column block. */
const DenseVector<int>& PresolveData::get_nnz_row(const BLOCK_INDEX& block) const {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*nnzs_row_A, block);
   else
      return getSimpleVecFromRowStochVec(*nnzs_row_C, block);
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

/** returns the upper and lower bound indicators for any column. */
std::pair<int, int> PresolveData::get_bound_indicators(const COL_INDEX& col) {
   assert(!col.is_empty());

   return std::make_pair(presol_has_column_lb(col), presol_has_column_ub(col));
}

/** Fix a column to value and remove it from the problem.
 *
 * If a linking variable is fixed, the caller needs to make sure that all processes fix this column to the same value at some point.
 *
 * If the column is a local column the objective offset changes and non-zero, lhs/rhs, and activity changes potentially occurring in linking rows
 * are buffered and outdated_nnzs, outdated_lhsrhs, and outdated_activities are set.
 *
 * The method assumes that the postsolver has been notified of the removal of the column and asserts was_removed(col).
 *
 * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column
 * is actually being permuted. In that case, we call both, fix_column and append_col with update_row_data == false to not unnecessarily trigger an
 * update of row activites/non-zeros.
 *
 * If singleton_queue is given, appends newly created singleton rows to it.
 */
void PresolveData::fix_column(
      const COL_INDEX& col, double value, bool& infeasible, bool force_fixing, bool update_row_data, std::queue<ROW_INDEX>* singleton_queue) {
   assert(!col.is_empty());
   assert(was_removed(col));
   assert(INF_NEG < value && value < INF_POS);
   infeasible = false;

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: " << col << " is being fixed to " << value << "\n";

   if (!force_fixing)
      checkBoundsInfeasible(col, value, value, infeasible);

   if (infeasible)
      return;

   /* Mark affected rows for propagation only if value differs from the column's bounds. If it does not, then there should be no potential for
    * tighter propagation as the righ/left hand sides are adjusted as well. */
   const bool affected_rows_propagate =
         update_row_data && (!PIPSisEQ(presol_get_column_lb(col), value) || !PIPSisEQ(presol_get_column_ub(col), value));
   postsolver->notifyColModified(col);

   /* Count the column fixation in the presolve statistics. Linking columns need to be fixed by all processes at some point. We count the actual
    * fixing only on rank 0. */
   if (!col.is_linking_col() || my_rank == 0) {
      ++statistics_local.num_cols_fixed;
   }

   if (col.is_linking_col()) {
      /* B0 and D0 */
      fix_column_in_block(
            col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1), value, update_row_data, affected_rows_propagate, singleton_queue);
      fix_column_in_block(
            col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1), value, update_row_data, affected_rows_propagate, singleton_queue);

      /* Bl0 and Dl0 */
      fix_column_in_block(
            col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1), value, update_row_data, affected_rows_propagate, singleton_queue);
      fix_column_in_block(
            col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1), value, update_row_data, affected_rows_propagate, singleton_queue);

      for (int i = 0; i < nChildren; ++i) {
         /* Ai and Ci */
         fix_column_in_block(
               col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, i), value, update_row_data, affected_rows_propagate, singleton_queue);
         fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, i), value, update_row_data, affected_rows_propagate,
               singleton_queue);
      }
   }
   else {
      /* Bi and Di block */
      fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node()), value, update_row_data,
            affected_rows_propagate, singleton_queue);
      fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()), value, update_row_data,
            affected_rows_propagate, singleton_queue);

      /* Bli and Dli */
      fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), value, update_row_data,
            affected_rows_propagate, singleton_queue);
      fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), value, update_row_data,
            affected_rows_propagate, singleton_queue);
   }

   /* Adjust objective */
   double& objective = presol_get_column_objective(col);
   if (col.is_linking_col())
      presProb->objective_constant += objective * value;
   else
      obj_offset_chgs += objective * value;
   objective = 0.0;

   /* Column is now empty */
   presol_get_column_nnz(col) = 0;

   presol_get_column_lb(col) = INF_NEG;
   presol_get_column_ub(col) = INF_POS;
   presol_has_column_lb(col) = 0.0;
   presol_has_column_ub(col) = 0.0;

   /* Zero the column changes arrays. */
   if (col.is_linking_col()) {
      presol_get_linkcol_nnz_changes(col) = 0;
      presol_get_linkcol_obj_changes(col) = 0.0;
   }
}

/** Block method for fix_column(). Generally, non-zero changes and lhs/rhs changes and row activity changes are buffered for changes to linking
 * columns from local Ai blocks and changes to linking rows from local Bli blocks.
 *
 * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column
 * is actually being permuted. In that case, we call both, fix_column_in_block and append_col_to_block for two blocks of the same block-row with
 * update_row_data == false to not unnecessarily trigger an update of row activites/non-zeros.
 *
 * If affected_rows_propagate == true, affected rows are marked for propagation (!update_row_data => !affected_rows_propagate).
 */
void PresolveData::fix_column_in_block(const COL_INDEX& col, const BLOCK_INDEX& block, double value, bool update_row_data,
      bool affected_rows_propagate, std::queue<ROW_INDEX>* singleton_queue) {
   assert_if_then(!update_row_data, !affected_rows_propagate);

   /* Skip dummies. */
   if (nodeIsDummy(block.node()))
      return;

   if (block.block_type() == BlockType::BL_MAT && !hasLinking(block.system_type()))
      return;

   const SparseStorageDynamic& matrix_transp = getSparseGenMatrix(block)->getStorageDynamicTransposed();

   assert(col.index() < matrix_transp.n_rows());

   /* Iterate the column and adjust all affected row non-zero counters, activities, and lhs/rhs values. */
   for (int64_t inz = matrix_transp.getRowPtr(col.index()).start; inz < matrix_transp.getRowPtr(col.index()).end; inz++) {
      const auto row = block.row_from_block(matrix_transp.get_idx(inz));
      const double coef = matrix_transp.get_coef(inz);

      if (track_row && tracked_row == row)
         std::cout << "TRACKING_ROW: " << col << " fixed to " << value << " in " << row << "\n";

      /* remove the entry, adjust activity and row counters and rhs/lhs */
      postsolver->notifyRowModified(row);

      if (update_row_data) {
         /* Changes are buffered for changes in linking rows coming from columns in local B/Dl_i. */
         const bool do_not_buffer_changes = (block.block_type() != BlockType::BL_MAT) || (block.node() == -1);

         reduceNnzCounterRowBy(row, 1, do_not_buffer_changes);
         adjustMatrixRhsLhsBy(row, -coef * value, do_not_buffer_changes);

         if (affected_rows_propagate) {
            auto& row_propagation_status = presol_get_row_propagates(row);
            if (presol_has_row_lhs(row)) {
               propagation_set_actmin(row_propagation_status);
            }
            if (presol_has_row_rhs(row)) {
               propagation_set_actmax(row_propagation_status);
            }
         }

         /* Ignore buffered changes for the singleton_queue as these are unreliable and not synchronized. */
         if (singleton_queue != nullptr && do_not_buffer_changes && get_nnz(row) == 1) {
            singleton_queue->push(row);
         }

         /* Adjust row activity from deletion buffers changes made by local parts of linking rows only. */
         adjust_row_activity_from_coef_change(row, col, coef, 0.0);
      }

      if (track_row && tracked_row == row) {
         writeRowLocalToStreamDense(std::cout, row);

         const auto [act_min, act_max, act_min_unbounded, act_max_unbounded] = getRowActivities(row);
         std::cout << "TRACKING_ROW: New activities [" << act_min << "," << act_max << "]; unbounded counters [" << act_min_unbounded << ","
                   << act_max_unbounded << "]\n";
      }
   }
   /* After adjusting activities and non-zero counters, delete colum in the matrix and its transposed. */
   getSparseGenMatrix(block)->clear_column(col.index());
}

/** removes a column from the problem
 *
 * This method performs a fixing of a variable to zero. However, there is no check to ensure that 0.0 is within the variable bounds. This check is not
 * required because the column is being fixed in order to remove it from the problem.
 *
 * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column is
 * actually being permuted.
 */
void PresolveData::remove_column(const COL_INDEX& col, bool update_row_data) {
   assert(!col.is_empty());
   assert(was_removed(col));

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: removing " << col << " from the problem.\n";

   /* The statistics object is updated inside fix_column. */

   bool infeasible;
   fix_column(col, 0.0, infeasible, true, update_row_data);
}

/** Given a local column only appearing in inequality rows, append it to C_i Dl_0 for i == row_node. Returns index of the newly appended column.
 *
 * All processes must call this method simultaneously. Only one process must call this method with row_node != -1 and non-empty C_i arrays, e.g. only
 * one process calls this method with val_c != nullptr and idx_c != nullptr. All other data must be the same for each calling process.
 *
 * The linking part of the column must not be empty, e.g., nnz_dl > 0.
 *
 * Setting update_row_data to false will append the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the
 * column is actually being permuted. In that case, we call both, fix_column and append_col with update_row_data == false to not unnecessarily
 * trigger an update of row activities/non-zeros.
 */
COL_INDEX PresolveData::append_ineq_column_to_linking_columns(int row_node, const double* val_c, const int* idx_c, int nnz_c, const double* val_dl,
      const int* idx_dl, int nnz_dl, double lb, double ub, double cost, bool update_row_data) {
   assert(nnz_dl > 0);
   assert(PIPS_MPIgetSum(static_cast<int>(row_node != -1)) == 1);
   assert(PIPS_MPIgetSum(static_cast<int>(val_c != nullptr)) == 1);
   assert(PIPS_MPIgetSum(static_cast<int>(idx_c != nullptr)) == 1);
   assert(PIPS_MPIisValueEqual(nnz_c) == 1);

   assert(val_dl != nullptr && idx_dl != nullptr);

   /* Update the presolve statistics.This column becomes a linking column, only count the change on rank 0. */
   if (my_rank == 0) {
      ++statistics_local.num_cols_added;
   }

   /* Extend the problem data: [lb, ub] and cost. We need to modify the problem first as append_col_to_block will update row activities using the new
    * column's bounds. */
   dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bounds).append_to_back(-1, false, 1, lb);
   dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bounds).append_to_back(-1, false, 1, ub);

   dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bound_indicators).append_to_back(-1, false, 1, lb != INF_NEG);
   dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bound_indicators).append_to_back(-1, false, 1, ub != INF_POS);

   dynamic_cast<DistributedVector<double>&>(*presProb->objective_gradient).append_to_back(-1, false, 1, cost);

   extend_q_matrix_by_new_variables(-1, 1);

   /* Append empty column to B_MAT in the EQUALITY_SYSTEM. */
   BLOCK_INDEX b_mat(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1);
   const int new_col_index = append_col_to_block(b_mat, nullptr, nullptr, 0, update_row_data);

   /* Append empty column to BL_MAT in the EQUALITY_SYSTEM. */
   BLOCK_INDEX bl_mat(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1);
   append_col_to_block(bl_mat, nullptr, nullptr, 0, update_row_data);

   /* Append empty column to B_MAT in the INEQUALITY_SYSTEM. */
   BLOCK_INDEX d_mat(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1);
   append_col_to_block(d_mat, nullptr, nullptr, 0, update_row_data);

   /* Append dl part to BL_MAT in the INEQUALITY_SYSTEM. */
   BLOCK_INDEX dl_mat(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1);
   append_col_to_block(dl_mat, val_dl, idx_dl, nnz_dl, update_row_data);

   /* Append empty columns to all A_MAT in the systems. */
   for (int node = 0; node < nChildren; ++node) {
      if (!nodeIsDummy(node)) {
         BLOCK_INDEX a_mat(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
         BLOCK_INDEX c_mat(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node);

         append_col_to_block(a_mat, nullptr, nullptr, 0, update_row_data);

         if (node == row_node) {
            /* Append the non-empty A_i mat. */
            append_col_to_block(c_mat, val_c, idx_c, val_c != nullptr ? nnz_c : 0, update_row_data);
         }
         else {
            /* Append empty column. */
            append_col_to_block(c_mat, nullptr, nullptr, 0, update_row_data);
         }
      }
   }

   /* Now, extend the vector data. Affected arrays are the nonzeros and bound implied by arrays. */
   nnzs_col->append_to_back(-1, false, 1, nnz_c + nnz_dl);

   upper_bound_implied_by_system->append_to_back(-1, false, 1, -10);
   lower_bound_implied_by_row->append_to_back(-1, false, 1, -10);
   lower_bound_implied_by_node->append_to_back(-1, false, 1, -10);

   lower_bound_implied_by_system->append_to_back(-1, false, 1, -10);
   upper_bound_implied_by_row->append_to_back(-1, false, 1, -10);
   upper_bound_implied_by_node->append_to_back(-1, false, 1, -10);

   /* Extend the buffer arrays for linking columns. */
   nnzs_col_chgs->append_to_back(1, 0);
   objective_vec_chgs->append_to_back(1, 0.0);

   return COL_INDEX(-1, new_col_index);
}

/** Given a local column, append it to [B^T | Bl^T | D^T | Dl^T ]^T of the specified node. Returns index of the newly appended column. The column
 * cannot be fully empty and at least one of nnz_b/nnz_d must be > 0; else it should actually be moved to B/Dl0 (see permutation presolver).
 *
 * If node == -1, then nnz_b + nnz_d must be 0 (val_b/d etc. are ignored in this case) and the column is appended to B/Dl0 (all A/Ci are empty).
 *
 * Setting update_row_data to false will append the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the
 * column is actually being permuted. In that case, we call both, fix_column and append_col with update_row_data == false to not unnecessarily
 * trigger an update of row activities/non-zeros.
 */
COL_INDEX PresolveData::append_column(int node, const double* val_b, const int* idx_b, int nnz_b, const double* val_bl, const int* idx_bl, int nnz_bl,
      const double* val_d, const int* idx_d, int nnz_d, const double* val_dl, const int* idx_dl, int nnz_dl, double lb, double ub, double cost,
      bool update_row_data) {

   assert_if_then_else(node == -1, nnz_b + nnz_d == 0, nnz_b + nnz_d > 0);
   assert_if_then(nnz_b != 0, val_b != nullptr && idx_b != nullptr);
   assert_if_then(nnz_d != 0, val_d != nullptr && idx_d != nullptr);

   assert_if_then(nnz_bl != 0, val_bl != nullptr && idx_bl != nullptr);
   assert_if_then(nnz_dl != 0, val_dl != nullptr && idx_dl != nullptr);

   /* Update the presolve statistics. If this column get appended to node == -1, so becomes a linking column, only count the change on rank 0. */
   if (node != -1 || my_rank == 0) {
      ++statistics_local.num_cols_added;
   }

   /* Extend the problem data: [lb, ub] and cost. We need to modify the problem first as append_col_to_block will update row activities using the new
    * column's bounds. */
   dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bounds).append_to_back(node, false, 1, lb);
   dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bounds).append_to_back(node, false, 1, ub);

   dynamic_cast<DistributedVector<double>&>(*presProb->primal_lower_bound_indicators).append_to_back(node, false, 1, lb != INF_NEG);
   dynamic_cast<DistributedVector<double>&>(*presProb->primal_upper_bound_indicators).append_to_back(node, false, 1, ub != INF_POS);

   dynamic_cast<DistributedVector<double>&>(*presProb->objective_gradient).append_to_back(node, false, 1, cost);

   extend_q_matrix_by_new_variables(node, 1);

   /* Append b part to B_MAT in the EQUALITY_SYSTEM. */
   BLOCK_INDEX b_mat(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
   const int new_col_index = append_col_to_block(b_mat, val_b, idx_b, nnz_b, update_row_data);

   /* Append bl part to BL_MAT in the EQUALITY_SYSTEM. */
   BLOCK_INDEX bl_mat(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node);
   append_col_to_block(bl_mat, val_bl, idx_bl, nnz_bl, update_row_data);

   /* Append d part to B_MAT in the INEQUALITY_SYSTEM. */
   BLOCK_INDEX d_mat(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node);
   append_col_to_block(d_mat, val_d, idx_d, nnz_d, update_row_data);

   /* Append dl part to BL_MAT in the INEQUALITY_SYSTEM. */
   BLOCK_INDEX dl_mat(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node);
   append_col_to_block(dl_mat, val_dl, idx_dl, nnz_dl, update_row_data);

   if (node == -1) {
      /* Append empty columns to all A_MAT in the systems. */
      for (int node = 0; node < nChildren; ++node) {
         if (!nodeIsDummy(node)) {
            BLOCK_INDEX a_mat(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
            BLOCK_INDEX c_mat(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node);

            append_col_to_block(a_mat, nullptr, nullptr, 0, update_row_data);
            append_col_to_block(c_mat, nullptr, nullptr, 0, update_row_data);
         }
      }
   }

   /* Now, extend the vector data. Affected arrays are the nonzeros and bound implied by arrays. */
   nnzs_col->append_to_back(node, false, 1, nnz_b + nnz_d + nnz_bl + nnz_dl);

   upper_bound_implied_by_system->append_to_back(node, false, 1, -10);
   lower_bound_implied_by_row->append_to_back(node, false, 1, -10);
   lower_bound_implied_by_node->append_to_back(node, false, 1, -10);

   lower_bound_implied_by_system->append_to_back(node, false, 1, -10);
   upper_bound_implied_by_row->append_to_back(node, false, 1, -10);
   upper_bound_implied_by_node->append_to_back(node, false, 1, -10);

   /* Extend the buffer arrays for linking columns. */
   if (node == -1) {
      nnzs_col_chgs->append_to_back(1, 0);
      objective_vec_chgs->append_to_back(1, 0.0);
   }

   return COL_INDEX(node, new_col_index);
}

/** Block method for append_column(). Append val, idx, and nnz as a column to the matrix specified by block (non-linking). If nnz == 0, appends an
 * empty column. Returns index of appended column in block.
 *
 * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column
 * is actually being permuted. In that case, we call both, fix_column_in_block and append_col_to_block for two blocks of the same block-row with
 * update_row_data == false to not unnecessarily trigger an update of row activites/non-zeros.
 */
int PresolveData::append_col_to_block(const BLOCK_INDEX& block, const double* val, const int* idx, int nnz, bool update_row_data) {
   assert_if_then(val == nullptr || idx == nullptr, nnz == 0);

   const bool at_root = false;
   SparseMatrix* mat = getSparseGenMatrix(block);
   assert(mat != nullptr);

   /* Change row non-zero counters; mark affected rows modified. Column non-zero counters get changed later. We don't change row activities, these
    * stay the same. */
   for (int inz = 0; inz < nnz; ++inz) {
      const int i_row = idx[inz];
      const auto row_modified = block.row_from_block(i_row);

      if (postsolver)
         postsolver->notifyRowModified(row_modified);

      if (update_row_data)
         increaseNnzCounterRowBy(row_modified, 1, at_root);
   }

   return mat->append_column(val, idx, nnz);
}

/** Update the bound of a column.
 *
 * If a linking variable bound is updated, the caller needs to make sure that all processes apply this change at some point.
 * Calling 'mark_linking_var_bounds_outdated' and, after applying all changes, 'allreduceLinkingVarBounds' will min/max the linking variable bounds
 * over all processes. In postsolve, one still needs to make sure that bounds are lifted again and potentially the bound duals compensated.
 *
 * Returns whether the bound has changed (new_bound != old_bound) and whether the new bound is infeasible.
 *
 * @note If force_tightening is set, bound changes are applied even if they are tiny, e.g., fabs(new_bound - old_bound) << eps.
 * @note A lower/upper bound cannot be changed to something larger/lower than the respective upper/lower bound; attempting this will result in
 * fixing the column. If both bounds need to be changed, consider using the two bound function overload.
 * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
 */
void PresolveData::update_bound(const COL_INDEX& col, double new_bound, BoundChangeType type, bool force_tightening, bool& updated, bool& infeasible,
      std::queue<ROW_INDEX>* propagation_queue) {
   assert(!col.is_empty());

   updated = false;
   infeasible = false;
   const auto old_bound = (type == BoundChangeType::LOWER) ? presol_get_column_lb(col) : presol_get_column_ub(col);

   /* Do not update equal bounds. */
   if ((PIPSisEQ(old_bound, new_bound) && !force_tightening) || old_bound == new_bound)
      return;

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: updating " << col << " column " << type << " bound from " << old_bound << " to " << new_bound << "\n";

   checkBoundInfeasible(col, new_bound, type, infeasible);

   if (infeasible)
      return;

   /* Update the presolve statistics. Count changes to linking column only on rank 0. */
   if (!col.is_linking_col() || my_rank == 0) {
      ++statistics_local.num_chg_bounds;
   }

   updated = true;

   if (type == BoundChangeType::LOWER) {
      /* Fix numerical dirt. */
      new_bound = std::min(new_bound, presol_get_column_ub(col));

      presol_get_column_lb(col) = new_bound;

      if (new_bound != INF_NEG)
         presol_has_column_lb(col) = 1.0;
      else
         presol_has_column_lb(col) = 0.0;
   }
   else {
      /* Fix numerical dirt. */
      new_bound = std::max(new_bound, presol_get_column_lb(col));

      presol_get_column_ub(col) = new_bound;

      if (new_bound != INF_POS)
         presol_has_column_ub(col) = 1.0;
      else
         presol_has_column_ub(col) = 0.0;
   }

   updateRowActivities(col, new_bound, old_bound, type, propagation_queue);
}

/** Change both, lower and upper bound of a column simultaneously.
 *
 * Wrapper around update_bound.
 */
void PresolveData::update_bound(const COL_INDEX& col, double new_lower, double new_upper, bool force_tightening, bool& updated, bool& infeasible) {
   assert(!col.is_empty());
   assert(!was_removed(col));

   updated = false;
   infeasible = false;

   if (PIPSisLT(new_upper, new_lower, feastol)) {
      infeasible = true;
      return;
   }

   if (new_upper < presol_get_column_lb(col)) {

      /* Should not be infeasbile as we have (w.r.t. feasibility tolerance) new_lower <= new_upper < lb <= ub.*/
      bool updated_loc, infeasible_loc;

      /* Update the lower bound first. If we updated the upper boudn first here, we would fix col to its current lb first and then update its bounds
       * to [new_lower, lb] instead of [new_lower, new_upper], as update_bound does not allow changing a lower/upper boudn beyond the current
       * upper/lower bound. */
      update_bound(col, new_lower, BoundChangeType::LOWER, force_tightening, updated_loc, infeasible_loc);
      updated = updated || updated_loc;
      assert(!infeasible_loc);

      update_bound(col, new_upper, BoundChangeType::UPPER, force_tightening, updated_loc, infeasible_loc);
      updated = updated || updated_loc;
      assert(!infeasible_loc);
   }
   else {
      /* We have lb <= new_upper, so changing col to [lb, new_upper] is safe. Afterwards we change the bounds to [new_lower, new_upper]; again this
       * should not be infeasible. */
      bool updated_loc, infeasible_loc;

      update_bound(col, new_upper, BoundChangeType::UPPER, force_tightening, updated_loc, infeasible_loc);
      updated = updated || updated_loc;
      assert(!infeasible_loc);

      update_bound(col, new_lower, BoundChangeType::LOWER, force_tightening, updated_loc, infeasible_loc);
      updated = updated || updated_loc;
      assert(!infeasible_loc);
   }
}

/** Remove a row from the system.
 *
 * If a linking row or B0/D0 row is removed, the caller needs to make sure that all processes remove the same row at some point. Non-zero changes
 * to linking columns are not buffered in this case.
 *
 * If a local row is removed, non-zero changes to linking variables are buffered and outdated_nnzs is set.
 *
 * The method assumes that the postsolver has been notified of the removal of the row and asserts was_removed(row).
 *
 * If singleton_queue is given, appends newly created singleton columns to it.
 */
void PresolveData::remove_row(const ROW_INDEX& row, std::queue<COL_INDEX>* singleton_queue) {
   assert(!row.is_empty());
   assert(was_removed(row));

   if (track_row && tracked_row == row) {
      std::cout << "TRACKING_ROW: " << tracked_row << " is being deleted\n";
      writeRowLocalToStreamDense(std::cout, tracked_row);
   }

   postsolver->notifyRowModified(row);

   /* Update the presolve statistics. If the row is a linking row, only count it on rank 0. */
   if (row.node() != -1 || my_rank == 0) {
      ++statistics_local.num_rows_removed;
   }

   if (row.is_linking_row()) {
      /* Bl0 */
      remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, -1), singleton_queue);

      /* linking rows Bli */
      for (int child = 0; child < nChildren; ++child)
         remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, child), singleton_queue);
   }
   else {
      /* Bmat */
      remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::B_MAT, row.node()), singleton_queue);

      /* Amat */
      if (row.node() != -1)
         remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::A_MAT, row.node()), singleton_queue);
   }

   /* The row has been removed from the system. Update the rows lhs/rhs, activities, and nonzeros. */
   if (row.is_inequality()) {
      presol_has_ineq_lhs(row) = 0.0;
      presol_has_ineq_rhs(row) = 0.0;
      presol_get_ineq_lhs(row) = INF_NEG;
      presol_get_ineq_rhs(row) = INF_POS;
   }
   else
      presol_get_eq_rhs(row) = 0.0;

   /* Set activities and unbounded counters to zero. */
   presol_get_row_maxact(row) = 0.0;
   presol_get_row_minact(row) = 0.0;
   presol_get_row_maxact_unbounded(row) = 0;
   presol_get_row_minact_unbounded(row) = 0;

   /* Zero the changes arrays. */
   if (row.is_linking_row()) {
      auto& maxact_changes = presol_get_linkrow_maxact_changes(row);
      auto& minact_changes = presol_get_linkrow_minact_changes(row);
      auto& maxact_unbounded_changes = presol_get_linkrow_maxact_unbounded_changes(row);
      auto& minact_unbounded_changes = presol_get_linkrow_minact_unbounded_changes(row);
      auto& nnz_changes = presol_get_linkrow_nnz_changes(row);

      maxact_changes = 0.0;
      minact_changes = 0.0;
      maxact_unbounded_changes = 0;
      minact_unbounded_changes = 0;
      nnz_changes = 0;
   }

   presol_get_row_nnz(row) = 0;
}

/** Removes a row from the specified matrix block only, the row stays active.
 * Activities are not adapted here, the caller needs to make sure these are updated.
 *
 * For B0/D0 rows, remove_row must be called instead to fully remove the row (e.g. set lhs/rhs to zero).
 *
 * If a local A_i row is removed, non-zero changes to linking variables are buffered and outdated_nnzs is set.
 * If a local BL_i row is removed, non-zero changes to linking rows are buffered and outdated_nnzs is set.
 */
void PresolveData::remove_row_from_block(const ROW_INDEX& row, const BLOCK_INDEX& block, std::queue<COL_INDEX>* singleton_queue) {

   if (nodeIsDummy(block.node()))
      return;

   const SparseStorageDynamic& mat = getSparseGenMatrix(block)->getStorageDynamic();
   const auto row_ptr = mat.getRowPtr(row.index());

   /* Iterate the row and update the column non-zero counters and notify the postsolver about the changes. */
   for (int64_t inz = row_ptr.start; inz < row_ptr.end; ++inz) {
      const auto col = block.col_from_block(mat.get_idx(inz));
      /* Buffer changes for linking columns not caused by root node rows. */
      const bool do_not_buffer_changes = !col.is_linking_col() || row.node() == -1;

      postsolver->notifyColModified(col);
      /* We only buffer the non-zero changes if we are removing a local row. */
      reduceNnzCounterColumnBy(col, 1, do_not_buffer_changes);

      /* Ignore buffered changes for the singleton_queue as these are unreliable and not synchronized. */
      if (singleton_queue != nullptr && do_not_buffer_changes && get_nnz(col) == 1) {
         singleton_queue->push(col);
      }
   }

   /* Acutally remove the row form the matrix and its transposed. */
   getSparseGenMatrix(block)->clear_row(row.index());

   /* Buffer these row changes ONLY if we are clearing a local linking row block (so block.node() != -1). */
   const bool at_root = (block.node() == -1);
   reduceNnzCounterRowBy(row, row_ptr.end - row_ptr.start, at_root);
}

/** Changes the coefficients of a row in the given block to the sparse row coef, idx.
 *
 * Non-zero changes are buffered for A_MAT blocks.
 *
 * @note: BL_MAT currently not supported.
 * @note: idx must be sorted in ascending order!
 * @note: idx is modified temporarily by this method, so it cannot be const. It is returned unchanged.
 */
void PresolveData::change_coefs_row_block(int irow, const BLOCK_INDEX& block, const std::vector<double>& coef, std::vector<int>& idx, int nnz) {
   assert(nnz >= 0);
   assert(block.block_type() != BlockType::BL_MAT);

   /* Buffer all changes to non-root linking columns. */
   const bool at_root = (block.node() == -1);

   if (nodeIsDummy(block.node()))
      return;

   /* Update the presolve statistics. If this is a root node block, e.g. B/C_0 or B/Dl_0, only count the changes if my_rank == 0. We count all
    * coefficients as changed - even though this might be an ex*/
   const bool track_statistics = (block.node() != -1 || my_rank == 0);

   SparseStorageDynamic& mat = getSparseGenMatrix(block)->getStorageDynamic();

   mat.sort(irow);

   const auto row_ptr = mat.getRowPtr(irow);
   const int* idx_old = mat.get_idx() + row_ptr.start;
   const int nnz_old = row_ptr.end - row_ptr.start;

   int inz_old = nnz_old - 1;
   int inz_new = nnz - 1;
   int n_added = 0;
   int n_removed = 0;

   /* Iterate both arrays backwards and change already existing coefficients. */
   while (inz_old >= 0 || inz_new >= 0) {
      const int jcol_old = (inz_old >= 0) ? idx_old[inz_old] : -1;
      const int jcol_new = (inz_new >= 0) ? idx[inz_new] : -1;

      if (jcol_old == jcol_new) {
         assert(jcol_old != -1);
         const double coef_new = coef[inz_new];

         if (track_statistics)
            ++statistics_local.num_coefs_changed;

         assert(coef_new != 0.0);

         /* Mark the new index as processed. */
         idx[inz_new] = -idx[inz_new] - 1;

         /* Changed coefficient. */
         mat.change_coef(coef_new, irow, row_ptr.start + inz_old);
         --inz_old;
         --inz_new;
      }
      else if (jcol_old > jcol_new) {
         /* jcol_old is not part of the new idx of the row, remove it. */

         if (track_statistics)
            ++statistics_local.num_coefs_removed;

         /* Removed coefficient. */
         const COL_INDEX col = block.col_from_block(jcol_old);
         mat.remove_entry_at_pos(irow, row_ptr.start + inz_old);
         reduceNnzCounterColumnBy(col, 1, at_root);

         ++n_removed;
         --inz_old;
      }
      else {
         assert(jcol_old < jcol_new);
         /* A new coefficient will be added to the row. */
         ++n_added;
         --inz_new;

         if (track_statistics)
            ++statistics_local.num_coefs_added;
      }
   }

   assert(n_added + n_removed <= nnz);

   /* Ensure enough space for the newly added coefficients. */
   mat.ensure_space(irow, n_added);
   for (inz_new = 0; inz_new < nnz; ++inz_new) {
      const int jcol_new = idx[inz_new];

      /* If the coefficient has been processed already, reset the idx array. */
      if (jcol_new < 0) {
         idx[inz_new] = -idx[inz_new] - 1;
         continue;
      }

      /* Actually add the coefficient. */
      const COL_INDEX col = block.col_from_block(jcol_new);

      mat.add_coef(coef[inz_new], irow, jcol_new);
      increaseNnzCounterColumnBy(col, 1, at_root);
   }

   const ROW_INDEX row = block.row_from_block(irow);
   changeNnzCounterRow(row, n_added - n_removed, true);

#ifndef NDEBUG
   for (int inz_new = 0; inz_new < nnz; ++inz_new)
      assert(idx[inz_new] >= 0);
#endif
}

/** Change the right-hand side/left hand side of a given row.
 *
 * @note: Linking rows are currently not supported.
 * @note: Nothing is buffered.
 * @note: Cannot change the type of a row from EQ to INEQ or vice versa.
 */
void PresolveData::change_row_rhs(const ROW_INDEX& row, double lhs_new, double rhs_new) {
   assert_if_then(row.is_equality(), lhs_new == rhs_new);

   if (nodeIsDummy(row.node()))
      return;

   /* Update the presolve statistics. Count changes to root node rows only for rank 0. */
   if (row.node() != -1 || my_rank == 0)
      ++statistics_local.num_rows_rhs_changed;

   if (row.is_equality()) {
      assert(rhs_new == lhs_new);

      presol_get_eq_rhs(row) = rhs_new;
   }
   else {
      presol_get_ineq_lhs(row) = lhs_new;
      presol_get_ineq_rhs(row) = rhs_new;
      presol_has_ineq_lhs(row) = (INF_NEG < lhs_new);
      presol_has_ineq_rhs(row) = (rhs_new < INF_POS);
   }

   /* Mark the row for propagation. */
   auto& propagation_status = presol_get_row_propagates(row);
   if (rhs_new < INF_POS) {
      propagation_set_actmax(propagation_status);
   }

   if (lhs_new > INF_NEG) {
      propagation_set_actmin(propagation_status);
   }
}

/** Aggregate col2 = scalar * col1 + constant; col2 is removed from the problem.
 *
 * @note: does not check whether the aggregation is valid with respect to the bounds
 * @note: Currently only works with variables in the same column block.
 * TODO: allow aggregations of local columns with linking columns? How to communicate changes in Bl_0/Dl_0?
 */
void PresolveData::aggregate_columns(const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double constant) {
   assert(col1.node() == col2.node());
   assert(col1.index() != col2.index());
   assert(!col1.is_empty() && !col2.is_empty());

   postsolver->notifyColModified(col1);
   postsolver->notifyColModified(col2);

   if (isTrackedColumn(col1)) {
      printf("TRACKING_COLUMN: column is aggregating %s = %g * %s + %g; col stays active\n", to_string(col2).c_str(), scalar, to_string(col1).c_str(),
            constant);
   }
   else if (isTrackedColumn(col2)) {
      printf("TRACKING_COLUMN: column is being aggregated %s = %g * %s + %g; col becomes inactive\n", to_string(col2).c_str(), scalar,
            to_string(col1).c_str(), constant);
   }

   /* Aggregations are counted in num_cols_fixed in the presolve statistics. */

   /* Iterate all column matrices and replace */
   if (col1.is_linking_col()) {
      /* B0, Bl0. */
      const BLOCK_INDEX B0(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1);
      const BLOCK_INDEX Bl0(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1);

      aggregate_columns_in_block(B0, col1, col2, scalar, constant);
      aggregate_columns_in_block(Bl0, col1, col2, scalar, constant);

      /* D0, Dl0. */
      const BLOCK_INDEX D0(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1);
      const BLOCK_INDEX Dl0(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1);

      aggregate_columns_in_block(D0, col1, col2, scalar, constant);
      aggregate_columns_in_block(Dl0, col1, col2, scalar, constant);
      for (int node = 0; node < nChildren; ++node) {
         /* Ai, Ci. */
         const BLOCK_INDEX Ai(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node);
         const BLOCK_INDEX Ci(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node);

         aggregate_columns_in_block(Ai, col1, col2, scalar, constant);
         aggregate_columns_in_block(Ci, col1, col2, scalar, constant);
      }
   }
   else {
      const int node = col1.node();

      /* Bi, Bli. */
      const BLOCK_INDEX Bi(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node);
      const BLOCK_INDEX Bli(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node);

      aggregate_columns_in_block(Bi, col1, col2, scalar, constant);
      aggregate_columns_in_block(Bli, col1, col2, scalar, constant);

      /* Di, Dli. */
      const BLOCK_INDEX Di(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node);
      const BLOCK_INDEX Dli(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node);

      aggregate_columns_in_block(Di, col1, col2, scalar, constant);
      aggregate_columns_in_block(Dli, col1, col2, scalar, constant);
   }

   double& cost2 = presol_get_column_objective(col2);
   double& cost1 = presol_get_column_objective(col1);
   double offset = cost2 * constant;

   cost1 += scalar * cost2;
   cost2 = 0.0;

   remove_column(col2);

   /* Local offset changes need to be buffered. */
   if (!col1.is_linking_col()) {
      presProb->objective_constant += offset;
   }
   else {
      obj_offset_chgs += offset;
   }
}

/** Block method of aggregate_columns(). Aggregate col2 = scalar * col1 + constant; col2 is removed from the problem. */
void PresolveData::aggregate_columns_in_block(
      const BLOCK_INDEX& block, const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double constant) {

   if (nodeIsDummy(block.node()))
      return;

   int jcol1 = col1.index();
   int jcol2 = col2.index();

   auto& mat = getSparseGenMatrix(block)->getStorageDynamic();
   auto& mat_tp = getSparseGenMatrix(block)->getStorageDynamicTransposed();

   /* Before doing anything, ensure enough space in jcol1 so that no re-allocation happens during the actual aggregation. The rows do not matter as we
    * only either replace or delete entries here. */
   mat_tp.ensure_space(jcol1, mat_tp.get_nnz(jcol2));

   const auto* col_idx = mat_tp.get_idx();
   const auto* col_val = mat_tp.get_coef();

   const auto col1_ptr_before = mat_tp.getRowPtr(jcol1);

   /* For each row, remember col1's position in it. These positions should not change as we do not add elements to rows. We use the buffer array for
    * this. */
   auto& col1_in_row = get_buffer(mat.n_rows());
   for (int64_t inz1 = col1_ptr_before.start; inz1 < col1_ptr_before.end; ++inz1) {
      col1_in_row[col_idx[inz1]] = mat_tp.get_map(inz1);
   }

   /* Iterate col2. For rows where we have no col1 entry, replace the col2 one by col1. For rows where we already have col1, change its entry and
    * remove col2. */
   const auto col2_ptr = mat_tp.getRowPtr(jcol2);
   const bool do_not_buffer_changes = block.node() == -1;

   for (int64_t inz2 = col2_ptr.end - 1; inz2 >= col2_ptr.start; --inz2) {
      const int irow = col_idx[inz2];
      const ROW_INDEX row = block.row_from_block(irow);
      const double coef2 = col_val[inz2];
      double coef1 = 0.0;

      postsolver->notifyRowModified(row);

      /* add a_ij2 (scalar x_j1 + constant) to x_j1. */
      const double rhs_change = -coef2 * constant;
      const double coef_change = coef2 * scalar;

      adjustMatrixRhsLhsBy(row, rhs_change, do_not_buffer_changes);

      if (col1_in_row[irow] != -1) {
         /* Row contains col1 already. Add coef_change to it. */
         int64_t row_idx_col1 = col1_in_row[irow];
         assert(mat.get_idx(row_idx_col1) == jcol1);

         coef1 = mat.get_coef(row_idx_col1);
         const double new_coef = coef1 + coef_change;

         /* Update jcol1. */
         if (PIPSisZero(new_coef)) {
            /* Reset the loopup array here as well as the column will not be part of mat_tp anymore! */
            col1_in_row[irow] = -1;

            mat.remove_entry_at_pos(irow, row_idx_col1);
            reduceNnzCounterRowBy(row, 1, do_not_buffer_changes);
            reduceNnzCounterColumnBy(col1, 1, do_not_buffer_changes);
         }
         else
            mat.change_coef(coef1 + coef_change, irow, row_idx_col1);
      }
      else {
         const int64_t row_idx_col2 = mat_tp.get_map(inz2);
         assert(mat.get_idx(row_idx_col2) == jcol2);

         /* Row does not yet contain col1. Replace col2 with col1. */
         mat.replace_entry_at_pos(irow, row_idx_col2, jcol1, coef_change);

         adjust_row_activity_from_coef_change(row, col2, coef2, 0.0);

         /* Row nnz do not change, col1's nonzeros increase by 1. */
         increaseNnzCounterColumnBy(col1, 1, do_not_buffer_changes);
      }

      adjust_row_activity_from_coef_change(row, col1, coef1, coef1 + coef_change);

      if (isTrackedRow(row)) {
         printf("TRACKING_ROW: aggregated %s = %g %s + %g\n", to_string(col2).c_str(), scalar, to_string(col1).c_str(), constant);
         writeRowLocalToStreamDense(std::cout, row);
      }
   }

   /* As we reserved space in mat_tp, col_idx should not have been reallocated. */
   assert(col_idx == mat_tp.get_idx());

   /* Reset the buffer. Note that the row_ptr start and end may have changed du to addition. It should not have been reallocated/moved though! */
   const auto col1_ptr_after = mat_tp.getRowPtr(jcol1);

   for (int64_t inz1 = col1_ptr_after.start; inz1 < col1_ptr_after.end; ++inz1) {
      col1_in_row[col_idx[inz1]] = -1;
   }
}

double PresolveData::getRowCoeff(const ROW_INDEX& row, const COL_INDEX& col) const {
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(!nodeIsDummy(col.node()));

   const SparseStorageDynamic& mat = getSparseGenMatrix(row, col)->getStorageDynamic();

   const int64_t row_start = mat.getRowPtr(row.index()).start;
   const int64_t row_end = mat.getRowPtr(row.index()).end;

   assert(row_start != row_end);

   for (int64_t i = row_start; i < row_end; ++i) {
      if (mat.get_idx(i) == col.index())
         return mat.get_coef(i);
   }
   assert(false && "could not find coefficient");
   return 0.0;
}

/** changes the objective coefficient for the given column by the supplied amount. If the column is not a linking
 * variable, or is marked as being at the root, then the objective change will be immediately applied. If the column is
 * linking, then the objective change will be added to the change buffer and then updated at the next allreduce.
 */
void PresolveData::change_objective_coefficient(const COL_INDEX& col, double change_value, bool col_at_root) {

   /* We don't track objective coefficient changess in the presolve statistics. */

   if (!col.is_linking_col() || col_at_root) {
      presol_get_column_objective(col) += change_value;
   }
   else {
      presol_get_linkcol_obj_changes(col) += change_value;
      outdated_obj_vector = true;
   }
}

/** changes the objective offset by the supplied amount. If the objective offset change comes from a linking variable,
 * then the buffer_change flag should be set. In this case, the change is buffered, and then applied at the next
 * allreduce call.
 */
void PresolveData::change_objective_offset(double change_value, bool buffer_change) {

   /* We don't track objective offset changes in the presolve statistics. */

   if (buffer_change) {
      obj_offset_chgs += change_value;
      outdated_obj_vector = true;
   }
   else {
      presProb->objective_constant += change_value;
   }
}

/** Return the SparseMatrix defined by the given block index. */
const SparseMatrix* PresolveData::getSparseGenMatrix(const BLOCK_INDEX& block) const {
   assert(block.is_node_valid(nChildren));
   assert(!nodeIsDummy(block.node()));

   const DistributedMatrix& mat = getSystemMatrix(block.system_type());
   return getSparseGenMatrixFromStochMat(mat, block.node(), block.block_type());
}

/** Return the SparseMatrix defined by the given block index. */
SparseMatrix* PresolveData::getSparseGenMatrix(const BLOCK_INDEX& block) {
   assert(block.is_node_valid(nChildren));
   assert(!nodeIsDummy(block.node()));

   const DistributedMatrix& mat = getSystemMatrix(block.system_type());
   return getSparseGenMatrixFromStochMat(mat, block.node(), block.block_type());
}

/** Return the SparseMatrix defined by the intersection of row and col. */
const SparseMatrix* PresolveData::getSparseGenMatrix(const ROW_INDEX& row, const COL_INDEX& col) const {
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   const int mat_node = row.is_linking_row() ? col.node() : row.node();
   const BLOCK_INDEX block = BLOCK_INDEX::get_block_index_from_row_col(row, col);
   assert(!nodeIsDummy(mat_node));

   const DistributedMatrix& sMat = getSystemMatrix(row.system_type());
   SparseMatrix* res = getSparseGenMatrixFromStochMat(sMat, mat_node, block.block_type());

   return res;
}

/** Return the SparseMatrix defined by the intersection of row and col. */
SparseMatrix* PresolveData::getSparseGenMatrix(const ROW_INDEX& row, const COL_INDEX& col) {
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   const int mat_node = row.is_linking_row() ? col.node() : row.node();
   const BLOCK_INDEX block = BLOCK_INDEX::get_block_index_from_row_col(row, col);
   assert(!nodeIsDummy(mat_node));

   const DistributedMatrix& sMat = getSystemMatrix(row.system_type());
   SparseMatrix* res = getSparseGenMatrixFromStochMat(sMat, mat_node, block.block_type());

   return res;
}

/** Return the distributed system matrix. */
const DistributedMatrix& PresolveData::getSystemMatrix(SystemType system_type) const {
   if (system_type == SystemType::EQUALITY_SYSTEM)
      return dynamic_cast<const DistributedMatrix&>(*presProb->equality_jacobian);
   else {
      assert(system_type == SystemType::INEQUALITY_SYSTEM);
      return dynamic_cast<const DistributedMatrix&>(*presProb->inequality_jacobian);
   }
}

/** Return the distributed system matrix. */
DistributedMatrix& PresolveData::getSystemMatrix(SystemType system_type) {
   if (system_type == SystemType::EQUALITY_SYSTEM)
      return dynamic_cast<DistributedMatrix&>(*presProb->equality_jacobian);
   else {
      assert(system_type == SystemType::INEQUALITY_SYSTEM);
      return dynamic_cast<DistributedMatrix&>(*presProb->inequality_jacobian);
   }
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

   const int64_t start = storage.getRowPtr(row).start;
   const int64_t end = storage.getRowPtr(row).end;

   for (int64_t k = start; k < end; ++k) {
      const double val = storage.get_coef(k);
      const int col = storage.get_idx(k);

      out << " + " << val << " * x_" << node << "_" << col << " € ["
          << (PIPSisZero(ixlow[col]) ? -INF_NEG : xlow[col]) << ", "
          << (PIPSisZero(ixupp[col]) ? INF_POS : xupp[col]) << "]";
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

   std::vector<double> diagonal_for_identity = get_slack_diagonal_for_inequality_equality_tranformation(node, linking);
   const int n_new_slacks = static_cast<int>(diagonal_for_identity.size());

   if (n_new_slacks == 0)
      return;

   if (linking) {
      transform_linking_matrices_inequalities_into_equalities(n_new_slacks, diagonal_for_identity);
   } else {
      transform_matrices_inequalities_into_equalities(node, n_new_slacks, diagonal_for_identity);
   }

   std::vector<int> nnz(diagonal_for_identity.size());
   for (size_t i = 0; i < diagonal_for_identity.size(); ++i)
      nnz[i] = (diagonal_for_identity[i] == 0.0) ? 0 : 1;
   DenseVector<int> nonzero_pattern_slacks(nnz.data(), nnz.size(), true);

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
      for (int i = 0; i < nChildren; ++i) {
         SparseMatrix& border = getSparseBorderFromStochMat(dynamic_cast<DistributedSymmetricMatrix&>(*presProb->hessian), i);
         border.append_empty_columns(n_variables);
      }
   }
   else {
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

void PresolveData::transform_linking_matrices_inequalities_into_equalities(int n_new_slack_variables, const std::vector<double>& diagonal_for_identity){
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

void PresolveData::transform_matrices_inequalities_into_equalities(int node, int n_new_slack_variables, const std::vector<double>& diagonal_for_identity) {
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

std::vector<double> PresolveData::get_slack_diagonal_for_inequality_equality_tranformation(int node, bool linking) {
   SparseMatrix& mat = *getSparseGenMatrixFromStochMat(getSystemMatrix(SystemType::INEQUALITY_SYSTEM), node, linking ? BlockType::BL_MAT : BlockType::B_MAT);
   const int n_new_slack_variables = mat.n_rows();

   assert(n_new_slack_variables >= 0);
   std::vector<double> diagonal_for_identity(n_new_slack_variables, 0.0);
   for (int i = 0; i < mat.n_rows(); ++i) {
      if (!was_removed(ROW_INDEX(SystemType::INEQUALITY_SYSTEM, node, i, linking))) {
         diagonal_for_identity[i] = -1.0;
      }
   }
   return diagonal_for_identity;
}

/** Retrieve the integer buffer from PresolveData. The integer buffer is initialized to -1 everywhere and must be returned like this as well. */
std::vector<int>& PresolveData::get_buffer(int size) {
   assert(size >= 0);

   if (static_cast<size_t>(size) < buffer.size())
      return buffer;

   const size_t new_size = std::max(static_cast<size_t>(size * 1.6), size_t(100));
   assert(new_size > buffer.size());

   buffer.resize(new_size, -1);

   return buffer;
}
