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

   const int length_array_act_chgs = n_linking_A * 2 + n_linking_C * 2;
   array_act_chgs.resize(length_array_act_chgs, 0.0);

   actmax_eq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data(), n_linking_A, true);
   actmin_eq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data() + n_linking_A, n_linking_A, true);
   actmax_ineq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data() + 2 * n_linking_A, n_linking_C, true);
   actmin_ineq_chgs = std::make_unique<DenseVector<double>>(array_act_chgs.data() + 2 * n_linking_A + n_linking_C, n_linking_C, true);

   array_act_unbounded_chgs.resize(length_array_act_chgs, 0);

   actmax_eq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data(), n_linking_A, true);
   actmin_eq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data() + n_linking_A, n_linking_A, true);
   actmax_ineq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data() + 2 * n_linking_A, n_linking_C, true);
   actmin_ineq_ubndd_chgs = std::make_unique<DenseVector<int>>(array_act_unbounded_chgs.data() + 2 * n_linking_A + n_linking_C, n_linking_C, true);

   const int length_array_bound_chgs = n_linking_A + n_linking_C;
   array_bound_chgs.resize(length_array_bound_chgs, 0.0);

   bound_chgs_A = std::make_unique<DenseVector<double>>(array_bound_chgs.data(), n_linking_A, true);
   bound_chgs_C = std::make_unique<DenseVector<double>>(array_bound_chgs.data() + n_linking_A, n_linking_C, true);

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

   initSingletons();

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

/** Returns the row non-zeros associated with a given block */
const DenseVector<int>& PresolveData::get_nnz(const BLOCK_INDEX& block) {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*nnzs_row_A, block);
   else
      return getSimpleVecFromRowStochVec(*nnzs_row_C, block);
}

/** Returns the lhs vector associated with a given block. */
const DenseVector<double>& PresolveData::get_lhs(const BLOCK_INDEX& block) {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*presProb->equality_rhs, block);
   else
      return getSimpleVecFromRowStochVec(*presProb->inequality_lower_bounds, block);
}

/** Returns the rhs vector associated with a given block. */
const DenseVector<double>& PresolveData::get_rhs(const BLOCK_INDEX& block) {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*presProb->equality_rhs, block);
   else
      return getSimpleVecFromRowStochVec(*presProb->inequality_upper_bounds, block);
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
            updateRowActivities(col_idx, xupp_new, xupp_old, BoundChangeType::UPPER);
         if (xlow_new != xlow_old)
            updateRowActivities(col_idx, xlow_new, xlow_old, BoundChangeType::LOWER);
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
      PIPS_MPIsumArrayInPlace(array_act_chgs);
      PIPS_MPIsumArrayInPlace(array_act_unbounded_chgs);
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
   std::fill(array_act_chgs.begin(), array_act_chgs.end(), 0.0);
   std::fill(array_act_unbounded_chgs.begin(), array_act_unbounded_chgs.end(), 0);

   outdated_activities = false;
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

   presProb->objective_constant += obj_offset_chgs;
   obj_offset_chgs = 0.0;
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
void PresolveData::deleteEntryAtIndex(const ROW_INDEX& row, const COL_INDEX& col, int64_t col_index) {
   assert(!row.is_empty());
   assert(!col.is_empty());
   assert(row.is_node_valid(nChildren));
   assert(col.is_node_valid(nChildren));

   const SparseStorageDynamic& storage = getSparseGenMatrix(row, col)->getStorageDynamic();

   const double val = storage.get_coef(col_index);
   assert(col.index() == storage.get_idx(col_index));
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
   adjust_row_activity_from_coef_change(row, col, val, 0.0);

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
   /* calculate an check implied upper bound */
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

   /* calculate an check implied lower bound */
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

   bool is_infeasible;
   fix_column(col, val, is_infeasible);
   assert(!is_infeasible);
   assert(get_nnz(col) == 0);
}

void PresolveData::startColumnFixation() {
   if (postsolver)
      postsolver->putLinkingRowIneqSyncEvent();
}

void PresolveData::remove_fixed_column(const COL_INDEX& col, double value) {
   assert(!col.is_empty());
   assert(col.is_node_valid(nChildren));
   assert(presol_get_column_lb(col) <= value && value <= presol_get_column_ub(col));
   assert_if_then(col.is_linking_col(), PIPS_MPIisValueEqual(col.index()));

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: " << col << " got fixed to " << value << "\n";

   /* current upper and lower bound as well as column - linking variables have to be done by all processes simultaneously because communication in postsolve is required */
   if (postsolver) {
      const double obj_coeff = presol_get_column_objective(col);
      postsolver->notify_fixed_column(col, presol_get_column_lb(col), presol_get_column_ub(col), value, obj_coeff, getSystemMatrix(SystemType::EQUALITY_SYSTEM), getSystemMatrix(SystemType::INEQUALITY_SYSTEM));
   }

   bool is_infeasible;
   fix_column(col, value, is_infeasible);
   assert(!is_infeasible);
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
      assert_if_then_else(row.is_equality(), xlow_new == xupp_new, xlow_new == INF_NEG || xupp_new == INF_POS);
      const auto [xlow_old, xupp_old] = get_bounds(col);

      /* adjust bounds of column - singletons columns will always be used here since we want to remove the corresponding row */
      bool updated = false;
      bool is_infeasible = false;

      if (xlow_new >= xlow_old)
      {
         bool updated_lb, is_infeasible_lb;
         update_bound(col, xlow_new, BoundChangeType::LOWER, false, updated_lb, is_infeasible_lb);

         updated = updated || updated_lb;
         is_infeasible = is_infeasible || is_infeasible_lb;
      }

      if (xupp_new < xupp_old)
      {
         bool updated_ub, is_infeasible_ub;
         update_bound(col, xupp_new, BoundChangeType::UPPER, false, updated_ub, is_infeasible_ub);

         updated = updated || updated_ub;
         is_infeasible = is_infeasible || is_infeasible_ub;
      }

      if (is_infeasible)
         PIPS_MPIabortInfeasible("Detected infeasible bound!", "PresolveData.C", "removeSingletonRowSynced");

      /* notify postsolver */
      if (updated) {
         postsolver->notifySingletonRowBoundsTightened(row, col, xlow_old, xupp_old, xlow_new, xupp_new, coeff);
      }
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
   /* exactly one process should have a non-empty row */
   assert(PIPS_MPIgetSum(row.is_empty() ? 0 : 1) == 1);
   assert_if_then(!row.is_empty(), get_nnz(row) == 1);
   assert_if_then_else(row.is_equality(), xlow_new == xupp_new, xlow_new == INF_NEG || xupp_new == INF_POS);

   /* adjust bounds of column - singletons columns will always be used here since we want to remove the corresponding row */
   const auto [xlow_old, xupp_old] = get_bounds(col);
   bool updated = false;
   bool is_infeasible = false;

   if (xlow_new > xlow_old) {
      bool updated_lb, is_infeasible_lb;
      update_bound(col, xlow_new, BoundChangeType::LOWER, false, updated_lb, is_infeasible_lb);

      updated = updated || updated_lb;
      is_infeasible = is_infeasible || is_infeasible_lb;
   }

   if (xupp_new < xupp_old) {
      bool updated_ub, is_infeasible_ub;
      update_bound(col, xupp_new, BoundChangeType::UPPER, false, updated_ub, is_infeasible_ub);

      updated = updated || updated_ub;
      is_infeasible = is_infeasible || is_infeasible_ub;
   }

   if (is_infeasible)
      PIPS_MPIabortInfeasible("Detected infeasible bound!", "PresolveData.C", "removeSingletonRowSynced");

   /* notify postsolver */
   if (updated) {
      postsolver->notifySingletonRowBoundsTightened(row, col, xlow_old, xupp_old, xlow_new, xupp_new, coeff);
   }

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
   assert_if_then(!row.is_empty(), !was_removed(row));
   assert(!was_removed(col));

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

         bool updated = false;
         bool is_infeasible = false;
         update_bound(col, xupp_new, BoundChangeType::UPPER, false, updated, is_infeasible);

         if (is_infeasible) {
            PIPS_MPIabortInfeasible("Detected infeasible new upper bound!", "PresolveData.C", "rowPropagatedBounds");
         }

         if (updated) {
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

         bool updated = false;
         bool is_infeasible = false;
         update_bound(col, xlow_new, BoundChangeType::LOWER, false, updated, is_infeasible);

         if (is_infeasible) {
            PIPS_MPIabortInfeasible("Detected infeasible new lower bound!", "PresolveData.C", "rowPropagatedBounds");
         }

         if (updated) {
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

/** Return whether a bound change is infeasible. */
void PresolveData::checkBoundInfeasible(const COL_INDEX& col, double new_bound, BoundChangeType type, bool& is_infeasible) const {
   assert(!col.is_empty());
   is_infeasible = false;

   const auto [xlow, xupp] = get_bounds(col);

   if (type == BoundChangeType::UPPER) {

      if (!PIPSisLEFeas(xlow, std::min(new_bound, xupp))) {
         is_infeasible = true;
      }
   }
   else {
      assert(type == BoundChangeType::LOWER);

      if (!PIPSisLEFeas(std::max(new_bound, xlow), xupp)) {
         is_infeasible = true;
      }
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

      /* Linking columns might have unkonwn non-zero changes. These are only added when allreducing linking column non-zero changes. */
      if (nnzs == 1 && !col.is_linking_col())
         singleton_cols.push(col);
   }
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
   assert(row1.node() == row2.node());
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
   bool is_infeasible = false;
   bool _;
   if (lb_new > lb1) {
      bool is_infeasible_lb;
      /* Changes to linking columns are only synchronized when detected at the root node. All other changes need to be buffered. */
      update_bound(col1, lb_new, BoundChangeType::LOWER, false, _, is_infeasible_lb);
      if (col1.is_linking_col() && row1.node() != -1)
         mark_linking_var_bounds_outdated();
      is_infeasible = is_infeasible || is_infeasible_lb;
   }

   if (ub_new < ub1) {
      bool is_infeasible_ub;
      /* Changes to linking columns are only synchronized when detected at the root node. All other changes need to be buffered. */
      update_bound(col1, ub_new, BoundChangeType::UPPER, false, _, is_infeasible_ub);

      if (col1.is_linking_col() && row1.node() != -1)
         mark_linking_var_bounds_outdated();

      is_infeasible = is_infeasible || is_infeasible_ub;
   }

   if (is_infeasible) {
      PIPS_MPIabortInfeasible("Detected infeasible bound!", "PresolveData.C", "tightenBoundsNearlyParallelRows");
   }
}

void PresolveData::startParallelRowPresolve() {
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
         presProb->objective_constant += val_offset;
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

   remove_row(rm_row);
}

/* remove upper/lower bound of row; row cannot be an equality (as this would require a reordering) */
void PresolveData::removeRedundantSide(const ROW_INDEX& row, bool is_rhs) {
   assert(!row.is_empty());
   assert(row.is_inequality());
   assert_if_then(is_rhs, presol_has_ineq_rhs(row));
   assert_if_then(!is_rhs, presol_has_ineq_lhs(row));
   assert(!was_removed(row));

   /* if the row is fully redundant after removing the side, remove it completely */
   if ((is_rhs && !presol_has_ineq_lhs(row)) || (!is_rhs && !presol_has_ineq_rhs(row)))
   {
      removeRedundantRow(row);
      return;
   }

   if (track_row && tracked_row == row)
      std::cout << "TRACKING_ROW: removal of " << (is_rhs ? "rhs" : "lhs") << "of tracked row as redundant" << std::endl;

   if (postsolver) {
      assert(!was_removed(row));
      postsolver->notifyRedundantSide(row, is_rhs, presol_get_row_lhs(row), presol_get_row_rhs(row));
   }

   if (is_rhs)
   {
      presol_get_ineq_rhs_ind(row) = 0.0;
      presol_get_ineq_rhs(row) = INF_POS;
   }
   else
   {
      presol_get_ineq_lhs_ind(row) = 0.0;
      presol_get_ineq_lhs(row) = INF_NEG;
   }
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
      if (get_nnz(row) != 1 && (!outdated_activities || !row.is_linking_row())) {
         const auto [min_act, max_act, min_unbounded, max_unbounded] = getRowActivities(row);

         if (presol_has_row_lhs(row)) {
            assert(min_unbounded <= 1);

            if (min_unbounded == 0)
               assert(PIPSisLEFeas(lhs, min_act));
         }
         if (presol_has_row_rhs(row)) {
            assert(max_unbounded <= 1);

            if (max_unbounded == 0)
               assert(PIPSisLEFeas(max_act, rhs));
         }
      }
#endif

      postsolver->notifyRedundantRow(row, lhs != INF_NEG, rhs != INF_POS, lhs, rhs, getSystemMatrix(row.system_type()));
      assert(postsolver->was_removed(row));
   }

   if (track_row && tracked_row == row)
   {
      std::cout << "TRACKING_ROW: removal of tracked row as redundant row\n";
      writeRowLocalToStreamDense(std::cout, row);
   }

   remove_row(row);
}

void PresolveData::startSingletonColumnPresolve() {
   if (postsolver) {
      postsolver->putLinkingVarsSyncEvent();
      postsolver->putLinkingRowIneqSyncEvent();
   }
}

/** dual fixing for a singleton column */
void PresolveData::fixColumnInequalitySingleton(const COL_INDEX& col, const ROW_INDEX& row, double value, double coeff, bool& is_infeasible) {
   assert(!col.is_empty());
   assert(!row.is_empty());

   is_infeasible = false;

   const auto [lb, ub] = get_bounds(col);

   assert(std::fabs(value) != INF_POS);
   assert(PIPSisLE(lb, value));
   assert(PIPSisLE(value, ub));

   if (postsolver)
      postsolver->notifyFixedSingletonFromInequalityColumn(col, row, value, coeff, lb, ub);

   bool _;
   bool is_infeasible_loc;

   update_bound(col, value, BoundChangeType::LOWER, true, _, is_infeasible);
   update_bound(col, value, BoundChangeType::UPPER, true, _, is_infeasible_loc);

   is_infeasible = is_infeasible || is_infeasible_loc;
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

   remove_row(row);

   /* remove col and mark it for the fix empty columns presolver */
   ixlow = ixupp = 0.0;
   xlow = INF_NEG;
   xupp = INF_POS;

   if (col.node() == -1)
      mark_linking_var_bounds_outdated();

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

      remove_row(row);

      /* remove col and mark it for the fix empty columns presolver */
      ixlow = ixupp = 0.0;
      xlow = INF_NEG;
      xupp = INF_POS;

      assert(PIPSisZero(presol_get_column_objective(col)));
      assert(presol_get_column_nnz(col) == 0);

      if (col.is_linking_col())
         mark_linking_var_bounds_outdated();
   }
   else {
      if (postsolver)
         postsolver->notifyFreeColumnSingletonInequalityRow(row, col, rhs, coeff, INF_NEG, INF_POS, getSystemMatrix(row.system_type()));

      remove_row(row);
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
   remove_row(row);

   if (!col.is_empty()) {

      /* remove col and mark it for the fix empty columns presolver */
      presol_has_column_lb(col) = presol_has_column_ub(col) = 0.0;
      presol_get_column_lb(col) = INF_NEG;
      presol_get_column_ub(col) = INF_POS;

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
   remove_row(row);

   /* remove col and mark it for the fix empty columns presolver */
   ixlow = ixupp = 0.0;
   xlow = INF_NEG;
   xupp = INF_POS;

   if (col.node() == -1)
      mark_linking_var_bounds_outdated();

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
      assert(row.index() == col_mat_tp.get_idx(col_mat_tp.getRowPtr(col.index()).start));
      assert(col_coeff == col_mat_tp.get_coef(col_mat_tp.getRowPtr(col.index()).start));
      assert(obj_coeff == presol_get_column_objective(col));
   }
#endif

   assert(!PIPSisZero(col_coeff));

   if (!row.is_linking_row()) {
      /* Bmat */
      const BLOCK_INDEX bmat_block(row.system_type(), BlockType::B_MAT, row.node());
      const SparseStorageDynamic& b_mat = getSparseGenMatrix(bmat_block)->getStorageDynamic();

      for (int64_t i = b_mat.getRowPtr(row.index()).start; i < b_mat.getRowPtr(row.index()).end; ++i) {
         const int col_idx = b_mat.get_idx(i);

         if (col_idx != col.index() || block.block_type() == BlockType::A_MAT)
         {
            COL_INDEX col{row.node(), col_idx};
            presol_get_column_objective(col) -= obj_coeff * b_mat.get_coef(i) / col_coeff;
         }
      }

      /* Amat */
      if (row.node() != -1) {
         const BLOCK_INDEX amat_block(row.system_type(), BlockType::A_MAT, row.node());

         const SparseStorageDynamic& a_mat = getSparseGenMatrix(amat_block)->getStorageDynamic();

         for (int64_t i = a_mat.getRowPtr(row.index()).start; i < a_mat.getRowPtr(row.index()).end; ++i) {
            const int col_idx = a_mat.get_idx(i);

            if (col_idx != col.index() || block.block_type() == BlockType::B_MAT) {
               (*objective_vec_chgs)[col_idx] -= obj_coeff * a_mat.get_coef(i) / col_coeff;
               outdated_obj_vector = true;
            }
         }
      }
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
            presol_get_column_objective(col_updated) -= obj_coeff * aij / col_coeff;
         else if (col_ptr != col.index() || !col.is_linking_col())
            presol_get_column_objective(col_updated) -= obj_coeff * aij / col_coeff;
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

   int64_t col_pos = mat.find_col_pos_in_row(row.index(), col.index());

   /* only increase non-zero counters if coeff has not been in the row before */
   if (col_pos == -1) {
      const bool at_root = row.node() == -1 && col.is_linking_col();
      increaseNnzCounterColumnBy(col, 1, at_root);
      increaseNnzCounterRowBy(row, 1, at_root);

      sparse_mat->addColToRow(coeff, col.index(), row.index());
   }
   else
   {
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

   /* Append the b part to B_MAT. */
   BLOCK_INDEX b_mat(system, BlockType::B_MAT, node);
   int new_row_idx = append_row_to_block(b_mat, val_b, idx_b, nnz_b);

   /* Append the a part to A_MAT if this is not the B0/D0 matrix we are appending to. */
   BLOCK_INDEX a_mat(system, BlockType::A_MAT, node);
   append_row_to_block(a_mat, val_a, idx_a, nnz_a);

   /* Now, extend the vector data. This is lhs/rhs, non-zero counters, and arrays associated with activities. */
   if (system == SystemType::EQUALITY_SYSTEM) {
      dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs).append_to_back(node, false, 1, rhs);

      nnzs_row_A->append_to_back(node, false, 1, nnz_a + nnz_b);

      actmax_eq_part->append_to_back(node, false, 1, 0.0);
      actmin_eq_part->append_to_back(node, false, 1, 0.0);
      actmax_eq_ubndd->append_to_back(node, false, 1, 0.0);
      actmin_eq_ubndd->append_to_back(node, false, 1, 0.0);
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
   }

   const ROW_INDEX new_row(system, node, new_row_idx, false);
   compute_row_activity(new_row);

   return new_row;
}

/** Append val, idx, and nnz to the matrix specified by block. If nnz = 0, require val = idx = nullptr and append an empty row. Returns index of appended
 * row in block. */
int PresolveData::append_row_to_block(const BLOCK_INDEX& block, const double* val, const int* idx, int nnz) {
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

   return mat->append_row(val, idx, nnz);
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

/** adjusts row activity and unbounded counters
 * @note If row is a linking row and col is a linking column, these changes do not get buffered in the changes arrays. Only changes from local
 * columns to linking rows get buffered. */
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
         actmax_change += -coef_old * ub;
      else {
         actmax_unbounded_change += -1;
      }

      if (lb != INF_NEG)
         actmin_change += -coef_old * lb;
      else {
         actmin_unbounded_change += -1;
      }
   }
   else if (coef_old < 0.0) {
      if (lb != INF_NEG)
         actmax_change += -coef_old * lb;
      else {
         actmax_unbounded_change += -1;
      }

      if (ub != INF_POS)
         actmin_change += -coef_old * ub;
      else {
         actmin_unbounded_change += -1;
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
 * true. The updated activites and unbounded counters can synchronized by calling 'allreduceAndApplyLinkingRowActivities'. */
void PresolveData::updateRowActivities(
      const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type) {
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
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1), col, new_bound, old_bound, type);
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1), col, new_bound, old_bound, type);

      /* Bl0 and Dl0 */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1), col, new_bound, old_bound, type);
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1), col, new_bound, old_bound, type);

      for (int child = 0; child < nChildren; ++child) {
         /* Ai and Ci */
         updateRowActivitiesBlock(
               BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, child), col, new_bound, old_bound, type);
         updateRowActivitiesBlock(
               BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, child), col, new_bound, old_bound, type);
      }
   }
   else {
      /* Bmat, Blmat */
      /* Bmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col, new_bound, old_bound, type);

      /* Blmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), col, new_bound, old_bound, type);

      /* Dmat Dlmat */

      /* Dmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()), col, new_bound, old_bound, type);

      /* Dlmat */
      updateRowActivitiesBlock(
            BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), col, new_bound, old_bound, type);
   }
}

/** Goes through given column in block and adjusts row activities according to the given bound change. If block is part of the linking rows and column
 * not a linking variable, outdated_activities potential changes get buffered and outdated_activities is set to true. */
void PresolveData::updateRowActivitiesBlock(
      const BLOCK_INDEX& block, const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type) {
   assert(!col.is_empty());
   /* Dummies do not adjust anything, */
   if (nodeIsDummy(block.node()))
      return;

   /* Changes from linking columns in linking rows do not get buffered. Changes from local column to linking rows always get buffered. */
   const bool is_local_linking_block = block.block_type() == BlockType::BL_MAT && !col.is_linking_col();
   const bool is_equality = block.system_type() == SystemType::EQUALITY_SYSTEM;

   /* If this is a change to a linking row caused by a local column, always buffer the changes. If the linking row change is caused by a linking
    column, only buffer the changes if buffer_linking_col_changes is true. */
   if (is_local_linking_block) {
      DenseVector<int>& actmax_unbounded = is_equality ? *actmax_eq_ubndd_chgs : *actmax_ineq_ubndd_chgs;
      DenseVector<int>& actmin_unbounded = is_equality ? *actmin_eq_ubndd_chgs : *actmin_ineq_ubndd_chgs;
      DenseVector<double>& actmax = is_equality ? *actmax_eq_chgs : *actmax_ineq_chgs;
      DenseVector<double>& actmin = is_equality ? *actmin_eq_chgs : *actmin_ineq_chgs;

      bool updated = updateRowActivitiesBlock(block, col, new_bound, old_bound, type, actmin, actmax, actmin_unbounded, actmax_unbounded);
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

      updateRowActivitiesBlock(block, col, new_bound, old_bound, type, actmin, actmax, actmin_unbounded, actmax_unbounded);
   }
}

/** Goes through given column in block and adds the changes to the row activities to the given arrays. Returns whether anything has been updated. */
bool PresolveData::updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type,
      DenseVector<double>& actmin, DenseVector<double>& actmax, DenseVector<int>& actmin_unbounded, DenseVector<int>& actmax_unbounded) {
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

/** Returns {min_activity, max_activity, min_unbounded, max_unbounded} for given row; min/max_activity are +-INF if there are at least 2 unbounded columns in the respective direction. */
std::tuple<double, double, int, int> PresolveData::getRowActivities(const ROW_INDEX& row) const {
   assert(!row.is_empty());
   assert(!nodeIsDummy(row.node()));

   auto max_ubndd = presol_get_row_maxact_unbounded(row);
   auto min_ubndd = presol_get_row_minact_unbounded(row);

   auto max_act = presol_get_row_maxact(row);
   auto min_act = presol_get_row_minact(row);

   if (row.is_linking_row()) {
      max_ubndd += presol_get_linkrow_maxact_unbounded_changes(row);
      min_ubndd += presol_get_linkrow_minact_unbounded_changes(row);
      max_act += presol_get_linkrow_maxact_changes(row);
      min_act += presol_get_linkrow_minact_changes(row);
   }

   return {min_act, max_act, min_ubndd, max_ubndd};
}

/** returns the objective coefficient for the given column */
double PresolveData::get_column_objective(const COL_INDEX& col) const {
   return presol_get_column_objective(col);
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
const DenseVector<int>& PresolveData::get_nnz_col(const BLOCK_INDEX& block) const {
   return getSimpleVecFromColStochVec(*nnzs_col, block);
}

/** Returns the non-zero vector for the given column block. */
const DenseVector<int>& PresolveData::get_nnz_row(const BLOCK_INDEX& block) const {
   if (block.system_type() == SystemType::EQUALITY_SYSTEM)
      return getSimpleVecFromRowStochVec(*nnzs_row_A, block);
   else
      return getSimpleVecFromRowStochVec(*nnzs_row_C, block);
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

/** Fix a column to value and remove it from the problem.
 *
 * If a linking variable is fixed, the caller needs to make sure that all processes fix this column to the same value at some point.
 *
 * If the column is a local column the objective offset changes and non-zero, lhs/rhs, and activity changes potentially occurring in linking rows are
 * buffered and outdated_nnzs, outdated_lhsrhs, and outdated_activities are set.
 *
 * The method assumes that the postsolver has been notified of the removal of the column and asserts was_removed(col).
 */
void PresolveData::fix_column(const COL_INDEX& col, double value, bool& is_infeasible, bool force_fixing)
{
   assert(!col.is_empty());
   assert(was_removed(col));
   assert(INF_NEG < value && value < INF_POS);

   is_infeasible = false;

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: " << col << " is being fixed to " << value << "\n";

   if (!force_fixing)
      checkBoundsInfeasible(col, value, value, is_infeasible);

   if (is_infeasible)
      return;

   postsolver->notifyColModified(col);

   if (col.is_linking_col()) {
      /* B0 and D0 */
      fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1), value);
      fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1), value);

      /* Bl0 and Dl0 */
      fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1), value);
      fix_column_in_block(col, BLOCK_INDEX (SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1), value);

      for (int i = 0; i < nChildren; ++i) {
         /* Ai and Ci */
         fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, i), value);
         fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, i), value);
      }
   }
   else {
      /* Bi and Di block */
      fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, col.node()), value);
      fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, col.node()), value);

      /* Bli and Dli */
      fix_column_in_block(col, BLOCK_INDEX(SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), value);
      fix_column_in_block(col, BLOCK_INDEX(SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, col.node()), value);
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

   /* Zero the changes arrays. */
   if (col.is_linking_col())
   {
      presol_get_linkcol_nnz_changes(col) = 0;
   }
}

/** Block method for fix_column(). */
void PresolveData::fix_column_in_block(const COL_INDEX& col, const BLOCK_INDEX& block, double value) {
   /* Skip dummies. */
   if (nodeIsDummy(block.node()))
      return;

   if (block.block_type() == BlockType::BL_MAT && !hasLinking(block.system_type()))
      return;

   const SparseStorageDynamic& matrix_transp = getSparseGenMatrix(block)->getStorageDynamicTransposed();
   const bool do_not_buffer_changes = col.is_linking_col();

   assert(col.index() < matrix_transp.n_rows());

   /* Iterate the column and adjust all affected row non-zero counters, activities, and lhs/rhs values. */
   for (int64_t inz = matrix_transp.getRowPtr(col.index()).start; inz < matrix_transp.getRowPtr(col.index()).end; inz++) {
      const auto row = block.row_from_block(matrix_transp.get_idx(inz));
      const double coef = matrix_transp.get_coef(inz);

      if (track_row && tracked_row == row)
         std::cout << "TRACKING_ROW: " << col << " fixed to " << value << " in " << row << "\n";

      /* remove the entry, adjust activity and row counters and rhs/lhs */
      postsolver->notifyRowModified(row);

      /* It this is a linking column, we do not buffer the changes to non-zeros, lhs/rhs, and activities. Changes are buffered if at_root == true. */
      reduceNnzCounterRowBy(row, 1, do_not_buffer_changes);
      adjustMatrixRhsLhsBy(row, -coef * value, do_not_buffer_changes);
      /* Adjust row activity from deletion buffers changes made by local parts of linking rows only. */
      adjust_row_activity_from_coef_change(row, col, coef, 0.0);

      if (track_row && tracked_row == row) {
         writeRowLocalToStreamDense(std::cout, row);

         const auto [act_min, act_max, act_min_unbounded, act_max_unbounded] = getRowActivities(row);
         std::cout << "TRACKING_ROW: New activities [" << act_min << "," << act_max << "]; unbounded counters [" << act_min_unbounded << ","
                   << act_max_unbounded << "]\n";
      }
   }
   /* After adjusting activities and non-zero counters, delete colum in the matrix and its transposed. */
   getSparseGenMatrix(block)->removeCol(col.index());
}

/** removes a column from the problem
 *
 *  This method performs a fixing of a variable to zero. However, there is no check to ensure that 0.0 is within the
 *  variable bounds. This check is not required because the column is being fixed in order to remove it from the
 *  problem.
 */
void PresolveData::remove_column(const COL_INDEX& col) {
   assert(!col.is_empty());
   assert(was_removed(col));

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: removing " << col << " from the problem.\n";

   bool is_infeasible;
   fix_column(col, 0.0, is_infeasible, true);
}

/** Update the bound of a column.
 *
 * If a linking variable bound is updated, the caller needs to make sure that all processes apply this changes at some point.
 * Calling 'mark_linking_var_bounds_outdated' and, after applying all changes, 'allreduceLinkingVarBounds' will min/max the linking variable bounds
 * over all processes. In postsolve, one still needs to make sure that bounds are lifted again and potentially the bound duals compensated.
 *
 * Returns whether the bound has changed (new_bound != old_bound) and whether the new bound is infeasible.
 * If force_tightening is set, bound changes are applied even if they are tiny, e.g., fabs(new_bound - old_bound) << eps.
 */
void PresolveData::update_bound(
      const COL_INDEX& col, double new_bound, BoundChangeType type, bool force_tightening, bool& updated, bool& is_infeasible) {
   assert(!col.is_empty());

   updated = false;
   is_infeasible = false;
   const auto old_bound = (type == BoundChangeType::LOWER) ? presol_get_column_lb(col) : presol_get_column_ub(col);

   /* Do not update equal bounds. */
   if ((PIPSisEQ(old_bound, new_bound) && !force_tightening) || old_bound == new_bound)
      return;

   if (track_col && tracked_col == col)
      std::cout << "TRACKING_COLUMN: updating " << col << " column " << type << " bound from "
                << old_bound << " to " << new_bound << "\n";

   checkBoundInfeasible(col, new_bound, type, is_infeasible);

   if (is_infeasible)
      return;

   updated = true;

   if (type == BoundChangeType::LOWER) {
      presol_get_column_lb(col) = new_bound;

      if (new_bound != INF_NEG)
         presol_has_column_lb(col) = 1.0;
      else
         presol_has_column_lb(col) = 0.0;
   }
   else {
      presol_get_column_ub(col) = new_bound;

      if (new_bound != INF_POS)
         presol_has_column_ub(col) = 1.0;
      else
         presol_has_column_ub(col) = 0.0;
   }

   updateRowActivities(col, new_bound, old_bound, type);
}

/** Remove a row from the system.
 *
 * If a linking row or B0/D0 row is removed, the caller needs to make sure that all processes remove the same row at some point. Non-zero changes
 * to linking columns are not buffered in this case.
 *
 * If a local row is removed, non-zero changes to linking variables are buffered and outdated_nnzs is set.
 *
 * The method assumes that the postsolver has been notified of the removal of the row and asserts was_removed(row).
 */
void PresolveData::remove_row(const ROW_INDEX& row) {
   assert(!row.is_empty());
   assert(was_removed(row));

   postsolver->notifyRowModified(row);

   if (row.is_linking_row()) {
      /* Bl0 */
      remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, -1));

      /* linking rows Bli */
      for (int child = 0; child < nChildren; ++child)
         remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::BL_MAT, child));
   }
   else {
      /* Bmat */
      remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::B_MAT, row.node()));

      /* Amat */
      if (row.node() != -1)
         remove_row_from_block(row, BLOCK_INDEX(row.system_type(), BlockType::A_MAT, row.node()));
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

/** Block method for remove_row(). */
void PresolveData::remove_row_from_block(const ROW_INDEX& row, const BLOCK_INDEX& block) {

   if (nodeIsDummy(block.node()))
      return;

   const SparseStorageDynamic& mat = getSparseGenMatrix(block)->getStorageDynamic();
   const auto row_ptr = mat.getRowPtr(row.index());

   /* Iterate the row and update the column non-zero counters and notify the postsolver about the changes. */
   for (int64_t inz = row_ptr.start; inz < row_ptr.end; ++inz) {
      const auto col = block.col_from_block(mat.get_idx(inz));

      postsolver->notifyColModified(col);
      /* We only buffer the non-zero changes if we are removing a local row. */
      reduceNnzCounterColumnBy(col, 1, row.node() == -1);
   }

   /* Acutally remove the row form the matrix and its transposed. */
   getSparseGenMatrix(block)->removeRow(row.index());
}

/** Aggregate col2 = scalar * col1 + constant; col2 is removed from the problem.
 *
 * @note: Currently only works with variables in the same column block.
 * TODO: allow aggregations of local columns with linking columns? How to communicate changes in Bl_0/Dl_0?
 */
void PresolveData::aggregate_columns(const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double constant, bool& is_infeasible) {
   assert(col1.node() == col2.node());
   assert(col1.index() != col2.index());
   assert(!col1.is_empty() && !col2.is_empty());

   is_infeasible = false;

   if (isTrackedColumn(col1)) {
      printf("TRACKING_COLUMN: column is aggregating %s = %g * %s + %g; col stays active\n", to_string(col2).c_str(), scalar, to_string(col1).c_str(),
            constant);
   }
   else if (isTrackedColumn(col2)) {
      printf("TRACKING_COLUMN: column is being aggregated %s = %g * %s + %g; col becomes inactive\n", to_string(col2).c_str(), scalar,
            to_string(col1).c_str(), constant);
   }

   /* Check whether the bound changes implied by the aggregation are feasible. Update col2's bounds wrt col1. */
   const auto [lb2, ub2] = get_bounds(col2);
   const auto [lb1, ub1] = get_bounds(col1);
   double lb1_implied;
   double ub1_implied;

   if (scalar > 0.0) {
      if (lb2 == INF_NEG)
         lb1_implied = INF_NEG;
      else
         lb1_implied = (lb2 - constant) / scalar;

      if (ub2 == INF_POS)
         ub1_implied = INF_POS;
      else
         ub1_implied = (ub2 - constant) / scalar;
   }
   else {
      if (ub2 == INF_POS)
         lb1_implied = INF_NEG;
      else
         lb1_implied = (ub2 - constant) / scalar;

      if (lb2 == INF_NEG)
         ub1_implied = INF_POS;
      else
         ub1_implied = (ub2 - constant) / scalar;
   }

   if (lb1 < lb1_implied) {
      bool _;
      update_bound(col1, lb1_implied, BoundChangeType::LOWER, false, _, is_infeasible);

      if (is_infeasible) {
         printf("Aggregation %s [%g, %g] = %g * %s [%g, %g] + %g is infeasible!\n", to_string(col2).c_str(), lb2, ub2, scalar,
               to_string(col1).c_str(), lb1, ub1, constant);
         return;
      }
   }

   if (ub1_implied < ub2) {
      bool _;
      update_bound(col1, ub1_implied, BoundChangeType::UPPER, false, _, is_infeasible);

      if (is_infeasible) {
         printf("Aggregation %s [%g, %g] = %g * %s [%g, %g] + %g is infeasible!\n", to_string(col2).c_str(), lb2, ub2, scalar,
               to_string(col1).c_str(), lb1, ub1, constant);
         return;
      }
   }

   /* Iterate all column matrices and replace */
   if (col1.is_linking_col()) {
      /* B0, Bl0. */
      aggregate_columns_in_block({SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, -1}, col1, col2, scalar, constant);
      aggregate_columns_in_block({SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, -1}, col1, col2, scalar, constant);

      /* D0, Dl0. */
      aggregate_columns_in_block({SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, -1}, col1, col2, scalar, constant);
      aggregate_columns_in_block({SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, -1}, col1, col2, scalar, constant);
      for (int node = -1; node < nChildren; ++node) {
         /* Ai, Ci. */
         aggregate_columns_in_block({SystemType::EQUALITY_SYSTEM, BlockType::A_MAT, node}, col1, col2, scalar, constant);
         aggregate_columns_in_block({SystemType::INEQUALITY_SYSTEM, BlockType::A_MAT, node}, col1, col2, scalar, constant);
      }
   }
   else {
      const int node = col1.node();

      /* Bi, Bli. */
      aggregate_columns_in_block({SystemType::EQUALITY_SYSTEM, BlockType::B_MAT, node}, col1, col2, scalar, constant);
      aggregate_columns_in_block({SystemType::EQUALITY_SYSTEM, BlockType::BL_MAT, node}, col1, col2, scalar, constant);

      /* Di, Dli. */
      aggregate_columns_in_block({SystemType::INEQUALITY_SYSTEM, BlockType::B_MAT, node}, col1, col2, scalar, constant);
      aggregate_columns_in_block({SystemType::INEQUALITY_SYSTEM, BlockType::BL_MAT, node}, col1, col2, scalar, constant);
   }

   double& cost2 = presol_get_column_objective(col2);
   double& cost1 = presol_get_column_objective(col1);
   double offset = cost2 * constant;

   cost1 += scalar * cost2;
   cost2 = 0.0;

   /* Local offset changes need to be buffered. */
   if (!col1.is_linking_col()) {
      presProb->objective_constant += offset;
   }
   else {
      outdated_obj_vector = true;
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

   const auto col1_ptr = mat_tp.getRowPtr(jcol1);

   /* For each row, remember the position col1 is in it. */
   std::vector<int> col1_in_row(mat.n_rows(), -1);
   for (int64_t inz1 = col1_ptr.start; inz1 < col1_ptr.end; ++inz1) {
      col1_in_row[col_idx[inz1]] = inz1;
   }

   /* Iterate col2. For rows where we have no col1 entry, replace the col2 one by col1. For rows where we already have col1, change its entry and
    * remove col2. */
   const auto col2_ptr = mat_tp.getRowPtr(jcol2);
   const bool do_not_buffer_changes = col1.is_linking_col();

   for (int64_t inz2 = col2_ptr.end - 1; inz2 >= col2_ptr.start; --inz2) {
      const int irow = col_idx[inz2];
      const ROW_INDEX row = block.row_from_block(irow);
      const double coef2 = col_val[inz2];
      double coef1 = 0.0;

      /* add a_ij2 (scalar x_j1 + constant) to x_j1. */
      const double rhs_change = -coef2 * constant;
      const double coef_change = coef2 * scalar;

      adjustMatrixRhsLhsBy(row, rhs_change, do_not_buffer_changes);

      if (col1_in_row[irow] != -1) {
         /* Row contains col1 already. Add coef_change to it. */
         int64_t row_idx_col1 = mat_tp.get_map(col1_in_row[irow]);
         assert(mat.get_idx(row_idx_col1) == jcol1);

         coef1 = mat.get_coef(row_idx_col1);

         /* Update jcol1 and remove jcol2. */
         mat.change_coef(coef1 + coef_change, irow, row_idx_col1);
         mat_tp.remove_entry_at_pos(jcol2, inz2);

         /* This changes irow's nnz by -1. */
         reduceNnzCounterRowBy(row, -1, do_not_buffer_changes);
      }
      else {
         const int64_t row_idx_col2 = mat_tp.get_map(inz2);
         assert(mat.get_idx(row_idx_col2) == jcol2);

         /* Row does not yet contain col1. Replace col2 with col1. */
         mat.replace_entry_at_pos(irow, row_idx_col2, jcol1, coef_change);

         /* Row nnz do not change, col1's nonzeros increase by 1. */
         increaseNnzCounterColumnBy(col1, 1, do_not_buffer_changes);
      }

      adjust_row_activity_from_coef_change(row, col1, coef1, coef1 + coef_change);
      adjust_row_activity_from_coef_change(row, col2, coef2, 0.0);
   }

   /* Remove all non-zeros of col2 from the nnz counters. */
   reduceNnzCounterColumnBy(col2, col2_ptr.end - col2_ptr.start, do_not_buffer_changes);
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
SparseMatrix* PresolveData::getSparseGenMatrix(const BLOCK_INDEX& block) const
{
   assert(block.is_node_valid(nChildren));
   assert(!nodeIsDummy(block.node()));

   const DistributedMatrix& mat = getSystemMatrix(block.system_type());
   return getSparseGenMatrixFromStochMat(mat, block.node(), block.block_type());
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
