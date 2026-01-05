/*
 * PresolveData.h
 *
 *  Created on: 06.04.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_PRESOLVEDATA_H_
#define PIPS_IPM_CORE_QPPREPROCESS_PRESOLVEDATA_H_

#include "BoundChangeType.h"
#include "PropagationType.h"
#include "DistributedMatrixIndex.hpp"
#include "DistributedProblem.hpp"
#include "PresolveStatistics.h"
#include "SparseStorageDynamic.h"
#include "StochPostsolver.h"

#include <algorithm>
#include <list>
#include <limits>
#include <memory>
#include <queue>

class PresolveData {
public:
   StochPostsolver* const postsolver;

private:
   DistributedProblem* presProb;

   /** Statistics object tracking all the changes made by presolvers by calling member functions; statistics_local keeps track of changes that have
    * not yet been communicated globally. E.g., all changes are stored in statistics_local until synchronize_statistics() is called which allreduces
    * the local objects and stores the sum of local changes into statistics_synced. */
   PresolveStatistics statistics_local{};
   PresolveStatistics statistics_global{};

   const int length_array_outdated_indicators{6};
   bool* array_outdated_indicators;
   bool& outdated_lhsrhs;
   bool& outdated_nnzs;
   bool& outdated_linking_var_bounds;
   /* Whether or not changes are stored in activity and unbounded counter changes arrays. */
   bool& outdated_activities;
   bool& outdated_obj_vector;

   /* number of non-zero elements of each row / column */
   std::unique_ptr<DistributedVector<int>> nnzs_row_A;
   std::unique_ptr<DistributedVector<int>> nnzs_row_C;
   std::unique_ptr<DistributedVector<int>> nnzs_col;

   /* Arrays for buffering nonzero changes. */
   std::unique_ptr<DenseVector<int>> nnzs_row_A_chgs{};
   std::unique_ptr<DenseVector<int>> nnzs_row_C_chgs{};
   std::unique_ptr<DenseVector<int>> nnzs_col_chgs{};

   /* Arrays for storing activities and unbounded counters for each row. The PresolveData constructor computes all activities and unbounded counters.
    * Unbounded counters store per row the number of variables unbounded in upper and lower row activity direction.
    * Activities store the finite partial min/max row activity of all bounded variables. Rows with zero bounded variables in min/max activity have
    * their activity == 0.0.
    *
    * For linking constraints, this information can get outdated if, e.g., a local column which appears in a linking row is modified. Changes to the
    * activities and unbounded counters of linking rows can be stored in the act*_*_chgs and act*_*_ubndd_chgs arrays.
    * Calling allreduceAndApplyLinkingRowActivities allreduces and applies these arrays, synchronizing linking row activity and unbounded counters
    * between the MPI processes.
    *
    * TODO: ideally, we can have a DistributedVector<activity> with something like
    * struct activity {
    *   minact;
    *   maxact;
    *   minact_nnz;
    *   maxact_nnz;
    * }
    * for more efficient access.
    */
   std::unique_ptr<DistributedVector<double>> actmax_eq_part{};
   std::unique_ptr<DistributedVector<double>> actmin_eq_part{};

   std::unique_ptr<DistributedVector<int>> actmax_eq_ubndd{};
   std::unique_ptr<DistributedVector<int>> actmin_eq_ubndd{};

   std::unique_ptr<DistributedVector<double>> actmax_ineq_part{};
   std::unique_ptr<DistributedVector<double>> actmin_ineq_part{};

   std::unique_ptr<DistributedVector<int>> actmax_ineq_ubndd{};
   std::unique_ptr<DistributedVector<int>> actmin_ineq_ubndd{};

   /* Whether a row is marked for propagation. */
   std::unique_ptr<DistributedVector<int>> eq_marked_for_propagation{};
   std::unique_ptr<DistributedVector<int>> ineq_marked_for_propagation{};

   /* Arrays for buffering nonzero and activity changes to linking rows. */
   std::unique_ptr<DenseVector<double>> actmax_eq_chgs{};
   std::unique_ptr<DenseVector<double>> actmin_eq_chgs{};
   std::unique_ptr<DenseVector<double>> actmax_ineq_chgs{};
   std::unique_ptr<DenseVector<double>> actmin_ineq_chgs{};

   std::unique_ptr<DenseVector<int>> actmax_eq_ubndd_chgs{};
   std::unique_ptr<DenseVector<int>> actmin_eq_ubndd_chgs{};
   std::unique_ptr<DenseVector<int>> actmax_ineq_ubndd_chgs{};
   std::unique_ptr<DenseVector<int>> actmin_ineq_ubndd_chgs{};

   /* handling changes in bounds */
   std::unique_ptr<DenseVector<double>> bound_chgs_A{};
   std::unique_ptr<DenseVector<double>> bound_chgs_C{};

   const int my_rank{PIPS_MPIgetRank()};
   const bool distributed{PIPS_MPIgetDistributed()};

   const double INF_NEG;
   const double INF_POS;

   // number of children
   const int nChildren;

   /* should we track a row/column through the presolving process - set in StochOptions */
   bool track_row;
   bool track_col;

   const ROW_INDEX tracked_row;
   const COL_INDEX tracked_col;

   // objective offset changes created by presolving
   double obj_offset_chgs{0.0};
   std::unique_ptr<DenseVector<double>> objective_vec_chgs{};

   // store row that was used to find bound
   // TODO a vector of ROW_INDEX would be nicer
   std::unique_ptr<DistributedVector<int>> lower_bound_implied_by_system{};
   std::unique_ptr<DistributedVector<int>> lower_bound_implied_by_row{};
   std::unique_ptr<DistributedVector<int>> lower_bound_implied_by_node{};

   std::unique_ptr<DistributedVector<int>> upper_bound_implied_by_system{};
   std::unique_ptr<DistributedVector<int>> upper_bound_implied_by_row{};
   std::unique_ptr<DistributedVector<int>> upper_bound_implied_by_node{};

   /* storing biggest and smallest absolute nonzero-coefficient in system matrix (including objective vector) */
   // TODO: remove?
   std::unique_ptr<DistributedVector<double>> absmin_col{};
   std::unique_ptr<DistributedVector<double>> absmax_col{};

   /* Reusable buffer used currently only in aggregate_columns_in_block. Can only grow in size and users must initialize it to -1 when extending and
    * return it filled with -1 when using it. Retrieve this buffer with a size via get_buffer(size). */
   std::vector<int> buffer;

public:
   PresolveData(const DistributedProblem& sorigprob, StochPostsolver* postsolver);
   ~PresolveData();

   /** Communicate the local changes made by the presolvers. */
   void synchronize_statistics();

   /** Retrieve the presolve data statistics. */
   PresolveStatistics get_statistics() const { return statistics_global; };

   [[nodiscard]] const DistributedProblem& getPresProb() const { return *presProb; };
   [[nodiscard]] DistributedProblem* getPresProbPtr() const { return presProb; };
   [[nodiscard]] StochPostsolver& getPostsolver() const { return *postsolver; };

   [[nodiscard]] double getObjOffset() const { return presProb->objective_constant; };
   [[nodiscard]] int getNChildren() const { return nChildren; };

   [[nodiscard]] int n_linking_rows(SystemType system_type) const;
   [[nodiscard]] int n_linking_vars() const;

   /** Returns {min_activity, max_activity, min_unbounded, max_unbounded} for given row; min/max_activity are +-INF if there is more than 1 unbounded
    * columns in the respective direction. If with_buffered_changes = false, then the current linking row activites do not contain the locally
    * buffered changes. */
   [[nodiscard]] std::tuple<double, double, int, int> getRowActivities(const ROW_INDEX& row, bool with_buffered_changes = true) const;

   /** return the propagation status vector for a given block */
   [[nodiscard]] const DenseVector<int>& get_row_propagation_status(const BLOCK_INDEX& block) const;

   /** return the propagation status for a given row */
   [[nodiscard]] int get_row_propagation_status(const ROW_INDEX& row) const;

   /** reset the propagation status for a given row */
   void reset_row_propagation_status(const ROW_INDEX& row);

   /** returns the objective coefficient for the given column; includes local changes */
   [[nodiscard]] double get_objective(const COL_INDEX& col) const;

   /** Returns {lhs, rhs} the lower and upper bound of any row. Returns lhs == rhs for equality rows.
    * @note adds the current bound_chgs buffers to the returned bounds.
    * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
    */
   [[nodiscard]] std::pair<double, double> get_bounds(const ROW_INDEX& row, bool with_buffered_changes = true) const;
   /** Returns {lb, ub} for given column. */
   [[nodiscard]] std::pair<double, double> get_bounds(const COL_INDEX& col) const;

   /** Returns the lower/upper bound indicators for any row. Returns {1,1} for equality rows.
    * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
    */
   [[nodiscard]] std::pair<int, int> get_bound_indicators(const ROW_INDEX& row) const;

   /** returns the upper and lower bound indicators for any column. */
   [[nodiscard]] std::pair<int, int> get_bound_indicators(const COL_INDEX& col);

   /** Returns the lhs vector for the given row block. */
   [[nodiscard]] const DenseVector<double>& get_left_hand_sides(const BLOCK_INDEX& block) const;

   /** Returns the rhs vector for the given row block. */
   [[nodiscard]] const DenseVector<double>& get_right_hand_sides(const BLOCK_INDEX& block) const;

   /** Returns the system's lhs vector. Returns rhs for equalities. */
   [[nodiscard]] const DistributedVector<double>& get_left_hand_sides(SystemType system_type) const {
      return (system_type == SystemType::EQUALITY_SYSTEM) ? dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs)
                                                          : dynamic_cast<DistributedVector<double>&>(*presProb->inequality_lower_bounds);
   }

   /** Returns the system's rhs vector. */
   [[nodiscard]] const DistributedVector<double>& get_right_hand_sides(SystemType system_type) const {
      return (system_type == SystemType::EQUALITY_SYSTEM) ? dynamic_cast<DistributedVector<double>&>(*presProb->equality_rhs)
                                                          : dynamic_cast<DistributedVector<double>&>(*presProb->inequality_upper_bounds);
   }

   /** Returns the lower bounds vector for the given column block. */
   [[nodiscard]] const DenseVector<double>& get_lower_bounds(const BLOCK_INDEX& block) const;

   /** Returns the upper bounds vector for the given column block. */
   [[nodiscard]] const DenseVector<double>& get_upper_bounds(const BLOCK_INDEX& block) const;

   /** Returns the objective vector for the given column block. */
   [[nodiscard]] const DenseVector<double>& get_objective(const BLOCK_INDEX& block) const;

   /** Returns the non-zero vector for the given column block. */
   [[nodiscard]] const DenseVector<int>& get_nnz_col(int node) const;

   /** Returns the non-zero vector for the given row block. */
   [[nodiscard]] const DenseVector<int>& get_nnz_row(const BLOCK_INDEX& block) const;

   /** Returns the non-zeros for a given row. */
   [[nodiscard]] int get_nnz(const ROW_INDEX& row, bool with_buffered_changes = true) const;

   /** Returns the non-zeros for a given column. */
   [[nodiscard]] int get_nnz(const COL_INDEX& col) const;

   /** Returns the row non-zeros associated with a given block. */
   [[nodiscard]] const DenseVector<int>& get_nnz(const BLOCK_INDEX& block);

   [[nodiscard]] double getRowCoeff(const ROW_INDEX& row, const COL_INDEX& col) const;

   /** Returns the row non-zero vector for either equalities or inequalities. */
   [[nodiscard]] DistributedVector<int>& get_nnzRow(SystemType system_type) const {
      return (system_type == SystemType::EQUALITY_SYSTEM) ? *nnzs_row_A : *nnzs_row_C;
   }
   [[nodiscard]] DistributedVector<int>& get_nnzRowA() const { return *nnzs_row_A; };
   // todo maybe this is a problem - these counters might not be up to date
   [[nodiscard]] DistributedVector<int>& get_nnzRowC() const { return *nnzs_row_C; };
   [[nodiscard]] DistributedVector<int>& get_nnzCol() const { return *nnzs_col; };

   /** Return the SparseMatrix defined by the given block index. */
   [[nodiscard]] const SparseMatrix* getSparseGenMatrix(const BLOCK_INDEX& block) const;
   [[nodiscard]] SparseMatrix* getSparseGenMatrix(const BLOCK_INDEX& block);

   /** Return the SparseMatrix defined by the intersection of row and col. */
   [[nodiscard]] const SparseMatrix* getSparseGenMatrix(const ROW_INDEX& row, const COL_INDEX& col) const;
   [[nodiscard]] SparseMatrix* getSparseGenMatrix(const ROW_INDEX& row, const COL_INDEX& col);

   /** Return the distributed system matrix. */
   [[nodiscard]] const DistributedMatrix& getSystemMatrix(SystemType system_type) const;
   [[nodiscard]] DistributedMatrix& getSystemMatrix(SystemType system_type);

   void delete_transposed();
   DistributedProblem* finalize();

   /* reset originally free variables' bounds to +- inf iff their current bounds are still implied by the problem */
   void resetOriginallyFreeVarsBounds(const DistributedProblem& orig_prob);

   /* whether or not there is currently changes buffered that need synchronization among all procs */
   bool reductionsEmpty();

   /* checks activities, non-zeros and root node */
   [[nodiscard]] bool presolve_dataInSync() const;

   /// synchronizing the problem over all mpi processes if necessary
   /** Communicate linking variable bounds to all other processes. This method assumes that a linking variable bound change was got tighter. If
    * linking variable bound is lifted, this either needs to be done by all processes at the same time in update_bound or communicated by the
    * presolver differently. */
   void allreduceLinkingVarBounds();
   /** Allreduce changes in the activities of linking rows and update the respective linking row activities. */
   void allreduceAndApplyLinkingRowActivities();
   void allreduceAndApplyNnzChanges();
   void allreduceAndApplyBoundChanges();
   void allreduceAndApplyObjVecChanges();
   void allreduceObjOffset();

   [[nodiscard]] bool was_removed(const COL_INDEX& col) const;
   [[nodiscard]] bool was_removed(const ROW_INDEX& row) const;

   /// Interface methods for modifying the problem. No postsolve called.

   /** Given a non-linking row, append it to the system and node specified. Returns index of the newly appended row.
    *
    * Can only append rows to B_0 (node == -1) or [A_i B_i] (node != -1). If appending to the equality system, lhs needs to be equal to rhs.
    * For either operation, val_b,idx_b, and nnz_b are appended to B_i. When appending to [A_i B_i], val_a, idx_a, and nnz_a are appended to A_i.
    *
    * It is always required that val_b/idx_b != nullptr, nnz_b > 0.
    */
   ROW_INDEX append_row(SystemType system, int node, const double* val_b, const int* idx_b, int nnz_b, const double* val_a, const int* idx_a,
         int nnz_a, double lhs, double rhs);

   /** Given a source_row a'x, append lhs <= alpha * a'x <= rhs it to the target system. For equalities, requires lhs == rhs. */
   ROW_INDEX append_row_to_system(SystemType target_system, const ROW_INDEX& source_row, double lhs, double rhs, double alpha = 1.0);

   // TODO: move me to parallelRowPresolver
   void startParallelRowPresolve();

   // TODO: move me to parallelRowPresolver
   void removeRedundantParallelRow(const ROW_INDEX& rm_row, const ROW_INDEX& par_row);

   // TODO: move me to parallelRowPresolver
   void tightenRowBoundsParallelRow(const ROW_INDEX& row_tightened, const ROW_INDEX& row_tightening, double clow_new, double cupp_new, double factor);

   void transfrom_ineqalities_to_equalities();

   /* call whenever a single entry has been deleted from the matrix; deletion is assumed to be of low impact */
   void delete_tiny_entry_at_index(const ROW_INDEX& row, const COL_INDEX& col, int64_t col_index);

   /* methods for verifying state of presolve_data or querying the problem */
   [[nodiscard]] bool verifyNnzcounters() const;
   [[nodiscard]] bool verifyActivities() const;

   [[nodiscard]] bool nodeIsDummy(int node) const;
   [[nodiscard]] bool hasLinking(SystemType system_type) const;

   bool varBoundImpliedFreeBy(bool upper, const COL_INDEX& col, const ROW_INDEX& row);

   [[nodiscard]] bool isTrackedColumn(const COL_INDEX col) const;
   [[nodiscard]] bool isTrackedRow(const ROW_INDEX row) const;

private:
   [[nodiscard]] bool iTrackColumn() const;
   [[nodiscard]] bool iTrackRow() const;

public:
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
   void fix_column(const COL_INDEX& col, double value, bool& infeasible, bool force_fixing = false, bool update_row_activities = true,
         std::queue<ROW_INDEX>* singleton_queue = nullptr);
   void fix_column(const COL_INDEX& col, double value, bool& infeasible, std::queue<ROW_INDEX>* singleton_queue) {
      return fix_column(col, value, infeasible, false, true, singleton_queue);
   }

   /** removes a column from the problem
    *
    * This method performs a fixing of a variable to zero. However, there is no check to ensure that 0.0 is within the variable bounds. This check is
    * not required because the column is being fixed in order to remove it from the problem.
    *
    * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column
    * is actually being permuted.
    */
   void remove_column(const COL_INDEX& col, bool update_row_data = true);

   /** Given a local column only appearing in inequality rows, append it to C_i Dl_0 for i == row_node. Returns index of the newly appended column.
    *
    * All processes must call this method simultaneously. Only one process must call this method with row_node != -1 and non-empty C_i arrays, e.g.
    * only one process calls this method with val_c != nullptr and idx_c != nullptr. All other data must be the same for each calling process.
    *
    * The linking part of the column must not be empty, e.g., nnz_dl > 0.
    *
    * Setting update_row_data to false will append the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the
    * column is actually being permuted. In that case, we call both, fix_column and append_col with update_row_data == false to not unnecessarily
    * trigger an update of row activities/non-zeros.
    */

   COL_INDEX append_ineq_column_to_linking_columns(int row_node, const double* val_c, const int* idx_c, int nnz_c, const double* val_dl,
         const int* idx_dl, int nnz_dl, double lb, double ub, double cost, bool update_row_data);

   /** Given a local column, append it to [B^T | Bl^T | D^T | Dl^T ]^T of the specified node. Returns index of the newly appended column. The column
    * cannot be fully empty and at least one of nnz_b/nnz_d must be > 0; else it should actually be moved to B/Dl0 (see permutation presolver).
    *
    * If node == -1, then nnz_b + nnz_d must be 0 (val_b/d etc. are ignored in this case) and the column is appended to B/Dl0 (all A/Ci are empty).
    *
    * Setting update_row_data to false will append the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the
    * column is actually being permuted. In that case, we call both, fix_column and append_col with update_row_data == false to not unnecessarily
    * trigger an update of row activities/non-zeros.
    */
   COL_INDEX append_column(int node, const double* val_b, const int* idx_b, int nnz_b, const double* val_bl, const int* idx_bl, int nnz_bl,
         const double* val_d, const int* idx_d, int nnz_d, const double* val_dl, const int* idx_dl, int nnz_dl, double lb, double ub, double cost,
         bool update_row_data);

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
   void update_bound(const COL_INDEX& col, double new_bound, BoundChangeType type, bool force_tightening, bool& updated, bool& infeasible,
         std::queue<ROW_INDEX>* propagation_queue = nullptr);

   /** Change both, lower and upper bound of a column simultaneously.
    *
    * Wrapper around update_bound.
    */
   void update_bound(const COL_INDEX& col, double new_lower, double new_upper, bool force_tightening, bool& updated, bool& infeasible);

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
   void remove_row(const ROW_INDEX& row, std::queue<COL_INDEX>* singleton_queue = nullptr);

   /** Removes a row from the specified matrix block only, the row stays active.
    * Activities are not adapted here, the caller needs to make sure these are updated.
    *
    * For B0/D0 rows, remove_row must be called instead to fully remove the row (e.g. set lhs/rhs to zero).
    *
    * If a local A_i row is removed, non-zero changes to linking variables are buffered and outdated_nnzs is set.
    * If a local BL_i row is removed, non-zero changes to linking rows are buffered and outdated_nnzs is set.
    */
   void remove_row_from_block(const ROW_INDEX& row, const BLOCK_INDEX& block, std::queue<COL_INDEX>* singleton_queue = nullptr);

   /** Changes the coefficients of a row in the given block to the sparse row coef, idx.
    *
    * Non-zero changes are buffered for A_MAT blocks.
    *
    * @note: BL_MAT currently not supported.
    * @note: idx must be storted ascendingly!
    * @note: idx is modified temporarily by this method, so it cannot be const. It is returned unchanged.
    */
   void change_coefs_row_block(int irow, const BLOCK_INDEX& block, const std::vector<double>& coef, std::vector<int>& idx, int nnz);

   /** Change the right-hand side/left hand side of a given row.
    *
    * @note: Linking rows are currently not supported.
    * @note: Nothing is buffered.
    * @note: Cannot change the type of a row from EQ to INEQ or vice versa.
    */
   void change_row_rhs(const ROW_INDEX& row, double lhs_new, double rhs_new);

   /** changes the objective coefficient for the given column by the supplied amount. If the column is not a linking
    * variable, or is marked as being at the root, then the objective change will be immediately applied. If the column is
    * linking, then the objective change will be added to the change buffer and then updated at the next allreduce.
    */
   void change_objective_coefficient(const COL_INDEX& col, double change_value, bool col_at_root);

   /** changes the objective offset by the supplied amount. If the objective offset change comes from a linking variable,
    * then the buffer_change flag should be set. In this case, the change is buffered, and then applied at the next
    * allreduce call.
    */
   void change_objective_offset(double change_value, bool buffer_change);

   /* Multi-aggregate column col in the objective with row. */
   void multi_aggregate_in_objective(const ROW_INDEX& row, const COL_INDEX& col, double obj_coef, double col_coef, BoundChangeType dir);

   /** Mark the linking variable bounds as outdated. Setting this, will make a subsequent call to allreduceLinkingVarBounds min/max the linking
    * variable bound arrays over all processes and set the tightest lower and upper bounds as the new linking variable bounds.
    * Bounds communicated this way can only get tighter, communicating a bound lifting/increase is not possible. */
   // TODO: make this private; currenlty used in StochPresolverParallelRows.C
   void mark_linking_var_bounds_outdated();

   // TODO: make this private; currenlty used in StochPresolverParallelRows.C
   void addCoeffColToRow(double coeff, const COL_INDEX& col, const ROW_INDEX& row);

   void markRowAsImplyingColumnBound(const COL_INDEX& col, const ROW_INDEX& row, bool upper_bound);

   /** Aggregate col2 = scalar * col1 + constant; col2 is removed from the problem.
    *
    * @note: does not check whether the aggregation is valid with respect to the bounds
    * @note: Currently only works with variables in the same column block.
    * TODO: allow aggregations of local columns with linking columns? How to communicate changes in Bl_0/Dl_0?
    */
   void aggregate_columns(const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double constant);

   /** Computes the activity of a single row. For linking rows, the partial activities get buffered and the caller needs to make sure that all
    * processes call this method for the same linking row at some point and afterwards, synchronize their activities via
    * 'allreduceAndApplyLinkingRowActivities'. */
   void compute_row_activity(const ROW_INDEX& row);

private:
   /** Block method of aggregate_columns(). Aggregate col2 = scalar * col1 + constant; col2 is removed from the problem. */
   void aggregate_columns_in_block(const BLOCK_INDEX& block, const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double constant);

   /** Block method for fix_column(). Generally, non-zero changes and lhs/rhs changes and row activity changes are buffered for changes to linking
    * columns from local Ai blocks and changes to linking rows from local Bli blocks.
    *
    * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column
    * is actually being permuted. In that case, we call both, fix_column_in_block and append_col_to_block for two blocks of the same block-row with
    * update_row_data == false to not unnecessarily trigger an update of row activites/non-zeros.
    *
    * If affected_rows_propagate == true, affected rows are marked for propagation (!update_row_data => !affected_rows_propagate).
    */
   void fix_column_in_block(
         const COL_INDEX& col, const BLOCK_INDEX& block, double value, bool update_row_data, bool affected_rows_propagate, std::queue<ROW_INDEX>* singleton_queue);

   void varboundImpliedFreeFullCheck(bool& upper_implied, bool& lower_implied, const COL_INDEX& col, const ROW_INDEX& row) const;

   /// methods for printing debug information
   // initialize row and column nnz counter
   void initNnzCounter(DistributedVector<int>& nnzs_row_A, DistributedVector<int>& nnzs_row_C, DistributedVector<int>& nnzs_col) const;

   void initAbsminAbsmaxInCols(DistributedVector<double>& absmin, DistributedVector<double>& absmax) const;

   void setUndefinedVarboundsTo(double value);
   void setUndefinedRowboundsTo(double value);

   long resetOriginallyFreeVarsBounds(const DenseVector<double>& ixlow_orig, const DenseVector<double>& ixupp_orig, int node);

   /** this methods does not call any postsolve procedures but simply changes the bounds (lhs, rhs) by value;
    * it does not mark affected rows for propagation */
   void adjustMatrixRhsLhsBy(const ROW_INDEX& row, double value, bool at_root);

   /// methods for modifying the problem

   /** Change the row activity given a coeficient change from coef_old to coef_new (and col \in [lb, ub]).
    *
    * @note Adjusts unbounded counters in case coef_old == 0.0 or coef_new == 0.0.
    * @note If row is a linking row and col is a linking column, these changes do not get buffered in the changes arrays. Only changes from local
    * columns to linking rows get buffered. */
   void adjust_row_activity_from_coef_change(const ROW_INDEX& row, const COL_INDEX& col, double coef_old, double coef_new);

   /** Goes through given column and adjusts row activities according to the given bound change.
    *
    * If col is a process local (non-linking) column, then activity and unbounded changes in linking rows get buffered and outdated_activities is set
    * to true. The updated activites and unbounded counters can synchronized by calling 'allreduceAndApplyLinkingRowActivities'.
    *
    * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
    */
   void updateRowActivities(const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type, std::queue<ROW_INDEX>* propagation_queue);

   /** Goes through given column in block and adjusts row activities according to the given bound change. If block is part of the linking rows and
    * column not a linking variable, outdated_activities potential changes get buffered and outdated_activities is set to true.
    *
    * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
    */
   void updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type,
         std::queue<ROW_INDEX>* propagation_queue);

   /** Goes through given column in block and adds the changes to the row activities to the given arrays. Returns whether anything has been updated.
    * Marks affected rows for propagation.
    *
    * @note If propagation queue != nullptr, append all rows that are marked for propagation by this bound change to the queue.
    */
   bool updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double new_bound, double old_bound, BoundChangeType type,
         DenseVector<double>& actmin, DenseVector<double>& actmax, DenseVector<int>& actmin_unbounded, DenseVector<int>& actmax_unbounded,
         DenseVector<int>& marked_for_propagation, std::queue<ROW_INDEX>* propagation_queue);

   /** Computes all partial row activities and unbounded counters. If linking_only, only recomputes linking rows. Sets activity/unbounded changes
    * arrays to zero. After calling this, all linking row activities/unbounded counters in sync. */
   void recompute_activities(bool linking_only = false);

   /** Computes all partial activities and unbounded counters of given system. */
   void recompute_activities(SystemType system, bool linking_only);

   /** Computes all partial activities and unbounded counters of given system. */
   void recompute_activities(SystemType system, bool linking_only, DistributedVector<double>& actmin_part, DistributedVector<double>& actmax_part,
         DistributedVector<int>& actmin_unbounded, DistributedVector<int>& actmax_unbounded) const;

   /** For a given block, add activities and unbounded variables to act*_part and act*_unbounded arrays. */
   void add_activity_of_block(const BLOCK_INDEX& block, DistributedVector<double>& actmin_part, DistributedVector<double>& actmax_part,
         DistributedVector<int>& actmin_unbounded, DistributedVector<int>& actmax_unbounded) const;

   /** For a given block, add the partial row activities and unbounded variabels to act*_part and act*_unbounded. */
   void add_row_activity_of_block(
         const BLOCK_INDEX& block, int row, double& actmin_part, int& actmin_unbounded, double& actmax_part, int& actmax_unbounded) const;
   /** For a given matrix and column bounds, add the partial row activities and unbounded variabels to act*_part and act*_unbounded. */
   void add_row_activity_of_block(const SparseStorageDynamic& matrix, int row, double& actmin_part, int& actmin_unbounded, double& actmax_part,
         int& actmax_unbounded, const DenseVector<double>& lb, const DenseVector<double>& ub) const;

   /** Append alpha * irow in source_block to target_block. Returns index of appended row in target block.
    * Both blocks need to have the same column length.
    *
    * The 'buffer_nonzero_changes' flag controls whether non-zero column changes caused by the removal of local rows get buffered or not.
    */
   int append_row_to_block(const BLOCK_INDEX& target_block, const BLOCK_INDEX& source_block, int irow, double alpha);

   /** Append alpha * val, idx, and nnz to the matrix specified by block. If nnz = 0, require val = idx = nullptr and append an empty row. Returns
    * index of appended row in block.
    *
    * The 'buffer_nonzero_changes' flag controls whether non-zero column changes caused by the removal of local rows get buffered or not.
    */
   int append_row_to_block(const BLOCK_INDEX& block, const double* val, const int* idx, int nnz, double alpha);

   /** Block method for append_column(). Append val, idx, and nnz as a column to the matrix specified by block (non-linking). If nnz == 0, appends an
    * empty column. Returns index of appended column in block.
    *
    * Setting update_row_data to false will fix the column, but not change row activities, row nonzeros or row lhs/rhs. This is helpful if the column
    * is actually being permuted. In that case, we call both, fix_column_in_block and append_col_to_block for two blocks of the same block-row with
    * update_row_data == false to not unnecessarily trigger an update of row activites/non-zeros.
    */
   int append_col_to_block(const BLOCK_INDEX& block, const double* val, const int* idx, int nnz, bool update_row_data);

public:
   // TODO : these should be private; currently used in StochPresolverParallelRows.C
   void reduceNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root);
   void reduceNnzCounterColumnBy(const COL_INDEX& col, int amount, bool at_root);

private:
   void increaseNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root);

   void changeNnzCounterRow(const ROW_INDEX& row, int amount, bool at_root);

   void increaseNnzCounterColumnBy(const COL_INDEX& col, int amount, bool at_root);

   void changeNnzCounterColumn(const COL_INDEX& col, int amount, bool at_root);

   /** Return whether a bound change is infeasible. */
   void checkBoundInfeasible(const COL_INDEX& col, double new_bound, BoundChangeType type, bool& infeasible) const;

   /** Return whether a bound change is infeasible. */
   void checkBoundsInfeasible(const COL_INDEX& col, double xlow, double xupp, bool& infeasible) const {
      if (xlow != INF_NEG)
         checkBoundInfeasible(col, xlow, BoundChangeType::LOWER, infeasible);
      if (xupp != INF_POS)
         checkBoundInfeasible(col, xupp, BoundChangeType::UPPER, infeasible);
   };

   void transform_inequalities_into_equalities(int node);
   void transform_inequalities_into_equalities(int node, bool linking);

   void append_bounds_inequalities_to_equalities_transformation(int node, bool linking, int n_slack_variables);
   void append_new_slacks_to_objective_vector(int node, int n_new_slack_variables);
   void extend_q_matrix_by_new_variables(int node, int n_variables);
   void adjust_nonzeros_after_inequalities_to_equalities_transformation(int node, bool linking, const DenseVector<int>& nonzero_pattern_slacks);
   void transform_matrices_inequalities_into_equalities(int node, int n_new_slack_variables, const std::vector<double>& diagonal_for_identity);
   void transform_linking_matrices_inequalities_into_equalities(int n_new_slack_variables, const std::vector<double>& diagonal_for_identity);
   void extend_linking_variable_child_matrices_by(int n_new_slack_variables);
   std::vector<double> get_slack_diagonal_for_inequality_equality_tranformation(int node, bool linking);

   /** Retrieve the integer buffer from PresolveData. The integer buffer is initialized to -1 everywhere and must be returned like this as well. */
   std::vector<int>& get_buffer(int size);

public:
   void writeRowLocalToStreamDense(std::ostream& out, const ROW_INDEX& row) const;
   void printRowColStats() const;

private:
   void writeMatrixRowToStreamDense(std::ostream& out, const SparseMatrix& mat, int node, int row, const DenseVector<double>& ixupp,
         const DenseVector<double>& xupp, const DenseVector<double>& ixlow, const DenseVector<double>& xlow) const;
   void printVarBoundStatistics(std::ostream& out) const;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_PRESOLVEDATA_H_ */
