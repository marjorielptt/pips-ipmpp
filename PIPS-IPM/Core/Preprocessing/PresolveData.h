/*
 * PresolveData.h
 *
 *  Created on: 06.04.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_PRESOLVEDATA_H_
#define PIPS_IPM_CORE_QPPREPROCESS_PRESOLVEDATA_H_

#include "DistributedProblem.hpp"
#include "StochPostsolver.h"
#include "SparseStorageDynamic.h"

#include <algorithm>
#include <list>
#include <limits>
#include <queue>
#include <memory>

class PresolveData {
private:
   DistributedProblem* presProb;

   StochPostsolver* const postsolver;
   const DistributedProblem& original_problem;

   const double limit_max_bound_accepted;

   const int length_array_outdated_indicators{6};
   bool* array_outdated_indicators;
   bool& outdated_lhsrhs;
   bool& outdated_nnzs;
   bool& outdated_linking_var_bounds;
   bool& outdated_activities;
   bool& outdated_obj_vector;
   bool& postsolve_linking_row_propagation_needed;

   /* counter to indicate how many linking row bounds got changed locally and thus need activity recomputation */
   int linking_rows_need_act_computation{0};

   /* number of non-zero elements of each row / column */
   std::unique_ptr<DistributedVector<int>> nnzs_row_A;
   std::unique_ptr<DistributedVector<int>> nnzs_row_C;
   std::unique_ptr<DistributedVector<int>> nnzs_col;

   /* size of non-zero changes array = #linking rows A + #linking rows C + # linking variables */
   std::vector<int> array_nnz_chgs;
   std::unique_ptr<DenseVector<int>> nnzs_row_A_chgs{};
   std::unique_ptr<DenseVector<int>> nnzs_row_C_chgs{};
   std::unique_ptr<DenseVector<int>> nnzs_col_chgs{};

   /* In the constructor all unbounded entries will be counted.
    * Unbounded entries mean variables with non-zero multiplier that are unbounded in either upper or lower direction.
    * Activities will be computed once the amount of unbounded variables in upper or lower direction falls below 2 so
    * that bound strengthening becomes possible.
    */
   /* StochVecs for upper and lower activities and unbounded entries */
   std::unique_ptr<DistributedVector<double>> actmax_eq_part{};
   std::unique_ptr<DistributedVector<double>> actmin_eq_part{};

   std::unique_ptr<DistributedVector<int>> actmax_eq_ubndd{};
   std::unique_ptr<DistributedVector<int>> actmin_eq_ubndd{};

   std::unique_ptr<DistributedVector<double>> actmax_ineq_part{};
   std::unique_ptr<DistributedVector<double>> actmin_ineq_part{};

   std::unique_ptr<DistributedVector<int>> actmax_ineq_ubndd{};
   std::unique_ptr<DistributedVector<int>> actmin_ineq_ubndd{};

   /// changes in boundedness and activities of linking rows get stored and synchronized
   std::vector<double> array_act_chgs;
   std::unique_ptr<DenseVector<double>> actmax_eq_chgs{};
   std::unique_ptr<DenseVector<double>> actmin_eq_chgs{};
   std::unique_ptr<DenseVector<double>> actmax_ineq_chgs{};
   std::unique_ptr<DenseVector<double>> actmin_ineq_chgs{};

   std::vector<int> array_act_unbounded_chgs;
   std::unique_ptr<DenseVector<int>> actmax_eq_ubndd_chgs{};
   std::unique_ptr<DenseVector<int>> actmin_eq_ubndd_chgs{};
   std::unique_ptr<DenseVector<int>> actmax_ineq_ubndd_chgs{};
   std::unique_ptr<DenseVector<int>> actmin_ineq_ubndd_chgs{};

   /* handling changes in bounds */
   std::vector<double> array_bound_chgs;
   std::unique_ptr<DenseVector<double>> bound_chgs_A{};
   std::unique_ptr<DenseVector<double>> bound_chgs_C{};

   /* storing so far found singleton rows and columns */
   std::queue<ROW_INDEX> singleton_rows;
   std::queue<COL_INDEX> singleton_cols;

   const int my_rank{PIPS_MPIgetRank()};
   const bool distributed{PIPS_MPIgetDistributed()};

   const double INF_NEG;
   const double INF_POS;

   // number of children
   const int nChildren;

   /* should we track a row/column through the presolving process - set in StochOptions */
   const bool track_row;
   const bool track_col;

   const ROW_INDEX tracked_row;
   const COL_INDEX tracked_col;

   // objective offset created by presolving
   double objOffset{0.0};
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
   std::unique_ptr<DistributedVector<double>> absmin_col{};
   std::unique_ptr<DistributedVector<double>> absmax_col{};

   bool in_bound_tightening{false};
   std::vector<int> store_linking_row_boundTightening_A;
   std::vector<int> store_linking_row_boundTightening_C;

public :

   PresolveData(const DistributedProblem& sorigprob, StochPostsolver* postsolver);
   ~PresolveData();

   [[nodiscard]] const DistributedProblem& getPresProb() const { return *presProb; };

   [[nodiscard]] double getObjOffset() const { return objOffset; };
   [[nodiscard]] int getNChildren() const { return nChildren; };

   /** Returns {min_activity, max_activity, min_unbounded, max_unbounded} for given row; min/max_activity are +-INF if there is more than 1 unbounded columns in the respective direction. */
   [[nodiscard]] std::tuple<double, double, int, int> getRowActivities(const ROW_INDEX& row) const;

   /** Returns {lower_implied, upper_implied} specifying whether col's lb/ub are implied by row. */
   [[nodiscard]] std::pair<bool, bool> is_varbound_implied_by_row(const COL_INDEX& col, const ROW_INDEX& row) const;

   /** Returns {lhs, rhs} the lower and upper bound of any row. Returns lhs == rhs for equality rows.
    * @note adds the current bound_chgs buffers to the returned bounds.
    * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
    */
   [[nodiscard]] std::pair<double,double> get_bounds(const ROW_INDEX& row) const;
   /** Returns {lb, ub} for given column. */
   [[nodiscard]] std::pair<double,double> get_bounds(const COL_INDEX& col) const;

   /** Returns the lower/upper bound indicators for any row. Returns {1,1} for equality rows.
    * @note rather use the defines in StochPresolverDef.h if it is known whether row is an (in)equality
    */
   [[nodiscard]] std::pair<int, int> row_get_bound_indicators(const ROW_INDEX& row) const;

   /** Returns the coefficient at (row, col); returns 0.0 if there is none. */
   [[nodiscard]] double get_coefficient(const ROW_INDEX& row, const COL_INDEX& col) const;

   /** Returns the row non-zero vector for either equalities or inequalities. */
   [[nodiscard]] const DistributedVector<int>& get_nnzRow(SystemType system_type) const { return (system_type == SystemType::EQUALITY_SYSTEM) ? *nnzs_row_A : *nnzs_row_C; }
   [[nodiscard]] const DistributedVector<int>& get_nnzRowA() const { return *nnzs_row_A; }; // todo maybe this is a problem - these counters might not be up to date
   [[nodiscard]] const DistributedVector<int>& get_nnzRowC() const { return *nnzs_row_C; };
   [[nodiscard]] const DistributedVector<int>& get_nnzCol() const { return *nnzs_col; };

   [[nodiscard]] int get_nnz(const ROW_INDEX& row) const;
   [[nodiscard]] int get_nnz(const COL_INDEX& col) const;

   std::queue<ROW_INDEX>& getSingletonRows() { return singleton_rows; };
   std::queue<COL_INDEX>& getSingletonCols() { return singleton_cols; };

   void delete_transposed();
   DistributedProblem* finalize();

   /** reset variable bounds to +-INFINITY if they are implied by problem rows; adjusts row activities */
   void reset_implied_variable_bounds();

   /* whether or not there is currently changes buffered that need synchronization among all procs */
   bool reductionsEmpty();

   /* checks activities, non-zeros and root node */
   [[nodiscard]] bool presolve_dataInSync() const;

   /// synchronizing the problem over all mpi processes if necessary

   /** Allreduce the linking variable bounds, e.g., get the min upper and max lower bounds of all linking variables over all MPI processes.
    * Updates activities and checks for infeasibility afterwards.
    *
    * If postsolver == true, also puts postsolve events for changes column bounds on the poststack. These will adjust the column slacks in postsolve.
    */
   void allreduceLinkingVarBounds(bool postsolve = false);
   void allreduceAndApplyLinkingRowActivities();

   void allreduceAndApplyNnzChanges();
   void allreduceAndApplyBoundChanges();
   void allreduceAndApplyObjVecChanges();
   void allreduceObjOffset();

   [[nodiscard]] bool was_removed(const COL_INDEX& col) const;
   [[nodiscard]] bool was_removed(const ROW_INDEX& row) const;

   /// interface methods called from the presolvers when they detect a possible modification
   void startColumnFixation();
   void fixColumn(const COL_INDEX& col, double value);
   void fixEmptyColumn(const COL_INDEX& col, double val);

   void removeSingletonRow(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff);
   void removeSingletonRowSynced(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff);

   void syncPostsolveOfBoundsPropagatedByLinkingRows();

   void startBoundTightening();
   bool rowPropagatedBounds(const ROW_INDEX& row, const COL_INDEX& col, double ubx, double lbx);
   void endBoundTightening();

   /** Put a linking variable sync event on the poststack. Necessary for presolvers that might change linking variable bounds without notifying the other presolvers. */
   void putLinkingVarsSyncEvent();
   void
   substituteVariableNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double scalar, double translation,
         double parallelity);
   void tightenBoundsNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double xlow_new, double xupp_new,
         double scalar, double translation, double parallel_factor);

   void removeRedundantParallelRow(const ROW_INDEX& rm_row, const ROW_INDEX& par_row);
   void removeRedundantRow(const ROW_INDEX& row);
   void remove_forcing_row(const ROW_INDEX& row, bool towards_max_activity);

   void removeRedundantSide(const ROW_INDEX& row, bool is_rhs);

   void startSingletonColumnPresolve();
   void fixColumnInequalitySingleton(const COL_INDEX& col, const ROW_INDEX& row, double value, double coeff);
   void removeImpliedFreeColumnSingletonEqualityRow(const ROW_INDEX& row, const COL_INDEX& col);
   void removeImpliedFreeColumnSingletonEqualityRowSynced(const ROW_INDEX& row, const COL_INDEX& col);

   void removeFreeColumnSingletonInequalityRow(const ROW_INDEX& row, const COL_INDEX& col, double coeff);
   void removeFreeColumnSingletonInequalityRowSynced(const ROW_INDEX& row, const COL_INDEX& col, double coeff);

   void tightenRowBoundsParallelRow(const ROW_INDEX& row_tightened, const ROW_INDEX& row_tightening, double clow_new, double cupp_new, double factor);

   void dualFixColumn(const COL_INDEX& col, bool fix_to_upper_bound);

   void transfrom_ineqalities_to_equalities();

   /* call whenever a single entry has been deleted from the matrix */
   void deleteEntryAtIndex(const ROW_INDEX& row, const COL_INDEX& col, int col_index);

   /* methods for verifying state of presolve_data or querying the problem */
   [[nodiscard]] bool verifyNnzcounters() const;
   [[nodiscard]] bool verifyActivities() const;

   [[nodiscard]] bool nodeIsDummy(int node) const;
   [[nodiscard]] bool hasLinking(SystemType system_type) const;

   /* compute and update activities */
   void recomputeActivities() { recomputeActivities(false); }

private:
   [[nodiscard]] bool iTrackColumn() const;
   [[nodiscard]] bool iTrackRow() const;

   void setRowBounds(const ROW_INDEX& row, double clow, double cupp);
   bool updateColBounds(const COL_INDEX& col, double xlow, double xupp);
   size_t reset_variable_bounds(const COL_INDEX& col, bool reset_lower, bool reset_upper);

   void setRowUpperBound(const ROW_INDEX& row, double rhs) {
      row.is_equality() ? setRowBounds(row, rhs, rhs) : setRowBounds(row, INF_NEG, rhs);
   }

   void setRowLowerBound(const ROW_INDEX& row, double lhs) {
      row.is_equality() ? setRowBounds(row, lhs, lhs) : setRowBounds(row, lhs, INF_POS);
   }

   bool updateColLowerBound(const COL_INDEX& col, double xlow) {
      return updateColBounds(col, xlow, INF_POS);
   }

   bool updateColUpperBound(const COL_INDEX& col, double xupp) {
      return updateColBounds(col, INF_NEG, xupp);
   }

   void adaptObjectiveSubstitutedRow(const ROW_INDEX& row, const COL_INDEX& col, double obj_coeff, double col_coeff);
   void addCoeffColToRow(double coeff, const COL_INDEX& col, const ROW_INDEX& row);

   /** Mark a row as implying a columns bound. This is used to potentially lift the variable's bounds again, after presolve and can be queried
    * in get_row_marked_as_implying_col_bound. */
   void mark_row_as_implying_col_bound(const COL_INDEX& col, const ROW_INDEX& row, bool upper_bound);
   /** Return the row which was marked to imply this column's upper/lower bound. Returns EMPTY_ROW if none was marked. */
   ROW_INDEX get_row_marked_as_implying_col_bound(const COL_INDEX& col, bool upper_bound);

   void markColumnRemoved(const COL_INDEX& col);

   [[nodiscard]] std::pair<double,double> row_compute_implied_varbounds(const COL_INDEX& col, const ROW_INDEX& row) const;

   /// methods for printing debug information
   // initialize row and column nnz counter
   void initNnzCounter(DistributedVector<int>& nnzs_row_A, DistributedVector<int>& nnzs_row_C, DistributedVector<int>& nnzs_col) const;
   void initSingletons();

   void initAbsminAbsmaxInCols(DistributedVector<double>& absmin, DistributedVector<double>& absmax) const;

   void setUndefinedVarboundsTo(double value);
   void setUndefinedRowboundsTo(double value);

   static void addActivityOfBlock(const SparseStorageDynamic& matrix, DenseVector<double>& min_partact, DenseVector<int>& unbounded_min,
         DenseVector<double>& max_partact, DenseVector<int>& unbounded_max, const DenseVector<double>& xlow, const DenseVector<double>& ixlow,
         const DenseVector<double>& xupp, const DenseVector<double>& ixupp) ;

   /** reset variable bounds in the given node to +-INFINITY if they are implied by problem rows; adjusts row activities */
   long reset_implied_variable_bounds(int node);

   void adjustMatrixRhsLhsBy(const ROW_INDEX& row, double value, bool at_root);
   /// methods for modifying the problem
   void adjustRowActivityFromDeletion(const ROW_INDEX& row, const COL_INDEX& col, double coeff);
   /// set bounds if new bound is better than old bound
   void updateRowActivities(const COL_INDEX& col, double xlow_new, double xupp_new, double xlow_old, double xupp_old, bool bound_is_reset);

   void change_column_bounds_of_forcing_row(const ROW_INDEX& row, bool towards_max_activity);
   void change_column_bounds_of_forcing_row_block(int row, const BLOCK_INDEX& block, bool towards_max_activity);

   void first_time_compute_row_activities(const ROW_INDEX& row, bool upper);

   void updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double xlow_new, double xupp_new, double xlow_old, double xupp_old, bool bound_is_reset);
   void updateRowActivitiesBlock(const BLOCK_INDEX& block, const COL_INDEX& col, double bound, double old_bound, bool upper);

   /* computes all row activities and number of unbounded variables per row
    * If there is more than one unbounded variable in the min/max activity of a row
    * +/-infinity() is stored. Else the actual partial activity is computed and stored.
    * For rows with one unbounded variable we store the partial activity without that
    * one variable, for rows with zero unbounded vars the stored activity is the actual
    * activity of that row.
    */
   void recomputeActivities(bool linking_only);

   void recomputeActivities(bool linkinig_only, DistributedVector<double>& actmax_eq_part, DistributedVector<double>& actmin_eq_part,
         DistributedVector<int>& actmax_eq_ubndd, DistributedVector<int>& actmin_eq_ubndd, DistributedVector<double>& actmax_ineq_part,
         DistributedVector<double>& actmin_ineq_part, DistributedVector<int>& actmax_ineq_ubndd, DistributedVector<int>& actmin_ineq_ubndd) const;

   [[nodiscard]] double computeLocalLinkingRowMinOrMaxActivity(const ROW_INDEX& row, bool upper) const;
   void computeRowMinOrMaxActivity(const ROW_INDEX& row, bool upper);

   void collectColumnRows(const COL_INDEX& col, std::vector<ROW_INDEX>& rows) const;
   void collectColumnRowsInBlock(const COL_INDEX& col, const BLOCK_INDEX& block, std::vector<ROW_INDEX>& rows) const;

   void removeColumn(const COL_INDEX& col, double fixation);
   void removeColumnFromBlock(const COL_INDEX& col, const BLOCK_INDEX& block, double fixation);
   void removeRow(const ROW_INDEX& row);
   void removeRowFromBlock(const ROW_INDEX& row, const BLOCK_INDEX& block);

   void reduceNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root);
   void increaseNnzCounterRowBy(const ROW_INDEX& row, int amount, bool at_root);

   void changeNnzCounterRow(const ROW_INDEX& row, int amount, bool at_root);

   void reduceNnzCounterColumnBy(const COL_INDEX& col, int amount, bool at_root);
   void increaseNnzCounterColumnBy(const COL_INDEX& col, int amount, bool at_root);

   void changeNnzCounterColumn(const COL_INDEX& col, int amount, bool at_root);

   /// methods for querying the problem in order to get certain structures etc.
   [[nodiscard]] DistributedMatrix& getSystemMatrix(SystemType system_type) const;
   /** Return the SparseMatrix defined by the given block index. */
   [[nodiscard]] SparseMatrix* getSparseGenMatrix(const BLOCK_INDEX& block) const;
   /** Return the SparseMatrix defined by the intersection of row and col. */
   [[nodiscard]] SparseMatrix* getSparseGenMatrix(const ROW_INDEX& row, const COL_INDEX& col) const;

   void checkBoundsInfeasible(const COL_INDEX& col, double xlow_new, double xupp_new) const;

   void transform_inequalities_into_equalities(int node);
   void transform_inequalities_into_equalities(int node, bool linking);

   void append_bounds_inequalities_to_equalities_transformation(int node, bool linking, int n_slack_variables);
   void append_new_slacks_to_objective_vector(int node, int n_new_slack_variables);
   void extend_q_matrix_by_new_variables(int node, int n_variables);
   void adjust_nonzeros_after_inequalities_to_equalities_transformation(int node, bool linking, const DenseVector<int>& nonzero_pattern_slacks);
   void transform_matrices_inequalities_into_equalities(int node, int n_new_slack_variables, const std::vector<int>& diagonal_for_identity);
   void transform_linking_matrices_inequalities_into_equalities(int n_new_slack_variables, const std::vector<int>& diagonal_for_identity);
   void extend_linking_variable_child_matrices_by(int n_new_slack_variables);
   std::vector<int> get_slack_diagonal_for_inequality_equality_tranformation(int node, bool linking);

public:
   void writeRowLocalToStreamDense(std::ostream& out, const ROW_INDEX& row) const;
   void printRowColStats() const;
   [[nodiscard]] int countEmptyRowsBDmat() const;

private:
   void writeMatrixRowToStreamDense(std::ostream& out, const SparseMatrix& mat, int node, int row, const DenseVector<double>& ixupp,
         const DenseVector<double>& xupp, const DenseVector<double>& ixlow, const DenseVector<double>& xlow) const;
   void printVarBoundStatistics(std::ostream& out) const;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_PRESOLVEDATA_H_ */
