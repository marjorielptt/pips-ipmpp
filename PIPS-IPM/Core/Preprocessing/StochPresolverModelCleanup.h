/*
 * StochPresolverModelCleanup.h
 *
 *  Created on: 06.04.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERMODELCLEANUP_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERMODELCLEANUP_H_

#include "StochPresolverBase.h"
#include "StochPresolverDef.h"

enum class ForcingBound { NONE = 0, LOWER, UPPER };

class StochPresolverModelCleanup : public StochPresolverBase {
public:
   StochPresolverModelCleanup(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverModelCleanup() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "Cleanup"; }

protected:
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   /** limit for the size of a matrix entry below which it will be removed from the problem */
   const double limit_min_mat_entry;
   /** max for the matrix entry when the impact of entry times (bux-blx) is considered */
   const double limit_max_matrix_entry_impact;
   /** difference in orders between feastol and the impact of entry times (bux-blx) for an entry to get removed */
   const double limit_matrix_entry_impact_feasdist;

   /** Remove redundant rows in the constraint system. Compares the minimal and maximal row activity with the row bounds (lhs and rhs). If a row is
    * found to be redundant, it is removed. */
   void remove_redundant_rows(SystemType system_type, bool& is_infeasible);
   void remove_redundant_rows(SystemType system_type, int node, bool linking, bool& is_infeasible);

   /** For the given system, transform inequalities with equal lhs and rhs into equalities. */
   void transform_inequalities_to_equalities();

   /** For the given node, transform inequalities with equal lhs and rhs into equalities. */
   void transform_inequalities_to_equalities(int node, bool linking);

   /** Remove forcing rows from system. */
   void remove_forcing_rows(SystemType system_type, bool& is_infeasible);
   void remove_forcing_rows_root(SystemType system_type, bool linking_rows, bool& is_infeasible);

   void collect_forcing_rows_and_bound_changes(
         SystemType system_type, int node, std::vector<ROW_INDEX>& forcing_rows, std::vector<double>& linking_vars_fixing, bool& is_infeasible);

   /** Return the forcing bound for a given row. Does not check infeasibility with respect to the row activities. */
   ForcingBound is_row_forcing(const ROW_INDEX& row) const;

   /** Remove a forcing row form the system. Fix all columns of the row in forcing direction and remove the row.
    *
    * Root node rows need to be removed by all processes at the same time to guarantee correct postsolve. */
   void remove_forcing_row(const ROW_INDEX& row, bool& is_infeasible);

   /** Iterate a given row and fix all columns in the row towards their min or max activity. */
   void fix_columns_in_forcing_row(const ROW_INDEX& row, ForcingBound forcing_bound, bool& is_infeasible);
   void fix_columns_in_forcing_row_block(int row, const BLOCK_INDEX& block, ForcingBound forcing_bound, bool& is_infeasible);

   void removeTinyEntriesFromSystem(SystemType system_type);
   void removeTinyInnerLoop(SystemType system_type, int node, BlockType block_type);
   void fixEmptyColumns(bool& infeasible);
   void fix_empty_column(const COL_INDEX& col, double val);
   void remove_redundant_side(const ROW_INDEX& row, BoundChangeType side);
   void remove_redundant_row(const ROW_INDEX& row);
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERMODELCLEANUP_H_ */
