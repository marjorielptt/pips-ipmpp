/*
 * StochPresolverModelCleanup.h
 *
 *  Created on: 06.04.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERMODELCLEANUP_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERMODELCLEANUP_H_

#include "StochPresolverBase.h"

class StochPresolverModelCleanup : public StochPresolverBase {
public:
   StochPresolverModelCleanup(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverModelCleanup() override = default;

   // remove small matrix entries
   bool applyPresolving() override;

private:
   /** limit for the size of a matrix entry below which it will be removed from the problem */
   const double limit_min_mat_entry;
   /** max for the matrix entry when the impact of entry times (bux-blx) is considered */
   const double limit_max_matrix_entry_impact;
   /** difference in orders between feastol and the impact of entry times (bux-blx) for an entry to get removed */
   const double limit_matrix_entry_impact_feasdist;

   int removed_entries_total;
   int fixed_empty_cols_total;
   int removed_rows_total;
   bool is_row_marked(const SparseStorageDynamic* mat, int row, const std::vector<int>& marker);
   void mark_linking_variables_in_forcing_rows(SystemType system_type, std::vector<int>& linking_vars_forcing_rows);
   void mark_linking_variables_in_forcing_rows(SystemType system_type, int node, std::vector<int>& linking_vars_forcing_rows);
   int removeRedundantAndForcingRows(SystemType system_type, const std::vector<int>& linking_vars_forcing_rows);
   int removeRedundantAndForcingRows(SystemType system_type, int node, bool linking, const std::vector<int>& linking_vars_forcing_rows);
   int removeTinyEntriesFromSystem(SystemType system_type);
   int removeTinyInnerLoop(SystemType system_type, int node, BlockType block_type);
   int fixEmptyColumns();
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERMODELCLEANUP_H_ */
