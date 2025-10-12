/*
 * StochPresolverSingletonRows.h
 *
 *  Created on: 09.04.2018
 *      Author: bzfuslus
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONROWS_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONROWS_H_

#include "StochPresolverBase.h"
#include "SparseStorageDynamic.h"
#include "PresolveData.h"
#include "StochPresolverDef.h"

class StochPresolverSingletonRows : public StochPresolverBase {
public:
   StochPresolverSingletonRows(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverSingletonRows() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "SingletonRows"; }

protected:
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   bool remove_singleton_row(const ROW_INDEX& row, bool& infeasible, std::queue<ROW_INDEX>& singleton_queue);

   /** Collect singleton rows in
    *   - A/C_i and B/D_i if collect_global == false.
    *   - B/D_0, B/Dl_0 and collect_global == true.
    */
   std::queue<ROW_INDEX> collect_singletons(bool collect_global) const;

   /** Find the column to a given singleton row. We only look for column in B/D_i, B/D_0, and B/Dl_0. If the respective matrices do not contain the
    * singleton rows's column, return an EMPTY_COL. */
   COL_INDEX find_suitable_column_for_singleton_row(const ROW_INDEX& row) const;

   /** Check whether the singleton row has its associated column in the specified block. Returns -1 if row is empty in block. */
   int find_col_for_singleton_row(const BLOCK_INDEX& block, int row) const;

   const int n_max_removal_rounds;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONROWS_H_ */
