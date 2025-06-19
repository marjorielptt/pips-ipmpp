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

class StochPresolverSingletonRows : public StochPresolverBase {
public:
   StochPresolverSingletonRows(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverSingletonRows();

   // remove singleton rows
   PresolveStatus applyPresolving(int& num_fixed_cols, int& num_aggr_cols, int& num_chg_bounds,
      int& num_rows_removed, int& num_rows_tightened) override;

private:
   long long removed_rows;

   std::vector<int> buffer_found_singleton_equality;
   std::vector<ROW_INDEX> buffer_rows_lower;
   std::vector<ROW_INDEX> buffer_rows_upper;

   std::vector<double> buffer_xlows;
   std::vector<double> buffer_xupps;
   std::vector<double> buffer_coeffs_lower;
   std::vector<double> buffer_coeffs_upper;

   bool removeSingletonRow(const ROW_INDEX& row);
   void getBoundsAndColFromSingletonRow(const ROW_INDEX& row, int& node_col, int& col_idx, double& xlow_new, double& xupp_new, double& coeff);

   void removeSingletonLinkingColsSynced();
   void resetBuffers();
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONROWS_H_ */
