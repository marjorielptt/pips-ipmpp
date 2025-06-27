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

   ~StochPresolverSingletonRows();

   // remove singleton rows
   PresolveStatus applyPresolving() override;

private:
   std::vector<int> buffer_found_singleton_equality;
   std::vector<ROW_INDEX> buffer_rows_lower;
   std::vector<ROW_INDEX> buffer_rows_upper;

   std::vector<double> buffer_xlows;
   std::vector<double> buffer_xupps;
   std::vector<double> buffer_coeffs_lower;
   std::vector<double> buffer_coeffs_upper;

   bool applySingletonRowPresolve(const ROW_INDEX& row, PIPS_Bool& infeasible);
   void getBoundsAndColFromSingletonRow(const ROW_INDEX& row, int& node_col, int& col_idx, double& xlow_new, double& xupp_new, double& coeff);

   void applySingletonLinkingColsSyncedPresolve(PIPS_Bool& infeasible);
   void resetBuffers();

   void removeSingletonRow(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff, PIPS_Bool& infeasible);
   void removeSingletonRowSynced(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff, PIPS_Bool& infeasible);
   void tightenColumnBounds(const ROW_INDEX& row, const COL_INDEX& col, double xlow_new, double xupp_new, double coeff, PIPS_Bool& infeasible);
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONROWS_H_ */
