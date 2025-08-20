/*
 * StochPresolverSingletonColumns.h
 *
 *  Created on: 08.05.2018
 *      Author: bzfuslus
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONCOLUMNS_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONCOLUMNS_H_

#include "StochPresolverBase.h"
#include "BoundChangeType.h"
#include <limits>

class StochPresolverSingletonColumns : public StochPresolverBase {
public:
   StochPresolverSingletonColumns(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverSingletonColumns() override = default;

   PresolveStatus applyPresolving() override;

private:
   bool local_singletons;
   const unsigned int n_linking_rows_eq;
   const unsigned int n_linking_rows_ineq;

   std::vector<int> local_linking_column_for_row_in_proc;
   std::vector<BoundChangeType> fixing_direction;
   std::vector<COL_INDEX> cols;
   std::vector<double> coefs;

   bool removeSingletonColumn(const COL_INDEX& col, bool& unbounded);
   ROW_INDEX findRowForColumnSingleton(const COL_INDEX& col, bool& found);
   ROW_INDEX findRowForLinkingSingleton(int col, bool& found);
   ROW_INDEX findRowForLinkingSingletonInSystem(int col, SystemType system_type, bool& found);
   ROW_INDEX findRowForNonlinkingSingelton(const COL_INDEX& col, bool& found);
   bool findRowForSingletonColumnInMatrix(const SparseStorageDynamic& mat, int& row, const int& col);

   /* Given a row lhs <= a'x + y <= rhs, y \in [lb, ub], check whether lb <= lhs - a'x and ub <= rhs - a'x. We also deduce whether the given row is an
    * implied equality on y and whether the implied equality makes y implied free. Implied equalities are rows with
    *   lhs == INF_NEG, rhs < INF_POS and cost(y) <= 0.0
    * or
    *   INF_NEG < lhs, rhs == INF_POS and cost(y) >= 0.0.
    */
   void check_implied_free(const COL_INDEX& col, const ROW_INDEX& row, bool& lb_implied_free, bool& ub_implied_free);

   void resetArrays();

   void remove_column_singleton(const ROW_INDEX& row, const COL_INDEX& col, BoundChangeType dir, double col_coef, double obj_coef);
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONCOLUMNS_H_ */
