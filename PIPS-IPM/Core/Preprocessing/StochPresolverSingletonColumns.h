#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONCOLUMNS_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONCOLUMNS_H_

#include "StochPresolverBase.h"
#include "BoundChangeType.h"
#include <limits>
#include <queue>

class StochPresolverSingletonColumns : public StochPresolverBase {
public:
   StochPresolverSingletonColumns(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverSingletonColumns() override = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "SingletonCols"; }

protected:
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   /** Collect singletons in
    *   - B/D_i and B/Dl_i if collect_global == false.
    *   - B/D_0, B/Dl_0 and A/C_i if collect_global == true.
    */
   std::queue<COL_INDEX> collect_singletons(bool collect_global) const;
   std::queue<COL_INDEX> collect_local_singletons() const { return collect_singletons(false); }
   std::queue<COL_INDEX> collect_global_singletons() const { return collect_singletons(true); }

   /** Given a singleton column y \in [lb, ub] and its row
    *   lhs <= y + a'x <= rhs
    *
    * If the column is implied free by the row:
    *   lb <= min{rhs - a'x}
    * and
    *   max{lhs - a'x} <= ub
    * depending on cost(y) = c_y we either aggregate
    *   y = lhs - a'x for c_y > 0
    * or
    *   y = rhs - a'x for c_y < 0.
    * This includes the case of on bound, lhs, or rhs being infinite. In this case, we might detect unboundedness of the problem. If the column is
    * being aggregated, append newly created singleton columns to singleton_queue.
    *
    * @note: We only remove singleton columns who's rows lie in B/D_0, B/Dl_0, or B/D_i. For columns in A/C_i and B/Dl_i we wait for the permutation
    * presolver.
    */
   bool try_remove_singleton_column(const COL_INDEX& col, bool& unbounded, std::queue<COL_INDEX>& singleton_queue);

   /** Find the row to a given singleton. We only look for rows in B/D_i, B/D_0, and B/Dl_0. If the respective matrices do not contain the singleton
    * column's row, return an EMPTY_ROW. */
   ROW_INDEX find_suitable_row_for_singleton_column(const COL_INDEX& col) const;

   /** Check whether the singleton column col has its associated row in the specified block. Returns -1 if col is empty in block. */
   int find_row_for_singleton_column(const BLOCK_INDEX& block, int col) const;

   /* Given a row lhs <= a'x + y <= rhs, y \in [lb, ub], check whether lb <= lhs - a'x and ub <= rhs - a'x. We also deduce whether the given row is an
    * implied equality on y and whether the implied equality makes y implied free. Implied equalities are rows with
    *   lhs == INF_NEG, rhs < INF_POS and cost(y) <= 0.0
    * or
    *   INF_NEG < lhs, rhs == INF_POS and cost(y) >= 0.0.
    */
   void check_implied_free(const COL_INDEX& col, const ROW_INDEX& row, bool& lb_implied_free, bool& ub_implied_free);

   void remove_column_singleton(
         const ROW_INDEX& row, const COL_INDEX& col, BoundChangeType dir, double col_coef, double obj_coef, std::queue<COL_INDEX>& singleton_queue);

   const int n_max_removal_rounds;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERSINGLETONCOLUMNS_H_ */
