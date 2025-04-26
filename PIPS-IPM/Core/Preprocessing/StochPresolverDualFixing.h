/** Dual fixing presolver.
 *
 * Given a column x_i with positive objective and no down-locks, e.g., the column only only appears in inequality rows like
 *   x_i <= a'y
 * and in no equality rows, we can fix x_i to its lower bound l_i. If l_i == INF_NEG, the problem is unbounded. Similarly, a column with negative objective and no up-locks can be fixed to its upper bound.
 *
 * A column with zero objective can still be set to its lower/upper bound. It cannot render the problem unbounded.
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERDUALFIXING_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERDUALFIXING_H_

#include "StochPresolverBase.h"

enum class FIXING_DIRECTION{ DUAL_FIXING_NOT_SET = -1, CANNOT_DUAL_FIX = 0, DUAL_FIX_DOWN = 1, DUAL_FIX_UP = 2 };


class StochPresolverDualFixing : public StochPresolverBase
{
   public:
      StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& origProb);

      ~StochPresolverDualFixing() override = default;

      // check for dual fixing in all columns
      bool applyPresolving() override;

   private:
      int fixed_columns{};

      int applyDualFixingNode(int node);

      int applyDualFixingRoot();
      int applyDualFixingChild(int child);

   void checkEqualitiesEmpty(int node, BlockType block_type, std::vector<int>& lower_blocking,
      std::vector<int>& upper_blocking, std::vector<bool>& equalities_empty);
   void checkInequalitiesUpperLowerBlocking(int node, BlockType block_type, std::vector<int>& lower_blocking,
      std::vector<int>& upper_blocking );
   void checkDualBoundTightening(int node, BlockType block_type, std::vector<double>& dual_lower_bounds,
      std::vector<double>& dual_upper_bounds, const std::vector<bool>& equalities_empty);

   int dualFixColumns(int node, const std::vector<int>& lower_blocking, const std::vector<int>& upper_blocking);
};


#endif /* PIPS_IPM_CORE_STOCHPRESOLVERDUALFIXING_H */
