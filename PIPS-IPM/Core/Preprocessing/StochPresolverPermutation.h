#pragma once

#include "StochPresolverBase.h"

/** Permutation presolver.
 *
 * Moves rows in [A/C_i B/D_i] to B/D_0.
 *
 * Moves linking rows in [BL/DL_0 BL/DL_1 .. BL/DL_N] to [A/C_i B/D_i] or B/D_0.
 *
 * Moving rows required communication among the MPI processes.
 *
 * TODO: also move columns. Make linking columns local if possible.
 */
class StochPresolverPermutation : public StochPresolverBase {
public:
   StochPresolverPermutation(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverPermutation() override = default;

   bool applyPresolving() override;

private:
   /** Collect rows k in [A/C_i B/D_i] with (B/D_i)k. is empty (and which can be permuted into B/D_0). */
   std::vector<ROW_INDEX> collect_nonlink_rows_with_empty_bmat(SystemType system);

   /** Collect linking rows k which can either be permuted to B/D_0, e.g., all (BL_i/DL_i)k. are empty for i > 0. Or, collect linking rows k which can
    * be permuted to a local linking row. This would mean that for (BL_i/DL_i)k. are empty for all but one i, i > 0. */
   void collect_permutable_linking_rows(SystemType system, std::vector<int>& linking_to_b0, std::vector<ROW_INDEX>& linking_to_local);

   /** Given a set of linking rows, move them to B/D_0. The linking rows need to be non-zero only in BL_0. Executed by all processes in sync. */
   void move_linking_rows_to_b0(SystemType system, const std::vector<int>& rows);
};
