#include "PresolveStatistics.h"
#include "pipsdef.h"

#include <cassert>

PresolveStatistics& PresolveStatistics::operator+=(const PresolveStatistics& b) {
   num_cols_fixed += b.num_cols_fixed;
   num_cols_aggr += b.num_cols_aggr;
   num_chg_bounds += b.num_chg_bounds;
   num_cols_added += b.num_cols_added;
   num_rows_removed += b.num_rows_removed;
   num_rows_rhs_changed += b.num_rows_rhs_changed;
   num_rows_added += b.num_rows_added;
   num_coefs_removed += b.num_coefs_removed;
   num_coefs_changed += b.num_coefs_changed;
   num_coefs_added += b.num_coefs_added;

   return *this;
}

PresolveStatistics& PresolveStatistics::operator-=(const PresolveStatistics& b) {
   num_cols_fixed -= b.num_cols_fixed;
   num_cols_aggr -= b.num_cols_aggr;
   num_chg_bounds -= b.num_chg_bounds;
   num_cols_added -= b.num_cols_added;
   num_rows_removed -= b.num_rows_removed;
   num_rows_rhs_changed -= b.num_rows_rhs_changed;
   num_rows_added -= b.num_rows_added;
   num_coefs_removed -= b.num_coefs_removed;
   num_coefs_changed -= b.num_coefs_changed;
   num_coefs_added -= b.num_coefs_added;

   assert(num_cols_fixed >= 0);
   assert(num_cols_aggr >= 0);
   assert(num_chg_bounds >= 0);
   assert(num_cols_added >= 0);
   assert(num_rows_removed >= 0);
   assert(num_rows_rhs_changed >= 0);
   assert(num_rows_added >= 0);
   assert(num_coefs_removed >= 0);
   assert(num_coefs_changed >= 0);
   assert(num_coefs_added >= 0);

   return *this;
}

PresolveStatistics PresolveStatistics::operator-(const PresolveStatistics& b) const {
   PresolveStatistics result(*this);
   result -= b;

   return result;
}

bool PresolveStatistics::empty() const {
   return num_cols_fixed == 0 && num_cols_aggr == 0 && num_chg_bounds == 0 && num_cols_added == 0 && num_rows_removed == 0 &&
          num_rows_rhs_changed == 0 && num_rows_added == 0 && num_coefs_removed == 0 && num_coefs_changed == 0 && num_coefs_added == 0;
}

/** MPI allreduce the statistics object. */
void PresolveStatistics::reduce_statistics() {
   static_assert(sizeof(PresolveStatistics) == NUM_STATISTICS_FIELDS * sizeof(long long), "PresolveStatistics must be tightly packed");

   MPI_Allreduce(MPI_IN_PLACE, this, NUM_STATISTICS_FIELDS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
}