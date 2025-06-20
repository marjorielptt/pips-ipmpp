/*
 * PresolveStatistics.C
 *
 *  Created on: 20.06.2025
 *      Author: Stephen J. Maher
 */

#include "PresolveStatistics.h"

PresolveStatistics::PresolveStatistics() :
   num_fixed_cols(0),
   num_aggr_cols(0),
   num_chg_bounds(0),
   num_cols_moved(0),
   num_rows_removed(0),
   num_rows_tightened(0),
   num_rows_moved(0),
   num_coeffs_removed(0),
   num_coeffs_changed(0)
{
}

PresolveStatistics& PresolveStatistics::operator+=(const PresolveStatistics& b) {
   num_fixed_cols += b.num_fixed_cols;
   num_aggr_cols += b.num_aggr_cols;
   num_chg_bounds += b.num_chg_bounds;
   num_cols_moved += b.num_cols_moved;
   num_rows_removed += b.num_rows_removed;
   num_rows_tightened += b.num_rows_tightened;
   num_rows_moved += b.num_rows_moved;
   num_coeffs_removed += b.num_coeffs_removed;
   num_coeffs_changed += b.num_coeffs_changed;

   return *this;
}
