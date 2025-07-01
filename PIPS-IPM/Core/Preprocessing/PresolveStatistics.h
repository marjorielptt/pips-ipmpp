/*
 * PresolveStatistics.h
 *
 *  Created on: 20.06.2025
 *      Author: Stephen J. Maher
 */

#pragma once

class PresolveStatistics {
public:
   PresolveStatistics();
	~PresolveStatistics() = default;

	PresolveStatistics& operator+=(const PresolveStatistics& b);

   long long num_fixed_cols;
   long long num_aggr_cols;
   long long num_chg_bounds;
   long long num_cols_moved;
   long long num_rows_removed;
   long long num_rows_tightened;
   long long num_rows_moved;
   long long num_coeffs_removed;
   long long num_coeffs_changed;
};
