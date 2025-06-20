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

   int num_fixed_cols;
   int num_aggr_cols;
   int num_chg_bounds;
   int num_cols_moved;
   int num_rows_removed;
   int num_rows_tightened;
   int num_rows_moved;
   int num_coeffs_removed;
   int num_coeffs_changed;
};
