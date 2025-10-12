#pragma once

#include <iomanip>
#include <iostream>

/* number of members in the class */
static constexpr int NUM_STATISTICS_FIELDS = 10;
static constexpr int N_DIGITS = 12;

class PresolveStatistics {
public:
   PresolveStatistics() = default;
   ~PresolveStatistics() = default;

   PresolveStatistics& operator+=(const PresolveStatistics& b);
   PresolveStatistics& operator-=(const PresolveStatistics& b);
   PresolveStatistics operator-(const PresolveStatistics& b) const;

   /** Return whether any changes are stored in the statistics object. */
   bool empty() const;

   /** MPI allreduce the statistics object. */
   void reduce_statistics();

   /** Print he header for the presolve statistics. */
   static void print_statistics_header(std::ostream& os) {
      os << std::right << std::setw(N_DIGITS) << "ColsAdd" << std::setw(N_DIGITS) << "ColsFix" << std::setw(N_DIGITS) << "ColsAggr" << std::setw(N_DIGITS) << "ChgBnds"
         << std::setw(N_DIGITS) << "RowsAdd" << std::setw(N_DIGITS) << "RowsRem" << std::setw(N_DIGITS) << "RhsChg" << std::setw(N_DIGITS) << "CoefRem" << std::setw(N_DIGITS)
         << "CoefChg" << std::setw(N_DIGITS) << "CoefAdd" << "\n";
   }

   friend std::ostream& operator<<(std::ostream& os, const PresolveStatistics& s) {
      os << std::right << std::setw(N_DIGITS) << s.num_cols_added << std::setw(N_DIGITS) << s.num_cols_fixed << std::setw(N_DIGITS) << s.num_cols_aggr << std::setw(N_DIGITS)
         << s.num_chg_bounds << std::setw(N_DIGITS) << s.num_rows_added << std::setw(N_DIGITS) << s.num_rows_removed << std::setw(N_DIGITS) << s.num_rows_rhs_changed
         << std::setw(N_DIGITS) << s.num_coefs_removed << std::setw(N_DIGITS) << s.num_coefs_changed << std::setw(N_DIGITS) << s.num_coefs_added;
      return os;
   }

   long long num_cols_added{};
   long long num_cols_fixed{};
   long long num_cols_aggr{};
   long long num_chg_bounds{};
   long long num_rows_added{};
   long long num_rows_removed{};
   long long num_rows_rhs_changed{};
   long long num_coefs_removed{};
   long long num_coefs_changed{};
   long long num_coefs_added{};

};