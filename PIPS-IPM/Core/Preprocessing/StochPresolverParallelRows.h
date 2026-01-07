/*
 * StochPresolverParallelRows.h
 *
 *  Created on: 02.05.2018
 *      Author: bzfuslus
 */

#pragma once

#include "Hashing.h"
#include "StochPresolverBase.h"
#include "StochPresolverDef.h"
#include "SystemType.hpp"

#include <functional>
#include <unordered_set>

namespace rowlib {
/**
 * @brief Row data structure for parallel row detection using normalized coefficient hashing.
 *
 * This structure stores row data used to identify parallel and nearly parallel rows.
 * The row data itself is stored in its original form (not normalized), but when computing
 * coefficient hash values, coefficients are normalized by dividing by a factor (typically
 * the first non-zero coefficient, excluding singleton variables).
 *
 * Singleton variables (variables appearing in only one constraint) are handled separately
 * and excluded from hash computations and length calculations to enable nearly parallel row detection.
 *
 * The row data is split into two parts (A and B) to handle stochastic programming structures,
 * where the matrix may be partitioned.
 *
 * @note Singleton variables are "temporarily" removed when computing support and coefficient hashes,
 * allowing rows that differ only by singleton variables to be identified as nearly parallel.
 */
struct rowData {
   const int id;
   int supportid;
   const bool linking;
   double factor;
   int singletoncol;
   double singletoncoeff;
   int singletonnode;
   int offset_nA;
   const int num_cols_B;
   const int lengthA;
   const int* const colindicesA;
   const double* const entriesA;
   const int lengthB;
   const int* const colindicesB;
   const double* const entriesB;

   /**
    * @brief Constructs a rowData object with row information.
    *
    * The constructor initializes the row data and computes the normalization factor.
    * The factor is set to the first non-zero coefficient (excluding the singleton variable if present)
    * and is used when computing coefficient hash values to normalize coefficients.
    *
    * @param id Unique identifier for the row
    * @param linking Flag indicating whether this row data is for a linking row
    * @param singletoncol Column index of singleton variable (-1 if no singleton)
    * @param singletoncoeff Coefficient of the singleton variable
    * @param singletonnode Node index where the singleton column belongs (-1 if no singleton)
    * @param offset_nA Offset between A and B column indices (number of columns in part A)
    * @param num_cols_B Number of columns in the B matrix
    * @param lengthA Number of non-zero entries in part A
    * @param colindicesA Column indices for part A entries
    * @param entriesA Coefficient values for part A entries (stored as-is, not normalized)
    * @param lengthB Number of non-zero entries in part B
    * @param colindicesB Column indices for part B entries (relative to offset_nA)
    * @param entriesB Coefficient values for part B entries (stored as-is, not normalized)
    */
   rowData(int id, bool linking, int singletoncol, double singletoncoeff, int singletonnode, int offset_nA, int num_cols_B, int lengthA,
         const int* const colindicesA, const double* const entriesA, const int lengthB, const int* const colindicesB, const double* const entriesB)
       : id(id), supportid(id), linking(linking), factor(0.0), singletoncol(singletoncol), singletoncoeff(singletoncoeff),
         singletonnode(singletonnode), offset_nA(offset_nA), num_cols_B(num_cols_B), lengthA(lengthA), colindicesA(colindicesA), entriesA(entriesA),
         lengthB(lengthB), colindicesB(colindicesB), entriesB(entriesB) {
      if (get_length_a() > 0) {
         if (colindicesA[0] == singletoncol)
            factor = entriesA[1];
         else
            factor = entriesA[0];
      }
      else {
         assert(get_length_b() > 0);
         if (colindicesB[0] + offset_nA == singletoncol)
            factor = entriesB[1];
         else
            factor = entriesB[0];
      }
      assert(!PIPSisZero(factor));
   }

   /**
    * @brief Constructs a rowData object with only B matrix information (A matrix is empty).
    *
    * This constructor is a convenience overload for cases where the row only has entries in the B matrix.
    * It sets lengthA=0, colindicesA=nullptr, and entriesA=nullptr.
    *
    * @param id Unique identifier for the row
    * @param linking Flag indicating whether this row data is for a linking row
    * @param singletoncol Column index of singleton variable (-1 if no singleton)
    * @param singletoncoeff Coefficient of the singleton variable
    * @param singletonnode Node index where the singleton column belongs (-1 if no singleton)
    * @param offset_nA Offset between A and B column indices (number of columns in part A)
    * @param num_cols_B Number of columns in the B matrix
    * @param lengthB Number of non-zero entries in part B
    * @param colindicesB Column indices for part B entries (relative to offset_nA)
    * @param entriesB Coefficient values for part B entries (stored as-is, not normalized)
    */
   rowData(int id, bool linking, int singletoncol, double singletoncoeff, int singletonnode, int offset_nA, int num_cols_B, const int lengthB,
         const int* const colindicesB, const double* const entriesB)
       : id(id), supportid(id), linking(linking), factor(0.0), singletoncol(singletoncol), singletoncoeff(singletoncoeff),
         singletonnode(singletonnode), offset_nA(offset_nA), num_cols_B(num_cols_B), lengthA(0), colindicesA(nullptr), entriesA(nullptr),
         lengthB(lengthB), colindicesB(colindicesB), entriesB(entriesB) {
      if (get_length_b() > 0) {
         if (colindicesB[0] + offset_nA == singletoncol)
            factor = entriesB[1];
         else
            factor = entriesB[0];
      }
      else {
         factor = 1.0;
      }
      assert(!PIPSisZero(factor));
   }

   friend std::ostream& operator<<(std::ostream& out, const rowData& row) {
      out << "ID: " << row.id << ", offset_nA: " << row.offset_nA;
      out << ", factor: " << row.factor << ", singletoncol: " << row.singletoncol;
      out << ", singletonnode: " << row.singletonnode;
      out << ", A_col[";
      for (int i = 0; i < row.lengthA; ++i) {
         if (i != 0)
            out << ",";
         out << "(" << row.colindicesA[i] << "," << row.entriesA[i] / row.factor << ")";
      }
      out << "], B_col[";
      for (int i = 0; i < row.lengthB; ++i) {
         if (i != 0)
            out << ",";
         out << "(" << row.colindicesB[i] << "," << row.entriesB[i] / row.factor << ")";
      }
      out << "]";
      return out;
   }

   /**
    * @brief Returns the length of part A, excluding the singleton variable if present.
    * @return Number of non-zero entries in part A (excluding singleton)
    */
   const int get_length_a() const { return lengthA - (singletoncol >= 0 && singletoncol < offset_nA ? 1 : 0); }

   /**
    * @brief Returns the length of part B, excluding the singleton variable if present.
    * @return Number of non-zero entries in part B (excluding singleton)
    */
   const int get_length_b() const { return lengthB - (singletoncol >= offset_nA && singletoncol < offset_nA + num_cols_B ? 1 : 0); }

   /**
    * @brief Returns the total length of the row, excluding the singleton variable if present.
    * @return Total number of non-zero entries (excluding singleton)
    */
   const int get_length() const { return get_length_a() + get_length_b(); }

   /**
    * @brief Computes a hash value based on the row's support (column indices), excluding singleton.
    *
    * This hash is used to efficiently group rows with the same support pattern.
    * The singleton variable is excluded from the hash computation to enable nearly parallel row detection.
    *
    * @return Hash value for the row's support pattern
    */
   size_t hash_value() const {
      HashUtils hash(get_length());
      for (int i = 0; i < lengthA; i++) {
         if (colindicesA[i] == singletoncol)
            continue;

         hash.combine(colindicesA[i]);
      }
      for (int i = 0; i < lengthB; i++) {
         if (colindicesB[i] + offset_nA == singletoncol)
            continue;

         hash.combine(colindicesB[i] + offset_nA);
      }

      return hash.getHash();
   }

   /**
    * @brief Computes a hash value based on the row's coefficients, excluding singleton.
    *
    * Coefficients are normalized on-the-fly by dividing by the factor before hashing.
    * The singleton variable is excluded from the hash computation to enable nearly parallel row detection.
    *
    * @return Hash value for the row's normalized coefficient pattern
    */
   size_t coeff_hash_value() const {
      HashUtils hash(get_length());

      for (int i = 0; i < lengthA; i++) {
         if (colindicesA[i] == singletoncol)
            continue;

         hash.combine(entriesA[i] / factor);
      }
      for (int i = 0; i < lengthB; i++) {
         if (colindicesB[i] + offset_nA == singletoncol)
            continue;

         hash.combine(entriesB[i] / factor);
      }

      return hash.getHash();
   }

   /**
    * @brief Checks if this row has the same normalized coefficients as another row (within tolerance).
    *
    * Compares coefficients normalized on-the-fly (divided by factor) between two rows, excluding singleton variables.
    * This is used to identify parallel rows where coefficients are proportional.
    *
    * @param other The other rowData to compare against
    * @param tolerance Tolerance for floating-point coefficient comparison
    * @return true if normalized coefficients match (within tolerance), false otherwise
    */
   bool has_same_coefficients(rowData const& other, double tolerance) const {
      if ((singletoncol < 0 || singletoncol >= offset_nA) && (other.singletoncol < 0 || other.singletoncol >= other.offset_nA)) {
         if (lengthA != other.lengthA)
            return false;

         for (int i = 0; i < lengthA; i++) {
            if (!PIPSisEQ(entriesA[i] / factor, other.entriesA[i] / other.factor, tolerance))
               return false;
         }
      }
      else {
         if (get_length_a() != other.get_length_a())
            return false;

         int i = 0;
         int j = 0;
         while (i < lengthA && j < other.lengthA) {
            if (colindicesA[i] == singletoncol)
               i++;
            if (other.colindicesA[j] == other.singletoncol)
               j++;
            if (!PIPSisEQ(entriesA[i] / factor, other.entriesA[j] / other.factor, tolerance))
               return false;
            i++;
            j++;
         }
      }

      if ((singletoncol < offset_nA || singletoncol >= offset_nA + num_cols_B) &&
            (other.singletoncol < other.offset_nA || other.singletoncol >= other.offset_nA + other.num_cols_B)) {
         if (lengthB != other.lengthB)
            return false;

         for (int i = 0; i < lengthB; i++) {
            if (!PIPSisEQ(entriesB[i] / factor, other.entriesB[i] / other.factor, tolerance))
               return false;
         }
      }
      else {
         if (get_length_b() != other.get_length_b())
            return false;

         int i = 0;
         int j = 0;
         while (i < lengthB && j < other.lengthB) {
            if (colindicesB[i] + offset_nA == singletoncol)
               i++;
            if (other.colindicesB[j] + other.offset_nA == other.singletoncol)
               j++;
            if (!PIPSisEQ(entriesB[i] / factor, other.entriesB[j] / other.factor, tolerance))
               return false;
            i++;
            j++;
         }
      }

      return true;
   }

   /**
    * @brief Equality operator: checks if two rows have the same support (column indices).
    *
    * Compares the column indices (support pattern) of two rows, excluding singleton variables.
    * This operator is used by the hash table to group rows with identical support patterns.
    * Singleton variables are excluded to enable nearly parallel row detection.
    *
    * @param other The other rowData to compare against
    * @return true if both rows have the same column indices (excluding singletons), false otherwise
    */
   bool operator==(rowData const& other) const {
      if ((singletoncol < 0 || singletoncol >= offset_nA) && (other.singletoncol < 0 || other.singletoncol >= other.offset_nA)) {
         if (lengthA != other.lengthA)
            return false;

         if (lengthA > 0 && memcmp(static_cast<const void*>(colindicesA), static_cast<const void*>(other.colindicesA), lengthA * sizeof(int)))
            return false;
      }
      else {
         if (get_length_a() != other.get_length_a())
            return false;

         int i = 0;
         int j = 0;
         while (i < lengthA && j < other.lengthA) {
            if (colindicesA[i] == singletoncol)
               i++;
            if (other.colindicesA[j] == other.singletoncol)
               j++;
            if (colindicesA[i] != other.colindicesA[j])
               return false;
            i++;
            j++;
         }
      }

      if ((singletoncol < offset_nA || singletoncol >= offset_nA + num_cols_B) &&
            (other.singletoncol < other.offset_nA || other.singletoncol >= other.offset_nA + other.num_cols_B)) {
         if (lengthB != other.lengthB)
            return false;

         if (lengthB > 0 && memcmp(static_cast<const void*>(colindicesB), static_cast<const void*>(other.colindicesB), lengthB * sizeof(int)))
            return false;
      }
      else {
         if (get_length_b() != other.get_length_b())
            return false;

         int i = 0;
         int j = 0;
         while (i < lengthB && j < other.lengthB) {
            if (colindicesB[i] + offset_nA == singletoncol)
               i++;
            if (other.colindicesB[j] + other.offset_nA == other.singletoncol)
               j++;
            if (colindicesB[i] != other.colindicesB[j])
               return false;
            i++;
            j++;
         }
      }

      return true;
   }
};

/**
 * @brief Hash function for rowData, used in hash tables for efficient row grouping.
 *
 * This functor computes a hash value based on the row's support pattern (column indices),
 * which is used to group rows with the same support in hash tables.
 */
struct supportHash {
   /**
    * @brief Computes the hash value for a rowData object.
    * @param row The rowData object to hash
    * @return Hash value based on the row's support pattern
    */
   size_t operator()(const rowData& row) const { return row.hash_value(); }
};

/**
 * @brief Equality function for rowData, used in hash tables to compare rows.
 *
 * This functor compares two rowData objects to determine if they have the same support
 * (column indices), excluding singleton variables. Used in conjunction with supportHash
 * for hash table operations.
 */
struct supportEqual {
   /**
    * @brief Checks if two rowData objects have the same support pattern.
    * @param row1 First rowData object to compare
    * @param row2 Second rowData object to compare
    * @return true if both rows have the same column indices (excluding singletons), false otherwise
    */
   bool operator()(const rowData& row1, const rowData& row2) const { return (row1 == row2); }
};
} // namespace rowlib

/**
 * @brief Presolver that identifies and processes parallel rows in linear programs.
 *
 * This presolver identifies rows that have coefficients with the same factor, meaning that
 * given rows q and r, the constraint matrices satisfy \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$ for some scalar \f$s\f$.
 *
 * The reductions performed in this presolver are based on the methods described in
 * Achterberg et al. (2020).
 *
 * The following reductions are performed based on the types of constraints:
 *
 * 1. Both rows are equality constraints:
 *    - If \f$b_q = s \cdot b_r\f$, then one of the rows can be discarded (they are redundant).
 *    - Otherwise, the problem is infeasible.
 *
 * 2. One row q is equality and row r is an inequality:
 *    - If \f$s > 0\f$: The inequality can be discarded if \f$b_q \leq s \cdot b_r\f$. The problem is infeasible if \f$b_q > s \cdot b_r\f$.
 *    - If \f$s < 0\f$: The inequality can be discarded if \f$b_q \geq s \cdot b_r\f$. The problem is infeasible if \f$b_q < s \cdot b_r\f$.
 *
 * 3. Both rows q and r are inequalities:
 *    - If \f$s > 0\f$: Row r can be discarded if \f$b_q \leq s \cdot b_r\f$.
 *    - If \f$s < 0\f$:
 *      * Row q can be discarded if \f$b_q \geq s \cdot b_r\f$.
 *      * If \f$b_q > s \cdot b_r\f$, the two inequalities can be merged into a ranged row: \f$s \cdot b_r \leq A_{q \cdot} x \leq b_q\f$.
 *      * If \f$b_q = s \cdot b_r\f$, the two inequalities can be merged into an equation: \f$A_{q \cdot} x = b_q\f$.
 *      * The problem is infeasible if \f$b_q < s \cdot b_r\f$.
 *
 * Additionally, this presolver handles "nearly parallel" rows, which are rows that become parallel
 * after accounting for singleton variables (variables that appear in only one constraint).
 *
 * If a row contains exactly one singleton variable, reductions can be performed based on nearly parallel rows.
 * In identifying whether rows q and r are parallel, the singleton is "temporarily" removed from the matrix.
 * In this implementation, the singleton is stored in the rowlib::rowData structure, and then skipped when
 * computing the support and coefficient hash values. The length of the row also ignores the singleton variable.
 *
 * In the case of nearly parallel rows, the following reductions can be performed (assuming \f$a_q\f$ and \f$a_r\f$
 * are the coefficients of the singleton variable in rows q and r respectively, where the singleton in row q is
 * \f$x_1\f$ and the singleton in row r is \f$x_2\f$):
 *
 * 4. Both rows are equality constraints:
 *    - If \f$a_r \neq 0\f$, we can perform a substitution for the singleton \f$x_2\f$ in r with the singleton \f$x_1\f$ in q.
 *    - The bounds on the singleton \f$x_1\f$ in q can be tightened.
 *    - After the substitution, the rows are now parallel and can be handled as such.
 *
 * 5. The singleton \f$x_1\f$ is in the equality row q and there is a parallel inequality row r:
 *    - We can tighten the bounds on the singleton variable \f$x_1\f$.
 *    - After the bound tightening, the inequality row r is redundant and can be removed.
 *
 * 6. Both rows are inequalities and both contain singletons:
 *    - With \f$s > 0\f$, \f$b_q = s \cdot b_r\f$, \f$a_q \cdot l_1 = s \cdot a_r \cdot l_2\f$ and
 *      \f$a_q \cdot u_1 = s \cdot a_r \cdot u_2\f$ (where \f$l_1, u_1\f$ are bounds on singleton \f$x_1\f$ in q and
 *      \f$l_2, u_2\f$ are bounds on singleton \f$x_2\f$ in r), then it is possible to aggregate
 *      \f$x_2 = x_1 \cdot (a_q / (s \cdot a_r))\f$ and discard row r.
 *
 * The algorithm uses hashing to efficiently identify rows with the same support (non-zero pattern)
 * and then compares normalized coefficients to detect parallel rows.
 *
 * Achterberg, T.; Bixby, R. E.; Gu, Z.; Rothberg, E. & Weninger, D. Presolve Reductions in Mixed Integer Programming.
 * INFORMS Journal on Computing, 2020, 32, 473-506
 */
class StochPresolverParallelRows : public StochPresolverBase {
public:
   using row_hashtable = std::unordered_map<rowlib::rowData, int, rowlib::supportHash, rowlib::supportEqual>;
   StochPresolverParallelRows(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverParallelRows() = default;

   /** @brief Main presolve routine that identifies and processes parallel rows.
    *
    * The presolve routine assumes that all rows are in their correct blocks (linking rows are pure
    * linking rows, singleton columns are properly identified, etc.). This method:
    * 1. Processes non-linking, non-root blocks (A_i, B_i, C_i, D_i matrices)
    * 2. Processes root block rows (B_0, D_0 matrices)
    *
    * For each block, rows are hashed by their support (non-zero pattern) and normalized coefficients
    * to efficiently identify parallel rows. When parallel rows are found, the appropriate reduction
    * is applied based on the constraint types and right-hand side values.
    *
    * @param[out] infeasible Set to true if infeasibility is detected during presolve
    * @param[out] unbounded Set to true if unboundedness is detected (currently not used)
    */
   /** @brief Main presolve routine that orchestrates parallel row detection.
    *
    * Processes linking rows to identify and eliminate parallel rows across all blocks.
    * Block rows and parent block rows can be processed separately if needed.
    *
    * @param[out] infeasible Set to true if infeasibility is detected during presolve
    * @param[out] unbounded Set to true if unboundedness is detected
    */
   void run(bool& infeasible, bool& unbounded) override;

   /** @brief Identifies and processes parallel rows within non-linking, non-root block rows.
    *
    * Processes rows in child node blocks (A_i, B_i, C_i, D_i matrices) to find parallel
    * and nearly parallel rows within each block. Uses hashing to efficiently identify
    * rows with identical support and normalized coefficients.
    *
    * @param[out] infeasible Set to true if infeasibility is detected
    * @param[out] unbounded Set to true if unboundedness is detected
    */
   void preprocess_parallel_block_rows(bool& infeasibel, bool& unbounded);

   /** @brief Identifies and processes parallel rows within root block rows.
    *
    * Processes rows in the root/parent block (B_0, D_0 matrices) to find parallel
    * and nearly parallel rows. Uses hashing to efficiently identify rows with
    * identical support and normalized coefficients.
    *
    * @param[out] infeasible Set to true if infeasibility is detected
    */
   void preprocess_parent_block_parallel_rows(bool& infeasible);

   /** @brief Identifies and processes globally parallel linking rows across all blocks.
    *
    * Processes linking rows (Bl_0, Bl_1, ..., Bl_n) using distributed hash computation
    * and MPI reductions to identify rows that are parallel across all blocks globally.
    * Handles singleton variables and performs appropriate reductions when parallel rows are found.
    *
    * @param[out] infeasible Set to true if infeasibility is detected
    * @param[out] unbounded Set to true if unboundedness is detected
    */
   void preprocess_parallel_linking_rows(bool& infeasible, bool& unbounded);

private:
   void synchronizeAndCheckInfeasibility(bool& infeasible);
   const int SingletonStatusNone = -1;
   const int SingletonStatusMultiple = -2;

   /** tolerance for comparing two double values in two different rows and for them being considered equal */
   const double limit_tol_compare_entries;

   /* the pointers to the problem matrices. The pointers are collected and stored in member variables for convenience.
    * The points from StochPresolverBase could be used.
    */
   SparseStorageDynamic* Amat = nullptr;
   SparseStorageDynamic* Bmat = nullptr;
   SparseStorageDynamic* Blmat = nullptr;
   SparseStorageDynamic* Cmat = nullptr;
   SparseStorageDynamic* Dmat = nullptr;
   SparseStorageDynamic* Dlmat = nullptr;

   /* storing the transpose of the matrices to access the columns of the matrix */
   SparseStorageDynamic* AmatTrans = nullptr;
   SparseStorageDynamic* BmatTrans = nullptr;
   SparseStorageDynamic* BlmatTrans = nullptr;
   SparseStorageDynamic* CmatTrans = nullptr;
   SparseStorageDynamic* DmatTrans = nullptr;
   SparseStorageDynamic* DlmatTrans = nullptr;

   const DenseVector<int>* currNnzRowC{};
   const DenseVector<int>* currNnzRowCLink{};

   // data for the nearly parallel row case
   std::vector<int> rowContainsSingletonVariableA{};
   std::vector<int> rowContainsSingletonVariableC{};
   std::vector<double> singletonCoeffsRowA{};
   std::vector<double> singletonCoeffsRowC{};

   // number of rows of the A or B block
   int num_rows_eq{0};
   // number of rows of the C or D block
   int num_rows_ineq{0};
   // number of linking rows (equality system)
   int num_linking_rows_eq{0};
   // number of linking rows (inequality system)
   int num_linking_rows_ineq{0};
   // number of linking columns
   int num_linking_cols{0};
   // number of columns in the block of the current node
   int num_block_cols_eq{0};
   int num_block_cols_ineq{0};

   /** @brief Converts linking row ID to linking row index for array access.
    *
    * This constexpr function converts a linking row ID (which may be from equality or inequality linking rows)
    * to the corresponding linking row index used for array access in linking row arrays.
    * Equality linking rows are mapped to indices 0 to num_linking_rows_eq-1,
    * and inequality linking rows are mapped to indices 0 to num_linking_rows_ineq-1.
    *
    * @param row_id The linking row ID (equality linking rows: 0 to num_linking_rows_eq-1, inequality linking rows: num_linking_rows_eq to
    * num_linking_rows_eq+num_linking_rows_ineq-1)
    * @return The linking row index (equality linking rows: 0 to num_linking_rows_eq-1, inequality linking rows: 0 to num_linking_rows_ineq-1)
    */
   constexpr int get_linking_row_index(int row_id) const { return (row_id < num_linking_rows_eq) ? row_id : row_id - num_linking_rows_eq; }

   /** @brief Converts row_id to row index within its system.
    *
    * This constexpr function converts a row ID (which may be from equality or inequality system)
    * to the corresponding row index within that system (0-based within the system).
    * Equality rows are mapped to indices 0 to num_rows_eq-1,
    * and inequality rows are mapped to indices 0 to num_rows_ineq-1.
    *
    * @param row_id The row ID (equality rows: 0 to num_rows_eq-1, inequality rows: num_rows_eq to num_rows_eq+num_rows_ineq-1)
    * @return The row index within the system (equality rows: 0 to num_rows_eq-1, inequality rows: 0 to num_rows_ineq-1)
    */
   constexpr int get_row_index(int row_id) const { return (row_id < num_rows_eq) ? row_id : row_id - num_rows_eq; }

   /** @brief Determines the system type for a given row ID.
    *
    * This constexpr function determines whether a row ID belongs to the equality or inequality system
    * based on its value relative to num_rows_eq.
    *
    * @param row_id The row ID (equality rows: 0 to num_rows_eq-1, inequality rows: num_rows_eq to num_rows_eq+num_rows_ineq-1)
    * @return SystemType::EQUALITY_SYSTEM if row_id < num_rows_eq, SystemType::INEQUALITY_SYSTEM otherwise
    */
   constexpr SystemType get_row_system_type(int row_id) const {
      return (row_id < num_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM;
   }

   /** @brief Determines the system type from rowData.
    *
    * This constexpr function extracts the system type from a rowData object.
    * For linking rows, it uses num_linking_rows_eq to determine equality vs inequality.
    * For block rows, it uses num_rows_eq to determine equality vs inequality.
    *
    * @param row_data The rowData object containing the row information
    * @return SystemType::EQUALITY_SYSTEM or SystemType::INEQUALITY_SYSTEM based on row_data.id and row_data.linking
    */
   constexpr SystemType get_row_system_type(const rowlib::rowData& row_data) const {
      if (row_data.linking) {
         return (row_data.id < num_linking_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM;
      }
      else {
         return (row_data.id < num_rows_eq) ? SystemType::EQUALITY_SYSTEM : SystemType::INEQUALITY_SYSTEM;
      }
   }

   /** @brief Extracts the row index from rowData.
    *
    * This constexpr function extracts the row index (0-based within its system) from a rowData object.
    * For linking rows, it converts the linking row ID to a linking row index.
    * For block rows, it converts the block row ID to a block row index.
    *
    * @param row_data The rowData object containing the row information
    * @return The row index (0-based within its system)
    */
   constexpr int get_row_index(const rowlib::rowData& row_data) const {
      if (row_data.linking) {
         return (row_data.id < num_linking_rows_eq) ? row_data.id : row_data.id - num_linking_rows_eq;
      }
      else {
         return (row_data.id < num_rows_eq) ? row_data.id : row_data.id - num_rows_eq;
      }
   }

   void set_matrix_pointers(int node, bool linking = false);
   void set_singleton_flags(int node);
   void update_extended_pointers_for_current_node(int node);

   void find_singleton_vars();
   void find_singleton_vars_linking(const int node);
   void store_singleton_entry(SystemType system_type, int colIdx, SparseStorageDynamic& matrixTrans, const int offset, const int node = -2);

   void insert_rows_into_hashtable(row_hashtable& rows, std::vector<rowlib::rowData>& row_data, std::vector<int>& row_index,
         const SparseStorageDynamic* Ablock, const SparseStorageDynamic* Bblock, SystemType system_type, const DenseVector<int>* nnz_row_orig,
         const int& offset, const int node);

   // Helper methods for preprocess_parallel_linking_rows
   void process_linking_rows_for_system(const SparseStorageDynamic* mat, const DenseVector<int>* nnz_row_orig, const SystemType system_type,
         const int node, const int num_matrices, const std::vector<int>& rowContainsSingletonVar, const std::vector<double>& singletonCoeffsRow,
         std::vector<rowlib::rowData>& row_data, std::vector<MpiIntDouble>& factors, std::vector<int>& singleton_count);
   void get_linking_rows_data_and_node_offset(std::vector<rowlib::rowData>& row_data, std::vector<MpiIntDouble>& factors, int& offset,
         const SparseStorageDynamic* bl_mat, const SparseStorageDynamic* dl_mat, const int node, const int num_matrices,
         std::vector<int>& singleton_count);
   void collect_linking_rows_data_and_offset(std::vector<std::vector<rowlib::rowData>>& row_data, std::vector<MpiIntDouble>& factors,
         std::vector<int>& offsets, std::vector<int>& singleton_count, int num_matrices);
   void update_singletons_offset(std::vector<rowlib::rowData>& row_data, const int& offset);
   void compute_local_row_hashes_node(
         std::vector<rowlib::rowData>& row_data, std::vector<uint64_t>& row_hashes, const std::vector<int>& singleton_count, const int& offset);
   void identify_identical_support_rows(std::vector<std::vector<rowlib::rowData>>& row_data, std::vector<int>& row_index,
         std::vector<int>& support_id, const std::vector<int>& offsets, const std::vector<int>& singleton_count, const int& num_matrices);
   void get_linking_row_buckets(
         const std::vector<int>& row_index, const std::vector<int>& support_id, std::vector<std::pair<size_t, size_t>>& buckets, int& total_pairs);
   void find_globally_parallel_linking_rows(std::vector<std::vector<rowlib::rowData>>& row_data, const std::vector<int>& row_index,
         const std::vector<int>& support_id, const std::vector<MpiIntDouble>& factors, const std::vector<std::pair<size_t, size_t>>& buckets,
         std::vector<unsigned int>& row_pair_parallel_flags);
   void perform_globally_parallel_linking_rows_reduction(std::vector<rowlib::rowData>& row_data, const std::vector<int>& row_index,
         const std::vector<std::pair<size_t, size_t>>& buckets, const std::vector<unsigned int>& row_pair_parallel_flags,
         const std::vector<int>& offsets, bool& infeasible, bool& unbounded);

   size_t get_bucket_end(const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data, size_t start);
   size_t get_bucket_end(const std::vector<int>& row_index, const std::vector<int>& support_id, size_t start);
   void compare_rows_in_bucket(size_t start, size_t end, const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data, int node,
         bool& infeasible, std::vector<unsigned int>* row_pair_parallel_flags = nullptr, int* pairs_idx = nullptr);
   bool check_rows_are_parallel(const rowlib::rowData& row1, const rowlib::rowData& row2) const;

   /** @brief Tightens the bounds of row1 based on the bounds of row2 when both are parallel inequalities.
    *
    * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$ where both q and r are inequalities, this method tightens the bounds
    * of row1 (q) based on the normalized bounds of row2 (r). The normalizing factor \f$s\f$ determines
    * how the bounds are combined.
    *
    * @param row1 First inequality row (bounds will be tightened)
    * @param row2 Second inequality row (used to tighten row1)
    * @param row1_data Normalized row data for row1
    * @param row2_data Normalized row data for row2
    * @param[out] equality Set to true if row1 is identified as an equality row
    * @param[out] infeasible Set to true if infeasibility is detected
    */
   void tighten_original_bounds_of_row1(
         const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& equality, bool& infeasible) const;

   double get_row_singleton_coeff(const rowlib::rowData& data) const;

   COL_INDEX get_row_singleton_col(const rowlib::rowData& data) const;
   bool row_contains_singleton_col(const rowlib::rowData& data) const;

   void update_bounds_for_single_var(int singleColIdx, double newxlow, double newxupp);
   /** @brief Handles the case where two equality rows are parallel.
    *
    * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$:
    * - If \f$b_q = s \cdot b_r\f$: One row is redundant and can be removed.
    * - Otherwise: The problem is infeasible.
    *
    * @param row1 First equality row
    * @param row2 Second equality row
    * @param row1_data Normalized row data for row1
    * @param row2_data Normalized row data for row2
    * @param[out] infeasible Set to true if infeasibility is detected
    * @return true if reduction was successful, false otherwise
    */
   bool two_parallel_equality_rows(
         const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData row2_data, bool& infeasible) const;

   /** @brief Handles the case where one equality row and one inequality row are parallel.
    *
    * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$ where q is equality and r is inequality:
    * - If \f$s > 0\f$: Discard inequality if \f$b_q \leq s \cdot b_r\f$, infeasible if \f$b_q > s \cdot b_r\f$
    * - If \f$s < 0\f$: Discard inequality if \f$b_q \geq s \cdot b_r\f$, infeasible if \f$b_q < s \cdot b_r\f$
    *
    * @param row_eq Equality row
    * @param row_ineq Inequality row
    * @param roweq_data Normalized row data for equality row
    * @param rowineq_data Normalized row data for inequality row
    * @param[out] infeasible Set to true if infeasibility is detected
    * @return true if reduction was successful, false otherwise
    */
   bool parallel_equality_and_inequality_row(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq, const rowlib::rowData& roweq_data,
         const rowlib::rowData rowineq_data, bool& infeasible) const;

   /** @brief Handles the case where two inequality rows are parallel.
    *
    * Given \f$A_{q \cdot} = s \cdot A_{r \cdot}\f$:
    * - If \f$s > 0\f$: Discard row r if \f$b_q \leq s \cdot b_r\f$
    * - If \f$s < 0\f$:
    *   * Discard row q if \f$b_q \geq s \cdot b_r\f$
    *   * Merge into ranged row \f$s \cdot b_r \leq A_{q \cdot} x \leq b_q\f$ if \f$b_q > s \cdot b_r\f$
    *   * Merge into equation \f$A_{q \cdot} x = b_q\f$ if \f$b_q = s \cdot b_r\f$
    *   * Infeasible if \f$b_q < s \cdot b_r\f$
    *
    * @param row1 First inequality row
    * @param row2 Second inequality row
    * @param row1_data Normalized row data for row1
    * @param row2_data Normalized row data for row2
    * @param[out] infeasible Set to true if infeasibility is detected
    * @return true if reduction was successful, false otherwise
    */
   bool two_parallel_inequality_rows(
         const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const;

   /** @brief Handles the case where two equality rows are nearly parallel (differ by singleton variables).
    *
    * Nearly parallel rows become parallel after accounting for singleton variables. The singleton variables
    * are temporarily removed when computing row support and coefficient hashes. If \f$a_r \neq 0\f$ (where
    * \f$a_r\f$ is the coefficient of the singleton variable in row r), this method performs a substitution
    * for the singleton in r with the singleton in q. The bounds on the singleton in q can be tightened
    * based on the relationship between the rows. After the substitution, the rows are now parallel and
    * can be handled as such, with one row being removed as redundant.
    *
    * @param row1 First equality row
    * @param row2 Second equality row
    * @param row1_data Normalized row data for row1 (contains singleton information)
    * @param row2_data Normalized row data for row2 (contains singleton information)
    * @param[out] infeasible Set to true if infeasibility is detected
    * @return true if reduction was successful, false otherwise
    */
   bool two_nearly_parallel_equality_rows(
         const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const;

   /** @brief Handles the case where one equality row and one inequality row are nearly parallel.
    *
    * The equality row q contains a singleton variable, and there is a parallel inequality row r.
    * The singleton variable is temporarily removed when computing row support and coefficient hashes
    * to identify the parallel relationship. This method tightens the bounds on the singleton variable
    * in row q based on the inequality constraint in row r. After the bound tightening, the inequality
    * row r is redundant and can be removed.
    *
    * @param row_eq Equality row (contains singleton variable)
    * @param row_ineq Inequality row
    * @param row_data_eq Normalized row data for equality row (contains singleton information)
    * @param row_data_ineq Normalized row data for inequality row
    * @param[out] infeasible Set to true if infeasibility is detected
    * @return true if reduction was successful, false otherwise
    */
   bool nearly_parallel_equality_and_inequality_row(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq, const rowlib::rowData& row_data_eq,
         const rowlib::rowData& row_data_ineq, bool& infeasible) const;

   /** @brief Handles the case where two inequality rows are nearly parallel (both contain singleton variables).
    *
    * Both rows q and r contain singleton variables, where the singleton in row q is \f$x_1\f$ and the singleton
    * in row r is \f$x_2\f$. The singleton variables are temporarily removed when computing row support and
    * coefficient hashes to identify the parallel relationship. This method performs variable aggregation to
    * eliminate one singleton variable and then removes the redundant row.
    *
    * The reduction requires the following conditions to be satisfied:
    * - \f$s > 0\f$ (the scaling factor between the rows)
    * - \f$b_q = s \cdot b_r\f$ (the right-hand sides are proportional)
    * - \f$a_q \cdot l_1 = s \cdot a_r \cdot l_2\f$ (lower bounds on singletons are proportional, where
    *   \f$l_1\f$ is the lower bound on singleton \f$x_1\f$ in row q and \f$l_2\f$ is the lower bound on
    *   singleton \f$x_2\f$ in row r)
    * - \f$a_q \cdot u_1 = s \cdot a_r \cdot u_2\f$ (upper bounds on singletons are proportional, where
    *   \f$u_1\f$ is the upper bound on singleton \f$x_1\f$ in row q and \f$u_2\f$ is the upper bound on
    *   singleton \f$x_2\f$ in row r)
    *
    * If these conditions are met, it is possible to aggregate \f$x_2 = x_1 \cdot (a_q / (s \cdot a_r))\f$
    * and discard row r.
    *
    * @param row1 First inequality row
    * @param row2 Second inequality row
    * @param row1_data Normalized row data for row1 (contains singleton information)
    * @param row2_data Normalized row data for row2 (contains singleton information)
    * @return true if reduction was successful, false otherwise
    */
   bool two_nearly_parallel_inequality_rows(
         const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data) const;

   void substitute_variable_nearly_parallel_rows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2,
         double scalar, double translation, double parallelity) const;
   void update_bounds_nearly_parallel_rows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2,
         double xlow_new, double xupp_new, double scalar, double translation, double parallel_factor, bool& infeasible) const;

   void startParallelRowPresolve();

   /** @brief Removes a redundant row that is parallel to another row.
    *
    * This function removes a row that has been identified as redundant because it is parallel
    * (or nearly parallel) to another row in the system. The row is removed from the presolve
    * data structure, and the postsolver is notified so that the reduction can be reversed
    * during postsolve if needed.
    *
    * The function assumes that rm_row and par_row are parallel rows, where rm_row is redundant
    * and can be safely removed while par_row is kept. Presolve statistics are automatically
    * updated when the row is removed.
    *
    * @param rm_row The redundant row to be removed (must be parallel to par_row)
    * @param par_row The parallel row that is kept in the system
    */
   void remove_redundant_parallel_row(const ROW_INDEX& rm_row, const ROW_INDEX& par_row) const;

   /** @brief Tightens the bounds of row1 based on the parallel relationship with row2.
    *
    * Given two parallel inequality rows where row1 = factor * row2, this function tightens
    * the left-hand side (lhs) and right-hand side (rhs) bounds of row1 based on the bounds
    * of row2 and the scaling factor. The new bounds (lhs_new, rhs_new) are computed from
    * the parallel row relationship and applied to row1.
    *
    * The function handles both linking rows and block rows. For linking rows, it is critical
    * that all MPI processes perform the bound tightening simultaneously to maintain consistency
    * across the distributed system. Both rows must be either linking rows or block rows (not mixed).
    *
    * The bound tightening is performed by taking the intersection of the original bounds of row1
    * and the new bounds computed from row2. If the new bounds result in lhs == rhs (within tolerance),
    * the row effectively becomes an equality constraint, though this conversion is handled separately
    * by the caller.
    *
    * @param row_tightened The row whose bounds will be tightened (must be an inequality row)
    * @param row_tightening The parallel row used to compute new bounds for row_tightened (must be an inequality row)
    * @param clow_new The new left-hand side bound for row_tightened (may be INF_NEG if no tightening)
    * @param cupp_new The new right-hand side bound for row_tightened (may be INF_POS if no tightening)
    * @param factor The scaling factor such that row_tightened = factor * row_tightening
    */
   void tighten_row_bounds(const ROW_INDEX& row_tightened, const ROW_INDEX& row_tightening, double clow_new, double cupp_new, double factor) const;
};
