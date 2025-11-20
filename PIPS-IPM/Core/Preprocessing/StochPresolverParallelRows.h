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

#include <functional>
#include <unordered_set>

namespace rowlib {
   struct rowData {
      const int id;
      int supportid;
      const int offset_nA;
      double factor;
      const int singletoncol;
      const double singletoncoeff;
      const int lengthA;
      const int* const colindicesA;
      const double* const entriesA;
      const int lengthB;
      const int* const colindicesB;
      const double* const entriesB;

      rowData(int id, int offset_nA, int singletoncol, double singletoncoeff, int lengthA, const int* const colindicesA,
            const double* const entriesA, const int lengthB, const int* const colindicesB,
            const double* const entriesB)
         :  id(id),
            supportid(id),
            offset_nA(offset_nA),
            factor(0.0),
            singletoncol(singletoncol),
            singletoncoeff(singletoncoeff),
            lengthA(lengthA),
            colindicesA(colindicesA),
            entriesA(entriesA),
            lengthB(lengthB),
            colindicesB(colindicesB),
            entriesB(entriesB)
      {
         if (get_length_a() > 0)
         {
            if (colindicesA[0] == singletoncol)
               factor = entriesA[1];
            else
               factor = entriesA[0];
         }
         else
         {
            assert(get_length_b() > 0);
            if (colindicesB[0] + offset_nA == singletoncol)
               factor = entriesB[1];
            else
               factor = entriesB[0];
         }
         assert(!PIPSisZero(factor));
      }

      friend std::ostream& operator<<(std::ostream& out, const rowData& row) {
         out << "ID: " << row.id << ",offset_nA: " << row.offset_nA;
      out << ", factor: " << row.factor << ", singletoncol: " << row.singletoncol;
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

      const int get_length_a() const {
         return lengthA - (singletoncol >= 0 && singletoncol < offset_nA ? 1 : 0);
      }

      const int get_length_b() const {
         return lengthB - (singletoncol >= offset_nA ? 1 : 0);
      }

      const int get_length() const {
         return get_length_a() + get_length_b();
      }

      size_t hash_value() const {
         HashUtils hash(get_length());
         for (int i = 0; i < lengthA; i++) {
            if (colindicesA[i] == singletoncol)
               continue;

            hash.combine(colindicesA[i]);
         }
         for(int i = 0; i < lengthB; i++) {
            if (colindicesB[i] + offset_nA == singletoncol)
               continue;

            hash.combine(colindicesB[i] + offset_nA);
         }

         return hash.getHash();
      }

      size_t coeff_hash_value() const {
         HashUtils hash(get_length());

         for (int i = 0; i < lengthA; i++) {
            if (colindicesA[i] == singletoncol)
               continue;

            hash.combine(entriesA[i] / factor);
         }
         for(int i = 0; i < lengthB; i++) {
            if (colindicesB[i] + offset_nA == singletoncol)
               continue;

            hash.combine(entriesB[i] / factor);
         }

         return hash.getHash();
      }

      bool has_same_coefficients(rowData const& other, double tolerance) const {
         if ((singletoncol < 0 || singletoncol >= offset_nA) && (other.singletoncol < 0 || other.singletoncol >= other.offset_nA))
         {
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
               if(!PIPSisEQ(entriesA[i] / factor, other.entriesA[j] / other.factor, tolerance))
                  return false;
               i++; j++;
            }

         }

         if (singletoncol < offset_nA && other.singletoncol < other.offset_nA)
         {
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
               if(!PIPSisEQ(entriesB[i] / factor, other.entriesB[j] / other.factor, tolerance))
                  return false;
               i++; j++;
            }
         }

         return true;
      }

      /* the comparison operator is used to determine if two rows have the same column indices */
      bool operator==(rowData const& other) const {
         if ((singletoncol < 0 || singletoncol >= offset_nA) && (other.singletoncol < 0 || other.singletoncol >= other.offset_nA))
         {
            if (lengthA != other.lengthA)
               return false;

            if (lengthA > 0 && memcmp(static_cast<const void*>(colindicesA),
                  static_cast<const void*>(other.colindicesA),
                  lengthA * sizeof(int)))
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
               if(colindicesA[i] != other.colindicesA[j])
                  return false;
               i++; j++;
            }

         }

         if (singletoncol < offset_nA && other.singletoncol < other.offset_nA)
         {
            if (lengthB != other.lengthB)
               return false;

            if (lengthB > 0 && memcmp(static_cast<const void*>(colindicesB),
                  static_cast<const void*>(other.colindicesB),
                  lengthB * sizeof(int)))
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
               if(colindicesB[i] != other.colindicesB[j])
                  return false;
               i++; j++;
            }
         }

         return true;
      }
   };

   struct supportHash {
      size_t operator()(const rowData& row) const {
         return row.hash_value();
      }
   };

   struct supportEqual {
      bool operator()(const rowData& row1, const rowData& row2) const {
         return (row1 == row2);
      }
   };
}

class StochPresolverParallelRows : public StochPresolverBase {
public:
   using row_hashtable = std::unordered_map<rowlib::rowData, int, rowlib::supportHash, rowlib::supportEqual>;
   StochPresolverParallelRows(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverParallelRows() = default;

   /** The presolve routine assumes that all columns are in their respective blocks. This methods first identifies parallel block
    * columns to remove, then the parallel linking columns are detected.
    */
   void run(bool& infeasible, bool& unbounded) override;

private:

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


   // data for the nearly parallel row case
   std::vector<int> rowContainsSingletonVariableA{};
   std::vector<int> rowContainsSingletonVariableC{};
   std::vector<double> singletonCoeffsColParent{};
   std::vector<double> singletonCoeffsColChild{};

   // number of rows of the A or B block
   int mA{0};
   // number of rows of the C or D block
   int mC{0};
   // number of columns of the A block
   int nA{0};
   // number of columns of the C block
   int nC{0};

   void set_matrix_pointers(int node);
   void setNormalizedPointersMatrices(int node);
   void setNormalizedPointersMatrixBounds(int node);
   void setNormalizedNormFactors(int node);
   void set_singleton_flags(int node);
   void update_extended_pointers_for_current_node(int node);

   void cleanup();

   void findSingletonVars();
   void store_singleton_entry(int colIdx, std::vector<int>& rowContainsSingletonVar, SparseStorageDynamic& matrixTrans,
         const int offset, bool parent);
   double removeEntryInDynamicStorage(SparseStorageDynamic& storage, int row, int col) const;

   void normalizeBlocksRowwise(SystemType system_type, SparseStorageDynamic* a_mat, SparseStorageDynamic* b_mat, DenseVector<double>* cupp,
         DenseVector<double>* clow, DenseVector<double>* icupp, DenseVector<double>* iclow) const;
   void insert_rows_into_hashtable(row_hashtable& rows, std::vector<rowlib::rowData>& row_data,
      std::vector<int>& row_index, const SparseStorageDynamic* Ablock,
      const SparseStorageDynamic* Bblock, SystemType system_type,
      const DenseVector<int>* nnz_row_orig, const int& offset, const bool parent);
   size_t getBucketEnd(const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data, size_t start);
   void compareRowsInBucket(size_t start, size_t end, const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data,
         int node, bool& infeasible);
   bool checkRowsAreParallel(const rowlib::rowData& row1, const rowlib::rowData& row2) const;

   void tightenOriginalBoundsOfRow1(const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const;

   double get_singleton_coeff(const COL_INDEX& col) const;

   COL_INDEX get_row_singleton_col(const ROW_INDEX& row, const rowlib::rowData& data) const;
   bool row_contains_singleton_col(const rowlib::rowData& data) const;

   void tightenBoundsForSingleVar(int singleColIdx, double newxlow, double newxupp);

   bool twoParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData row2_data, bool& infeasible) const;
   bool parallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq, const rowlib::rowData& roweq_data, const rowlib::rowData rowineq_data, bool& infeasible) const;
   bool twoParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const;

   bool twoNearlyParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data, bool& infeasible) const;
   bool nearlyParallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq, const rowlib::rowData& row_data_eq, const rowlib::rowData& row_data_ineq, bool& infeasible) const;
   bool twoNearlyParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const rowlib::rowData& row1_data, const rowlib::rowData& row2_data) const;

   void tightenLinkingVarsBounds();

   void substituteVariableNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2,
         double scalar, double translation, double parallelity) const;
   void tightenBoundsNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double xlow_new,
         double xupp_new, double scalar, double translation, double parallel_factor, bool& infeasible) const;
};
