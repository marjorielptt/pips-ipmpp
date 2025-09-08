/*
 * StochPresolverParallelRows.h
 *
 *  Created on: 02.05.2018
 *      Author: bzfuslus
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERPARALLELROWS_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERPARALLELROWS_H_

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
      const double factor;
   const int lengthA;
      const int* const colindicesA;
   const double* const entriesA;
   const int lengthB;
      const int* const colindicesB;
   const double* const entriesB;
      rowData* next;

      rowData(int id, int offset_nA, double factor, int lengthA, const int* const colindicesA,
            const double* const entriesA, const int lengthB, const int* const colindicesB,
            const double* const entriesB)
         :  id(id),
            supportid(id),
            offset_nA(offset_nA),
            factor(factor),
            lengthA(lengthA),
            colindicesA(colindicesA),
            entriesA(entriesA),
            lengthB(lengthB),
            colindicesB(colindicesB),
            entriesB(entriesB),
            next(nullptr)
      {
      }

   friend std::ostream& operator<<(std::ostream& out, const rowData& row) {
         out << "ID: " << row.id << ",offset_nA: " << row.offset_nA;
         out << ", factor: " << row.factor << ", A_col[";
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

   uint64_t hash_value() const {
      HashUtils hash(lengthA + lengthB);
      for (int i = 0; i < lengthA; i++) {
            hash.combine(colindicesA[i]);
      }
      for (int i = 0; i < lengthB; i++) {
            hash.combine(colindicesB[i] + offset_nA);
      }

      return hash.getHash();
   }

   uint64_t coeff_hash_value() const {
      HashUtils hash(lengthA + lengthB);

      for (int i = 0; i < lengthA; i++) {
            hash.combine(entriesA[i] / factor);
      }
      for (int i = 0; i < lengthB; i++) {
            hash.combine(entriesB[i] / factor);
      }

      return hash.getHash();
   }

   /* the comparison operator is used to determine if two rows have the same column indices */
   bool operator==(rowData const& other) const {
      if (lengthA != other.lengthA)
         return false;

      if (lengthB != other.lengthB)
         return false;

         if (lengthA > 0 && memcmp(static_cast<const void*>(colindicesA),
               static_cast<const void*>(other.colindicesA),
               lengthA * sizeof(int)))
            return false;

         return !(lengthB > 0 && memcmp(static_cast<const void*>(colindicesB),
               static_cast<const void*>(other.colindicesB),
               lengthB * sizeof(int)));
      }
   };

   #include <vector>

   // Forward declaration is needed if rowData is a different, valid type.
   // But it's more likely a typo for linkRowData.
   // struct rowData; 

   struct linkRowData {
       const int id;
       int supportid;
       const int offset_nA;
       const double factor;
       std::vector<int> colindices;
       std::vector<double> entries;

       linkRowData(int id_param, int offset_param, double factor_param, const std::vector<int>& colindices_param, const std::vector<double>& entries_param)
           : id(id_param),
             supportid(id_param),
             offset_nA(offset_param),
             factor(factor_param),
             colindices(colindices_param),
             entries(entries_param)
       {
       }

      friend std::ostream& operator<<(std::ostream& out, const linkRowData& row) {
         out << "ID: " << row.id << ",offset_nA: " << row.offset_nA << ", col[";
         for (size_t i = 0; i < row.colindices.size(); ++i) {
            if (i != 0)
               out << ",";
            out << "(" << row.colindices[i] << "," << row.entries[i] / row.factor << ")";
         }
         out << "]";
         return out;
      }

      size_t hash_value() const {
         HashUtils hash(colindices.size());
         for (const int idx : colindices)
            hash.combine(idx);

         return hash.getHash();
      }

      size_t coeff_hash_value() const {
         HashUtils hash(entries.size());
         for (const int entry : entries)
            hash.combine(entry / factor);

         return hash.getHash();
      }

      /* the comparison operator is used to determine if two rows have the same column indices */
      bool operator==(linkRowData const& other) const {
         if (colindices.size() != other.colindices.size())
            return false;

         return !(colindices.size() > 0 &&
            memcmp(static_cast<const void*>(colindices.data()),
               static_cast<const void*>(other.colindices.data()),
               colindices.size() * sizeof(int)));
      }

      linkRowData& operator+=(const linkRowData& rhs) {
         colindices.insert(colindices.begin(), rhs.colindices.begin(), rhs.colindices.end());
         entries.insert(entries.begin(), rhs.entries.begin(), rhs.entries.end());

         return *this;
      }
   };


   template<typename T>
   struct supportHash {
      size_t operator()(const T& row) const {
         return row.hash_value();
      }
   };

   template<typename T>
   struct supportEqual {
      bool operator()(const T& row1, const T& row2) const {
         return (row1 == row2);
      }
   };
}

class StochPresolverParallelRows : public StochPresolverBase {
public:
   using row_hashtable = std::unordered_map<rowlib::rowData, int, rowlib::supportHash<rowlib::rowData>, rowlib::supportEqual<rowlib::rowData>>;
   using linkrow_hashtable = std::unordered_map<rowlib::linkRowData, int, rowlib::supportHash<rowlib::linkRowData>, rowlib::supportEqual<rowlib::linkRowData>>;

   StochPresolverParallelRows(PresolveData& presolve_data, const DistributedProblem& origProb);
   ~StochPresolverParallelRows() override = default;

protected:
   /** Execution method of the presolver. The presolver needs to make sure that infeasible and unbounded are synchronised between all MPI processes.
    */
   void run(bool& infeasible, bool& unbounded) override;

private:

   /** tolerance for comparing two double values in two different rows and for them being considered equal */
   const double limit_tol_compare_entries;

   /// extension to the pointer set from StochPresolverBase to point to C and A at the same moment rather than
   /// distinguishing between EQUALITY and INEQUALITY constraints
   const SparseStorageDynamic* currCmat{};
   const SparseStorageDynamic* currCmatTrans{};
   const SparseStorageDynamic* currDmat{};
   const SparseStorageDynamic* currDmatTrans{};
   const DenseVector<int>* currNnzRowC{};

   // pointers to the normalized and copied matrix blocks
   std::unique_ptr<SparseStorageDynamic> norm_Amat{};
   std::unique_ptr<SparseStorageDynamic> norm_Bmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Cmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Dmat{};
   std::unique_ptr<DenseVector<double>> norm_b{};
   std::unique_ptr<DenseVector<double>> norm_clow{};
   std::unique_ptr<DenseVector<double>> norm_cupp{};
   std::unique_ptr<DenseVector<double>> norm_iclow{};
   std::unique_ptr<DenseVector<double>> norm_icupp{};
   std::unique_ptr<DenseVector<double>> norm_factorC{};
   std::unique_ptr<DenseVector<double>> norm_factorA{};

   // data for the nearly parallel row case
   std::unique_ptr<DenseVector<int>> rowContainsSingletonVariableA{};
   std::unique_ptr<DenseVector<int>> rowContainsSingletonVariableC{};
   std::unique_ptr<DenseVector<double>> singletonCoeffsColParent{};
   std::unique_ptr<DenseVector<double>> singletonCoeffsColChild{};
   std::unique_ptr<DenseVector<int>> normNnzRowA{};
   std::unique_ptr<DenseVector<int>> normNnzRowC{};
   std::unique_ptr<DenseVector<int>> normNnzColParent{};
   std::unique_ptr<DenseVector<int>> normNnzColChild{};
   std::unique_ptr<SparseStorageDynamic> norm_AmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_BmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_CmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_DmatTrans{};

   // number of rows of the A or B block
   int mA{0};
   // number of columns of the A or C block
   int nA{0};

   void setNormalizedPointers(int node);
   void setNormalizedPointersMatrices(int node);
   void setNormalizedPointersMatrixBounds(int node);
   void setNormalizedNormFactors(int node);
   void setNormalizedSingletonFlags(int node);
   void setNormalizedReductionPointers(int node);
   void updateExtendedPointersForCurrentNode(int node);

   void removeSingletonVars();
   void removeEntry(int colIdx, DenseVector<int>& rowContainsSingletonVar, SparseStorageDynamic& matrix, SparseStorageDynamic& matrixTrans,
         DenseVector<int>& nnzRow, DenseVector<int>& nnzCol, bool parent);
   double removeEntryInDynamicStorage(SparseStorageDynamic& storage, int row, int col) const;

   void normalizeBlocksRowwise(SystemType system_type, SparseStorageDynamic* a_mat, SparseStorageDynamic* b_mat, DenseVector<double>* cupp,
         DenseVector<double>* clow, DenseVector<double>* icupp, DenseVector<double>* iclow) const;
   void insertRowsIntoHashtable(row_hashtable& rows, std::vector<rowlib::rowData>& row_data, std::vector<int>& row_index,
         const SparseStorageDynamic* Ablock, const SparseStorageDynamic* Bblock, SystemType system_type, const DenseVector<int>* nnz_row_norm,
         const DenseVector<int>* nnz_row_orig);
   size_t getBucketEnd(const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data, size_t start);
   void compareRowsInBucket(
         size_t start, size_t end, const std::vector<int>& row_index, const std::vector<rowlib::rowData>& row_data, int node, bool& infeasible);
   bool checkRowsAreParallel(const rowlib::rowData& row1, const rowlib::rowData& row2) const;

   void tightenOriginalBoundsOfRow1(const ROW_INDEX& row1, const ROW_INDEX& row2, bool& infeasible) const;

   double getSingletonCoefficient(const COL_INDEX& col) const;

   COL_INDEX getRowSingletonVariable(const ROW_INDEX& row) const;
   bool rowContainsSingletonVariable(const ROW_INDEX& row) const;

   void tightenBoundsForSingleVar(int singleColIdx, double newxlow, double newxupp);

   bool twoParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, bool& infeasible) const;
   bool parallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq, bool& infeasible) const;
   bool twoParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, bool& infeasible) const;

   bool twoNearlyParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2, bool& infeasible) const;
   bool nearlyParallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq, bool& infeasible) const;
   bool twoNearlyParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const;

   void tightenLinkingVarsBounds();

   void substituteVariableNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2,
         double scalar, double translation, double parallelity) const;
   void tightenBoundsNearlyParallelRows(const ROW_INDEX& row1, const ROW_INDEX& row2, const COL_INDEX& col1, const COL_INDEX& col2, double xlow_new,
         double xupp_new, double scalar, double translation, double parallel_factor, bool& infeasible) const;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERPARALLELROWS_H_ */
