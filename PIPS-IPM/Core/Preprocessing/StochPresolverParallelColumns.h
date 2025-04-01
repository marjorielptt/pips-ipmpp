/*
 * StochPresolverParallelColumns.h
 *
 *  Created on: 02.05.2018
 *      Author: bzfuslus
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERPARALLELCOLUMNS_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERPARALLELCOLUMNS_H_

#include "Hashing.h"
#include "StochPresolverBase.h"

#include <algorithm>
#include <functional>
#include <unordered_set>

namespace collib {
   struct colData {
      const int id;
      int supportid;
      const int offset_nB;
      const double costcoeff;
      const int lengthB;
      const int* const rowIndicesB;
      const double* const entriesB;
      const int lengthBl;
      const int* const rowIndicesBl;
      const double* const entriesBl;
      const int lengthD;
      const int* const rowIndicesD;
      const double* const entriesD;
      const int lengthDl;
      const int* const rowIndicesDl;
      const double* const entriesDl;

      colData(int id, int offset_nB, double costcoeff, int lengthB, const int* const rowIndicesB,
            const double* const entriesB, const int lengthBl, const int* const rowIndicesBl,
            const double* const entriesBl, int lengthD, const int* const rowIndicesD,
            const double* const entriesD, const int lengthDl, const int* const rowIndicesDl,
            const double* const entriesDl)
         :  id(id),
            supportid(id),
            offset_nB(offset_nB),
            costcoeff(costcoeff),
            lengthB(lengthB),
            rowIndicesB(rowIndicesB),
            entriesB(entriesB),
            lengthBl(lengthBl),
            rowIndicesBl(rowIndicesBl),
            entriesBl(entriesBl),
            lengthD(lengthD),
            rowIndicesD(rowIndicesD),
            entriesD(entriesD),
            lengthDl(lengthDl),
            rowIndicesDl(rowIndicesDl),
            entriesDl(entriesDl)
      {
      }

      friend std::ostream& operator<<(std::ostream& out, const colData& col) {
         out << "ID: " << col.id << ",offset_nB: " << col.offset_nB << ", B_row[";
         for (int i = 0; i < col.lengthB; ++i) {
            if (i != 0)
               out << ",";
            out << col.rowIndicesB[i];
         }
         out << "], Bl_row[";
         for (int i = 0; i < col.lengthBl; ++i) {
            if (i != 0)
               out << ",";
            out << col.rowIndicesBl[i];
         }
         out << "], D_row[";
         for (int i = 0; i < col.lengthD; ++i) {
            if (i != 0)
               out << ",";
            out << col.rowIndicesD[i];
         }
         out << "], Dl_row[";
         for (int i = 0; i < col.lengthDl; ++i) {
            if (i != 0)
               out << ",";
            out << col.rowIndicesDl[i];
         }
         out << "]";
         return out;
      }

      size_t hash_value() const {
         HashUtils hash(lengthB + lengthBl + lengthD + lengthDl);
         for (int i = 0; i < lengthB; i++) {
            hash.combine(rowIndicesB[i]);
         }
         for(int i = 0; i < lengthBl; i++) {
            hash.combine(rowIndicesBl[i] + offset_nB);
         }
         for (int i = 0; i < lengthD; i++) {
            hash.combine(rowIndicesD[i] + 2*offset_nB);
         }
         for(int i = 0; i < lengthDl; i++) {
            hash.combine(rowIndicesDl[i] + 3*offset_nB);
         }

         return hash.getHash();
      }

      size_t coeff_hash_value() const {
         HashUtils hash(lengthB + lengthBl + lengthD + lengthDl);

         for (int i = 0; i < lengthB; i++) {
            hash.combine(entriesB[i]);
         }
         for(int i = 0; i < lengthBl; i++) {
            hash.combine(entriesBl[i]);
         }
         for (int i = 0; i < lengthD; i++) {
            hash.combine(entriesD[i]);
         }
         for(int i = 0; i < lengthDl; i++) {
            hash.combine(entriesDl[i]);
         }
         hash.combine(costcoeff);

         return hash.getHash();
      }

      /* the comparison operator is used to determine if two cols have the same row indices */
      bool operator==(colData const& other) const {
         if (lengthB != other.lengthB)
            return false;

         if (lengthBl != other.lengthBl)
            return false;

         if (lengthD != other.lengthD)
            return false;

         if (lengthDl != other.lengthDl)
            return false;

         if (costcoeff != other.costcoeff)
            return false;

         if (memcmp(static_cast<const void*>(rowIndicesB),
               static_cast<const void*>(other.rowIndicesB),
               lengthB * sizeof(int)))
            return false;

         return !memcmp(static_cast<const void*>(rowIndicesBl),
               static_cast<const void*>(other.rowIndicesBl),
               lengthBl * sizeof(int));

         if (memcmp(static_cast<const void*>(rowIndicesD),
               static_cast<const void*>(other.rowIndicesD),
               lengthD * sizeof(int)))
            return false;

         return !memcmp(static_cast<const void*>(rowIndicesDl),
               static_cast<const void*>(other.rowIndicesDl),
               lengthDl * sizeof(int));
      }
   };

   struct supportHash {
      size_t operator()(const colData& col) const {
         return col.hash_value();
      }
   };

   struct supportEqual {
      bool operator()(const colData& col1, const colData& col2) const {
         return (col1 == col2);
      }
   };
}

class StochPresolverParallelColumns : public StochPresolverBase {
public:
   using col_hashtable = std::unordered_map<collib::colData, int, collib::supportHash, collib::supportEqual>;

   StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverParallelColumns();

   // remove parallel rows
   bool applyPresolving() override;

private:

   /** tolerance for comparing two double values in two different rows and for them being considered equal */
   const double limit_tol_compare_entries;
   int n_rows_removed{0};

   /// extension to the pointer set from StochPresolverBase to point to C and A at the same moment rather than
   /// distinguishing between EQUALITY and INEQUALITY constraints
   const SparseStorageDynamic* currDmat{};
   const SparseStorageDynamic* currDmatTrans{};
   const SparseStorageDynamic* currDlmat{};
   const SparseStorageDynamic* currDlmatTrans{};

   // pointers to the normalized and copied matrix blocks
   std::unique_ptr<SparseStorageDynamic> norm_Bmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Blmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Dmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Dlmat{};
   std::unique_ptr<DenseVector<double>> norm_gParent{};
   std::unique_ptr<DenseVector<double>> norm_gChild{};
   std::unique_ptr<DenseVector<double>> norm_factor{};

   // data for the nearly parallel row case
   std::unique_ptr<DenseVector<int>> rowContainsSingletonVariableA{};
   std::unique_ptr<DenseVector<int>> rowContainsSingletonVariableC{};
   std::unique_ptr<DenseVector<double>> singletonCoeffsColParent{};
   std::unique_ptr<DenseVector<double>> singletonCoeffsColChild{};
   std::unique_ptr<DenseVector<int>> normNnzColParent{};
   std::unique_ptr<DenseVector<int>> normNnzColChild{};
   std::unique_ptr<SparseStorageDynamic> norm_BmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_BlmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_DmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_DlmatTrans{};

   // number of rows of the A or B block
   int mA{0};
   // number of columns of the A or C block
   int nA{0};

   void setNormalizedPointers(int node);
   void setNormalizedPointersMatrices(int node);
   void setNormalizedPointersObjective(int node);
   void setNormalizedNormFactors(int node);
   void setNormalizedSingletonFlags(int node);
   void setNormalizedReductionPointers(int node);
   void updateExtendedPointersForCurrentNode(int node);

   void removeSingletonVars();
   void removeEntry(int colIdx, DenseVector<int>& rowContainsSingletonVar, SparseStorageDynamic& matrix, SparseStorageDynamic& matrixTrans,
         DenseVector<int>& nnzRow, DenseVector<int>& nnzCol, bool parent);
   double removeEntryInDynamicStorage(SparseStorageDynamic& storage, int row, int col) const;

   void normalizeTransBlocksRowwise(SparseStorageDynamic* b_mat, SparseStorageDynamic* bl_mat,
      SparseStorageDynamic* d_mat, SparseStorageDynamic* dl_mat, DenseVector<double>* grad,
      DenseVector<double>* factor) const;
   void insertColumnsIntoHashtable(col_hashtable& cols, std::vector<collib::colData>& col_data,
      std::vector<int>& col_index, const SparseStorageDynamic* BblockTrans,
      const SparseStorageDynamic* BlblockTrans, const SparseStorageDynamic* DblockTrans,
      const SparseStorageDynamic* DlblockTrans, const DenseVector<int>* nnz_col_norm,
      const DenseVector<int>* nnz_col_orig, const DenseVector<double>* norm_grad);
   size_t getBucketEnd(const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, size_t start);
   void compareColumnsInBucket(size_t start, size_t end, const std::vector<int>& col_index,
      const std::vector<collib::colData>& col_data, int& nRowElims, int node);
   bool checkRowsAreParallel(const collib::colData& row1, const collib::colData& row2) const;

   void tightenOriginalBoundsOfRow1(const ROW_INDEX& row1, const ROW_INDEX& row2) const;

   double getSingletonCoefficient(const COL_INDEX& col) const;

   COL_INDEX getRowSingletonVariable(const ROW_INDEX& row) const;
   bool rowContainsSingletonVariable(const ROW_INDEX& row) const;

   void tightenBoundsForSingleVar(int singleColIdx, double newxlow, double newxupp);

   bool twoParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const;
   bool parallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq) const;
   bool twoParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const;

   bool twoNearlyParallelEqualityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const;
   bool nearlyParallelEqualityAndInequalityRow(const ROW_INDEX& row_eq, const ROW_INDEX& row_ineq) const;
   bool twoNearlyParallelInequalityRows(const ROW_INDEX& row1, const ROW_INDEX& row2) const;

   void tightenLinkingVarsBounds();

};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERPARALLELCOLUMNS_H_ */
