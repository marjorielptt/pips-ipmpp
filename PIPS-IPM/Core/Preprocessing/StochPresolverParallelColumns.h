/*
 * StochPresolverParallelColumns.h
 *
 *  Created on: 02.05.2018
 *      Author: bzfuslus
 */

#pragma once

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
   const double cost_coeff;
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

   colData(int id, int offset_nB, double cost_coeff, int lengthB, const int* const rowIndicesB, const double* const entriesB, const int lengthBl,
         const int* const rowIndicesBl, const double* const entriesBl, int lengthD, const int* const rowIndicesD, const double* const entriesD,
         const int lengthDl, const int* const rowIndicesDl, const double* const entriesDl)
       : id(id), supportid(id), offset_nB(offset_nB), cost_coeff(cost_coeff), lengthB(lengthB), rowIndicesB(rowIndicesB), entriesB(entriesB),
         lengthBl(lengthBl), rowIndicesBl(rowIndicesBl), entriesBl(entriesBl), lengthD(lengthD), rowIndicesD(rowIndicesD), entriesD(entriesD),
         lengthDl(lengthDl), rowIndicesDl(rowIndicesDl), entriesDl(entriesDl) {}

   friend std::ostream& operator<<(std::ostream& out, const colData& col) {
      out << "ID: " << col.id << ", offset_nB: " << col.offset_nB;
      out << ", objcoeff: " << col.cost_coeff << ", B_row[";
      for (int i = 0; i < col.lengthB; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesB[i] << "," << col.entriesB[i] << ")";
      }
      out << "], Bl_row[";
      for (int i = 0; i < col.lengthBl; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesBl[i] << "," << col.entriesBl[i] << ")";
      }
      out << "], D_row[";
      for (int i = 0; i < col.lengthD; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesD[i] << "," << col.entriesD[i] << ")";
      }
      out << "], Dl_row[";
      for (int i = 0; i < col.lengthDl; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesDl[i] << "," << col.entriesDl[i] << ")";
      }
      out << "]";
      return out;
   }

   size_t hash_value() const {
      HashUtils hash(lengthB + lengthBl + lengthD + lengthDl);
      for (int i = 0; i < lengthB; i++) {
         hash.combine(rowIndicesB[i]);
      }
      for (int i = 0; i < lengthBl; i++) {
         hash.combine(rowIndicesBl[i] + offset_nB);
      }
      for (int i = 0; i < lengthD; i++) {
         hash.combine(rowIndicesD[i] + 2 * offset_nB);
      }
      for (int i = 0; i < lengthDl; i++) {
         hash.combine(rowIndicesDl[i] + 3 * offset_nB);
      }

      return hash.getHash();
   }

   size_t coeff_hash_value() const {
      HashUtils hash(lengthB + lengthBl + lengthD + lengthDl);

      for (int i = 0; i < lengthB; i++) {
         hash.combine(entriesB[i]);
      }
      for (int i = 0; i < lengthBl; i++) {
         hash.combine(entriesBl[i]);
      }
      for (int i = 0; i < lengthD; i++) {
         hash.combine(entriesD[i]);
      }
      for (int i = 0; i < lengthDl; i++) {
         hash.combine(entriesDl[i]);
      }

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

      if (memcmp(static_cast<const void*>(rowIndicesB), static_cast<const void*>(other.rowIndicesB), lengthB * sizeof(int)))
         return false;

      return !memcmp(static_cast<const void*>(rowIndicesBl), static_cast<const void*>(other.rowIndicesBl), lengthBl * sizeof(int));

      if (memcmp(static_cast<const void*>(rowIndicesD), static_cast<const void*>(other.rowIndicesD), lengthD * sizeof(int)))
         return false;

      if (memcmp(static_cast<const void*>(rowIndicesDl), static_cast<const void*>(other.rowIndicesDl), lengthDl * sizeof(int)))
         return false;

      return true;
   }
};

struct supportHash {
   size_t operator()(const colData& col) const { return col.hash_value(); }
};

struct supportEqual {
   bool operator()(const colData& col1, const colData& col2) const { return (col1 == col2); }
};
} // namespace collib

class StochPresolverParallelColumns : public StochPresolverBase {
public:
   using col_hashtable = std::unordered_map<collib::colData, int, collib::supportHash, collib::supportEqual>;

   StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverParallelColumns();

   /** The presolve routine assumes that all columns are in their respective blocks. We are only considering the B and D
    * matrices in this presolve routine, as we are not detecting parallel columns in the linking variables.
    * TODO: extend the presolve to consider the linking variables
    */
   bool applyPresolving() override;

private:
   /** tolerance for comparing two double values in two different columns and for them being considered equal */
   const double limit_tol_compare_entries;
   int n_cols_removed{0};

   /* extension to the pointer set from StochPresolverBase to point to C and A at the same moment rather than
    * distinguishing between EQUALITY and INEQUALITY constraints
    */
   const SparseStorageDynamic* currDmat{};
   const SparseStorageDynamic* currDmatTrans{};
   const SparseStorageDynamic* currDlmat{};
   const SparseStorageDynamic* currDlmatTrans{};
   const DenseVector<int>* currNnzRowC{};

   /* pointers to the normalized and copied matrix blocks */
   std::unique_ptr<SparseStorageDynamic> norm_Bmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Blmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Dmat{};
   std::unique_ptr<SparseStorageDynamic> norm_Dlmat{};
   std::unique_ptr<DenseVector<double>> norm_gParent{};
   std::unique_ptr<DenseVector<double>> norm_gChild{};
   std::unique_ptr<DenseVector<double>> norm_factor{};

   /* data for the nearly parallel row case */
   std::unique_ptr<DenseVector<int>> normNnzRowC{};
   std::unique_ptr<DenseVector<int>> normNnzColParent{};
   std::unique_ptr<DenseVector<int>> normNnzColChild{};
   std::unique_ptr<SparseStorageDynamic> norm_BmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_BlmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_DmatTrans{};
   std::unique_ptr<SparseStorageDynamic> norm_DlmatTrans{};

   /* number of rows of the B block.
    * TODO: should this be B + Bl + D + Dl???
    */
   int mA{0};
   /* number of columns of the B/D block */
   int nA{0};

   /** setting the normalized pointers for performing the presolve */
   void setNormalizedPointers(int node);

   /** If it is no dummy child, sets normalized pointers:
    * For the matrix blocks B and D and their transposed matrices.
    * Sets the pointers to currNnzColChild.
    * Sets mA and nA correctly.
    */
   void setNormalizedPointersMatrices(int node);

   /** setting the normailized pointers for the objective coefficients. */
   void setNormalizedPointersObjective(int node);

   /** setting the factors used for the normalisation of the columns */
   void setNormalizedNormFactors(int node);

   /** setting the pointers to the current number of non-zeros */
   void setNormalizedReductionPointers(int node);

   /** sets an extended set of pointers for the current node
    *
    *  TODO: doesn't set the pointers for the linking variables.
    */
   void updateExtendedPointersForCurrentNode(int node);

   /** Normalizes the columns of the matrices by normalizing the rows of the transposed blocks.
    *
    *  NOTE: cupp can be either the rhs for the equality system or upper bounds for inequalities
    *
    *  TODO : there seems to be no numerical threshold for the normalization below .. this should be fixed - rows with fairly different coefficients could be regarded equal
    */
   void normalizeTransBlocksRowwise(SparseStorageDynamic* b_mat, SparseStorageDynamic* bl_mat, SparseStorageDynamic* d_mat,
         SparseStorageDynamic* dl_mat, DenseVector<double>* grad, DenseVector<double>* factor) const;
   void insertColumnsIntoHashtable(col_hashtable& cols, std::vector<collib::colData>& col_data, std::vector<int>& col_index,
         const SparseStorageDynamic* BblockTrans, const SparseStorageDynamic* BlblockTrans, const SparseStorageDynamic* DblockTrans,
         const SparseStorageDynamic* DlblockTrans, const DenseVector<int>* nnz_col_norm, const DenseVector<int>* nnz_col_orig,
         const DenseVector<double>* norm_grad);

   /** given a start index, determines the end index of the bucket.
    *  The bucket requires the support id and coefficient hash values to be the same.
    */
   size_t getBucketEnd(const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, size_t start);

   /** Per bucket in col_coefficients_hashtable, compare the containing columns and check if they are parallel.
    *  If so, consider the different possible cases. If a row can be removed, the action is applied
    *  to the original matrices (not the normalized copies).
    */
   void compareColumnsInBucket(
         size_t start, size_t end, const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, int& nRowElims, int node);

   /** Compare two columns if the normalized coefficients are the same, at the same columns indices. */
   bool checkColumnsAreParallel(const collib::colData& col1, const collib::colData& col2) const;

   /** two columns are identified as parallel. One of the columns will be discarded. */
   bool twoParallelColumns(const COL_INDEX& col1, const COL_INDEX& col2);

   /** two columns are parallel in their constraints coefficients, but the objective coefficients have a different ratio.
    * In this case, one of the columns may be fixed based on the dual solutions
    */
   bool twoNearlyParallelColumns(
         const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2) const;

   /** given a pair of parallel columns, one of the columns is removed and the remaining is the aggregation of the two
    * columns. Column j is remove and column k becomes the aggregated column
    *
    * NOTE: this method can only be used when the objective coefficients are in the same ratio as the column coefficients.
    */
   void removeRedundantParallelColumn(const COL_INDEX& colj, const COL_INDEX& colk, const double factor);
};
