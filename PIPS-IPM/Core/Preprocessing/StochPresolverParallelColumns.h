/**
 * @file StochPresolverParallelColumns.C
 * @author Stephen J. Maher
 * @brief presolve method to detect and remove duplicate columns
 *
 * This presolve method is based on the duplicate columns presolving from Andersen and Andersen (1995). The presolve
 * routine only considers the block variables, and not the linking variables. This is to limit the communication across
 * the processes.
 *
 * In Andersen and Andersen (1995), there are two cases for parallel columns
 *    1. the objective coefficients are scaled the same as the constraint coefficients
 *    2. the objective coefficients have a different scale.
 *
 * In the case of 1. the columns are merged into one, with the variable bounds updated accordingly. In the
 * case of 2. it is possible to fix one of the columns based on their dual solutions.
 *
 * TODO: extend the presolve to detect parallel columns in the linking variables.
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
   const double factor;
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

   colData(int id, int offset_nB, double factor, double cost_coeff, int lengthB, const int* const rowIndicesB, const double* const entriesB,
         const int lengthBl, const int* const rowIndicesBl, const double* const entriesBl, int lengthD, const int* const rowIndicesD,
         const double* const entriesD, const int lengthDl, const int* const rowIndicesDl, const double* const entriesDl)
       : id(id), supportid(id), offset_nB(offset_nB), factor(factor), cost_coeff(cost_coeff), lengthB(lengthB), rowIndicesB(rowIndicesB),
         entriesB(entriesB), lengthBl(lengthBl), rowIndicesBl(rowIndicesBl), entriesBl(entriesBl), lengthD(lengthD), rowIndicesD(rowIndicesD),
         entriesD(entriesD), lengthDl(lengthDl), rowIndicesDl(rowIndicesDl), entriesDl(entriesDl) {}

   friend std::ostream& operator<<(std::ostream& out, const colData& col) {
      out << "ID: " << col.id << ", offset_nB: " << col.offset_nB;
      out << ", factor: " << col.factor << ", objcoeff: " << col.cost_coeff / col.factor;
      out << ", B_row[";
      for (int i = 0; i < col.lengthB; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesB[i] << "," << col.entriesB[i] / col.factor << ")";
      }
      out << "], Bl_row[";
      for (int i = 0; i < col.lengthBl; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesBl[i] << "," << col.entriesBl[i] / col.factor << ")";
      }
      out << "], D_row[";
      for (int i = 0; i < col.lengthD; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesD[i] << "," << col.entriesD[i] / col.factor << ")";
      }
      out << "], Dl_row[";
      for (int i = 0; i < col.lengthDl; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowIndicesDl[i] << "," << col.entriesDl[i] / col.factor << ")";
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
         hash.combine(entriesB[i] / factor);
      }
      for (int i = 0; i < lengthBl; i++) {
         hash.combine(entriesBl[i] / factor);
      }
      for (int i = 0; i < lengthD; i++) {
         hash.combine(entriesD[i] / factor);
      }
      for (int i = 0; i < lengthDl; i++) {
         hash.combine(entriesDl[i] / factor);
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

      if (lengthB > 0 && memcmp(static_cast<const void*>(rowIndicesB), static_cast<const void*>(other.rowIndicesB), lengthB * sizeof(int)))
         return false;

      if (lengthBl > 0 && memcmp(static_cast<const void*>(rowIndicesBl), static_cast<const void*>(other.rowIndicesBl), lengthBl * sizeof(int)))
         return false;

      if (lengthD > 0 && memcmp(static_cast<const void*>(rowIndicesD), static_cast<const void*>(other.rowIndicesD), lengthD * sizeof(int)))
         return false;

      if (lengthDl > 0 && memcmp(static_cast<const void*>(rowIndicesDl), static_cast<const void*>(other.rowIndicesDl), lengthDl * sizeof(int)))
         return false;

      return true;
   }
};

struct linkingColData {
   const int id;
   int supportid;
   const double factor;
   const double cost_coeff;
   const int length;
   const int* rowindices;
   const double* entries;

   linkingColData(int id, double cost_coeff, int length, int* rowindices, double* entries)
       : id(id), supportid(id), factor(1.0), cost_coeff(cost_coeff), length(length),
         rowindices(rowindices), entries(entriesA) {}

   friend std::ostream& operator<<(std::ostream& out, const linkingColData& col) {
      out << "ID: " << col.id << ", offset_nB: " << col.offset_nB;
      out << ", factor: " << col.factor << ", objcoeff: " << col.cost_coeff / col.factor;
      out << ", rowA[";
      for (int i = 0; i < length; ++i) {
         if (i != 0)
            out << ", ";
         out << "(" << col.rowindices[i] << "," << col.entries[i] / col.factor << ")";
      }
      out << "]";
      return out;
   }

   size_t hash_value() const {
      HashUtils hash(length);
      for (int i = 0; i < length; i++) {
         hash.combine(rowindices[i]);
      }

      return hash.getHash();
   }

   size_t coeff_hash_value() const {
      HashUtils hash(length);

      for (int i = 0; i < length; i++)
         hash.combine(entries[i] / factor);
      }

      return hash.getHash();
   }

   /* the comparison operator is used to determine if two cols have the same row indices */
   bool operator==(linkingColData const& other) const {
      if (length != other.length)
         return false;

      return !(length > 0 && memcmp(static_cast<const void*>(rowindices), static_cast<const void*>(other.rowindices), length * sizeof(int));
   }
};

template<typename T>
struct supportHash {
   size_t operator()(const T& col) const { return col.hash_value(); }
};

template<typename T>
struct supportEqual {
   bool operator()(const T& col1, const T& col2) const { return (col1 == col2); }
};
} // namespace collib

class StochPresolverParallelColumns : public StochPresolverBase {
public:
   using col_hashtable = std::unordered_map<collib::colData, int, collib::supportHash<collib::colData>, collib::supportEqual<collib::colData>>;
   using linkingcol_hashtable = std::unordered_map<collib::linkingColData, int, collib::supportHash<collib::linkingColData>, collib::supportEqual<collib::linkingColData>>;

   StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverParallelColumns();

   /** The presolve routine assumes that all columns are in their respective blocks. We are only considering the B and D
    * matrices in this presolve routine, as we are not detecting parallel columns in the linking variables.
    * TODO: extend the presolve to consider the linking variables
    */
   PresolveStatus applyPresolving() override;

private:
   /** tolerance for comparing two double values in two different columns and for them being considered equal */
   const double limit_tol_compare_entries;
   int n_cols_removed{0};

   /* pointers to the copied matrix blocks. We only consider the B and D blocks, since the linking variables are not
    * considered at this stage.
    */
   std::unique_ptr<SparseStorageDynamic> Bmat{};
   std::unique_ptr<SparseStorageDynamic> Blmat{};
   std::unique_ptr<SparseStorageDynamic> Dmat{};
   std::unique_ptr<SparseStorageDynamic> Dlmat{};
   DenseVector<double>* gChild = nullptr;

   /* storing the transpose of the matrices to access the columns of the matrix */
   std::unique_ptr<SparseStorageDynamic> BmatTrans{};
   std::unique_ptr<SparseStorageDynamic> BlmatTrans{};
   std::unique_ptr<SparseStorageDynamic> DmatTrans{};
   std::unique_ptr<SparseStorageDynamic> DlmatTrans{};

   /* number of rows of the B block. */
   int mA{0};
   /* number of columns of the B/D block */
   int nA{0};

   /** setting the pointers to the matrices and objective for performing the presolve */
   void set_matrix_and_objective_pointers(int node);

   /** If it is no dummy child, sets pointers to the matrices:
    * For the matrix blocks B and D and their transposed matrices.
    * Sets the pointers to currNnzColChild.
    * Sets mA and nA correctly.
    */
   void set_matrix_pointers(int node);

   /** setting the pointers for the objective coefficients. */
   void set_objective_pointers(int node);

   /** Inserts all non-empty columns into the given unordered set.
    *
    *  Since we are interested in the columns, we are working with the transpose of the matrices. Also, we only consider
    *  the B, Bl, D and Dl matrices, since these correspond to the block and linking column matrices for the equality and
    *  inequality systems.
    *
    *  In this method, we still use 'row' in the variable names, since the matrices are processed as their transpose. As
    *  such, a row corresponds to a column in the original problem.
    */
   void insert_columns_into_hashtable(col_hashtable& cols, std::vector<collib::colData>& col_data, std::vector<int>& col_index,
         const SparseStorageDynamic* BblockTrans, const SparseStorageDynamic* BlblockTrans, const SparseStorageDynamic* DblockTrans,
         const SparseStorageDynamic* DlblockTrans, const DenseVector<int>* nnz_col_orig, const DenseVector<double>* grad);

   /** given a start index, determines the end index of the bucket.
    *  The bucket requires the support id and coefficient hash values to be the same.
    */
   size_t get_bucket_end(const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, size_t start);

   /** Per bucket in col_coefficients_hashtable, compare the containing columns and check if they are parallel.
    *  If so, consider the different possible cases. If a row can be removed, the action is applied
    *  to the original matrices (not the normalized copies).
    */
   void compare_columns_in_bucket(size_t start, size_t end, const std::vector<int>& col_index, const std::vector<collib::colData>& col_data,
         int& nRowElims, int node, bool& infeasible, bool& unbounded);

   /** Compare two columns if the normalized coefficients are the same, at the same columns indices. */
   bool check_columns_are_parallel(const collib::colData& col1, const collib::colData& col2) const;

   /** two columns are identified as parallel. One of the columns will be discarded. */
   bool two_parallel_columns(const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2);

   /** two columns are parallel in their constraints coefficients, but the objective coefficients have a different ratio.
    * In this case, one of the columns may be fixed based on the dual solutions
    */
   bool two_nearly_parallel_columns(const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2,
         bool& infeasible, bool& unbounded) const;

   /** given a pair of parallel columns, one of the columns is removed and the remaining is the aggregation of the two
    * columns. Column j is remove and column k becomes the aggregated column
    *
    * NOTE: this method can only be used when the objective coefficients are in the same ratio as the column coefficients.
    */
   void remove_redundant_parallel_column(const COL_INDEX& colj, const COL_INDEX& colk, const double factor);
};
