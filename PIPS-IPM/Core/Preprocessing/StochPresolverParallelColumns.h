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

   colData(int id, double factor, double cost_coeff, int lengthA, const int* const rowIndicesA, const double* const entriesA, const int lengthC,
         const int* const rowIndicesC, const double* const entriesC)
       : id(id), supportid(id), offset_nB(0), factor(factor), cost_coeff(cost_coeff), lengthB(lengthA), rowIndicesB(rowIndicesA), entriesB(entriesA),
         lengthBl(lengthC), rowIndicesBl(rowIndicesC), entriesBl(entriesC), lengthD(0), rowIndicesD(nullptr), entriesD(nullptr), lengthDl(0),
         rowIndicesDl(nullptr), entriesDl(nullptr) {}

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

template <typename T>
struct supportHash {
   size_t operator()(const T& col) const { return col.hash_value(); }
};

template <typename T>
struct supportEqual {
   bool operator()(const T& col1, const T& col2) const { return (col1 == col2); }
};
} // namespace collib

class StochPresolverParallelColumns : public StochPresolverBase {
public:
   using col_hashtable = std::unordered_map<collib::colData, int, collib::supportHash<collib::colData>, collib::supportEqual<collib::colData>>;

   StochPresolverParallelColumns(PresolveData& presolve_data, const DistributedProblem& origProb);

   ~StochPresolverParallelColumns();

   /** The presolve routine assumes that all columns are in their respective blocks. This methods first identifies parallel block
    * columns to remove, then the parallel linking columns are detected.
    */
   PresolveStatus applyPresolving() override;

private:
   /** tolerance for comparing two double values in two different columns and for them being considered equal */
   const double limit_tol_compare_entries;
   int n_cols_removed{0};

   /* pointers to the copied matrix blocks. We only consider the B and D blocks, since the linking variables are not
    * considered at this stage.
    */
   std::unique_ptr<SparseStorageDynamic> Amat{};
   std::unique_ptr<SparseStorageDynamic> Bmat{};
   std::unique_ptr<SparseStorageDynamic> Blmat{};
   std::unique_ptr<SparseStorageDynamic> Cmat{};
   std::unique_ptr<SparseStorageDynamic> Dmat{};
   std::unique_ptr<SparseStorageDynamic> Dlmat{};
   DenseVector<double>* objective_gradient = nullptr;

   /* storing the transpose of the matrices to access the columns of the matrix */
   std::unique_ptr<SparseStorageDynamic> AmatTrans{};
   std::unique_ptr<SparseStorageDynamic> BmatTrans{};
   std::unique_ptr<SparseStorageDynamic> BlmatTrans{};
   std::unique_ptr<SparseStorageDynamic> CmatTrans{};
   std::unique_ptr<SparseStorageDynamic> DmatTrans{};
   std::unique_ptr<SparseStorageDynamic> DlmatTrans{};

   /* number of rows of the B block. */
   int mA{0};
   /* number of columns of the B/D block */
   int nA{0};

   /* investigating the block and linking row matrices for parallel columns. These are the (B, Bl) and (D, Dl) matrix pairs.
    *
    * The linking columns are not considered in this method, since they are processed separately.
    */
   void preprocess_parallel_block_columns(int& n_removed_run, bool& infeasible, bool& unbounded);

   /** Investigates the linking columns to identify those that are parallel. This is performed in 4 steps to reduce the
    * number of synchronisation points that are required. These steps are:
    * 1. store the length of each column per block in one contiguous array for the A and C blocks. Also store the number of
    * rows (called the offset) per block for the A and C blocks. The lengths are used to compute the start indices for the
    * indices and coefficients for the linking columns in each block.
    * 2. storing the row indices and coefficients for the linking columns in one contiguous array for the A and C blocks.
    * 3. using the stored column data, the linking columns are inserted into a hashtable to identify columns with the same
    * support.
    * 4. the columns with the same support are then compared to determine if they are actually parallel.
    */
   void preprocess_parallel_linking_columns(int& n_removed_run, bool& infeasible, bool& unbounded);

   /** setting the pointers to the matrices and objective for performing the presolve. The matrix pointers are copied
    * because it is possible that they can become unordered.
    * TODO: investigate whether it is possible to not copy and just use the existing pointers
    */
   void set_matrix_and_objective_pointers(int node);

   /** If it is no dummy child, sets pointers to the matrices:
    * For the matrix blocks B and D and their transposed matrices.
    * The linking blocks are also collected. In block -1, then linking block is stored in Amat and Cmat, instead of Bmat and
    * Dmat. For all other nodes, the linking block is stored as expected.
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

   /** for a given node, stores the number of non-zeros (length) of the column for both the A and C blocks. Also, the
    * number of rows (columns in the transposed case) for the A and C blocks in that node.
    */
   void get_linking_columns_node_length_and_offset(std::vector<int>& length_A, std::vector<int>& length_C, std::vector<int>& offset_A,
         std::vector<int>& offset_C, int& total_offset_A, const SparseStorageDynamic* a_matTrans, const SparseStorageDynamic* c_matTrans,
         const DenseVector<int>* nnz_col_orig, const int node, const int num_matrices);

   /** stores the length and offset for each column per block. This function iterates over all nodes and then all linking
    * variables to determine the length of the linking column in that block. The A and C blocks are treated separately,
    * since an offset of the full A blocks must be applied to the C indices.
    */
   void store_column_length_and_offset(std::vector<int>& length_A, std::vector<int>& length_C, std::vector<int>& offset_A, std::vector<int>& offset_C,
         int& total_offset_A, int num_matrices);

   /** stores the data for the linking columns for a given node into a vector. The data stored are the row indices and
    * coefficients for the columns.
    */
   void get_linking_columns_data_node(std::vector<int>& idx_A, std::vector<int>& idx_C, std::vector<double>& vals_A, std::vector<double>& vals_C,
         const SparseStorageDynamic* a_matTrans, const SparseStorageDynamic* c_matTrans, const std::vector<int>& length_A,
         const std::vector<int>& length_C, const std::vector<int>& start_A, const std::vector<int>& start_C, const std::vector<int>& offset_A,
         const std::vector<int>& offset_C, const int node, const int num_matrices);

   /** Stores the data (row indices and coefficients) for the linking columns in contiguous vectors for the A and C blocks.
    * These arrays provide the full column data across all blocks.
    */
   void store_linking_columns_data(std::vector<int>& idx_A, std::vector<int>& idx_C, std::vector<double>& vals_A, std::vector<double>& vals_C,
         const std::vector<int>& length_A, const std::vector<int>& length_C, const std::vector<int>& start_A, const std::vector<int>& start_C,
         const std::vector<int>& offset_A, const std::vector<int>& offset_C, const int num_matrices);

   /** Collects all of the non-empty linking columns and inserts them into a hashtable.
    *
    *  The column data must be previously collected from the nodes. The data is stored in a contiguous array, the non-zeros
    *  for a column are stored node-wise. For example, the column indices are stored as:
    *     [c1n1i1, c1n1i2, ..., c1n2i1, c1n2i2, ..., c2n1i1, c2n1i2, ... ]
    *  where c1n1i1 corresponds to index (i) 1 of column (c) 1 on node (n) 1. The node -1 indices are stored as the last
    *  entries for each column. Since there are nChildren, the indices are stored as nChildren + 1 (Bmat and Dmat) and
    *  nChildren + 2 (Blmat and Dlmat).
    *  The column coefficients are stored in the same way.
    *
    *  The factor for normalising the columns is taken from the first entry of the row. In the above example this would be
    *  r1n1v1.
    */
   void insert_linking_columns_into_hashtable(col_hashtable cols, std::vector<collib::colData>& col_data, std::vector<int>& col_index,
         const std::vector<int>& idx_A, const std::vector<int>& idx_C, const std::vector<double>& vals_A, const std::vector<double>& vals_C,
         const std::vector<int>& start_A, const std::vector<int>& start_C, const DenseVector<int>* nnz_col_orig, const DenseVector<double>* grad,
         const int num_matrices);

   /** Collects all of the non-empty linking columns and stores them in a vector.
    *
    *  Since we are interested in the columns, we are working with the transpose of the matrices. In this method, we only
    *  consider the A and C matrices (only for nodes >= 0). The Bl and Dl matrices do not contain linking columns.
    *
    *  In this method, we still use 'row' in the variable names, since the matrices are processed as their transpose. As
    *  such, a row corresponds to a column in the original problem.
    */
   void collect_linking_columns(std::vector<collib::colData>& col_data, const SparseStorageDynamic* a_matTrans,
         const SparseStorageDynamic* c_matTrans, const DenseVector<int>* nnz_col_orig, const DenseVector<double>* grad);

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
   bool two_parallel_columns(
         const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2, const int& node);

   /** two columns are parallel in their constraints coefficients, but the objective coefficients have a different ratio.
    * In this case, one of the columns may be fixed based on the dual solutions
    */
   bool two_nearly_parallel_columns(const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2,
         const int& node, bool& infeasible, bool& unbounded) const;

   /** given a pair of parallel columns, one of the columns is removed and the remaining is the aggregation of the two
    * columns. Column j is remove and column k becomes the aggregated column
    *
    * NOTE: this method can only be used when the objective coefficients are in the same ratio as the column coefficients.
    */
   void remove_redundant_parallel_column(const COL_INDEX& colj, const COL_INDEX& colk, const double factor, const int& node);
};
