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
#include "custom_mpi_types.h"

#include <algorithm>
#include <functional>
#include <unordered_set>

namespace collib {
struct colData {
   const int id;
   int supportid;
   int offset_init;
   int offset_inter;
   double factor;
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

   colData(int id, int offset_init, int offset_inter, double factor, double cost_coeff, int lengthB, const int* const rowIndicesB,
         const double* const entriesB, const int lengthBl, const int* const rowIndicesBl, const double* const entriesBl, int lengthD,
         const int* const rowIndicesD, const double* const entriesD, const int lengthDl, const int* const rowIndicesDl, const double* const entriesDl)
       : id(id), supportid(id), offset_init(offset_init), offset_inter(offset_inter), factor(factor), cost_coeff(cost_coeff), lengthB(lengthB),
         rowIndicesB(rowIndicesB), entriesB(entriesB), lengthBl(lengthBl), rowIndicesBl(rowIndicesBl), entriesBl(entriesBl), lengthD(lengthD),
         rowIndicesD(rowIndicesD), entriesD(entriesD), lengthDl(lengthDl), rowIndicesDl(rowIndicesDl), entriesDl(entriesDl) {}

   colData(int id, int offset_init, int offset_inter, double factor, double cost_coeff, int lengthA, const int* const rowIndicesA,
         const double* const entriesA, const int lengthC, const int* const rowIndicesC, const double* const entriesC)
       : id(id), supportid(id), offset_init(offset_init), offset_inter(offset_inter), factor(factor), cost_coeff(cost_coeff), lengthB(lengthA),
         rowIndicesB(rowIndicesA), entriesB(entriesA), lengthBl(lengthC), rowIndicesBl(rowIndicesC), entriesBl(entriesC), lengthD(0),
         rowIndicesD(nullptr), entriesD(nullptr), lengthDl(0), rowIndicesDl(nullptr), entriesDl(nullptr) {}

   friend std::ostream& operator<<(std::ostream& out, const colData& col) {
      out << "ID: " << col.id << ", offset_init: " << col.offset_init << ", offset_inter: " << col.offset_inter;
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

   uint64_t hash_value() const {
      HashUtils hash(lengthB + lengthBl + lengthD + lengthDl);
      for (int i = 0; i < lengthB; i++) {
         hash.combine(rowIndicesB[i] + offset_init);
      }
      for (int i = 0; i < lengthBl; i++) {
         hash.combine(rowIndicesBl[i] + offset_init + offset_inter);
      }
      for (int i = 0; i < lengthD; i++) {
         hash.combine(rowIndicesD[i] + offset_init + 2 * offset_inter);
      }
      for (int i = 0; i < lengthDl; i++) {
         hash.combine(rowIndicesDl[i] + offset_init + 3 * offset_inter);
      }

      return hash.getHash();
   }

   uint64_t coeff_hash_value() const {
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
   uint64_t operator()(const T& col) const { return col.hash_value(); }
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
   ~StochPresolverParallelColumns() = default;

   /** Return a short name for the presolver. Name should not be more than 15 characters for the statistics table. */
   std::string name() const override { return "ParallelColumns"; }

protected:
   /** The presolve routine assumes that all columns are in their respective blocks. This methods first identifies parallel block
    * columns to remove, then the parallel linking columns are detected.
    */
   void run(bool& is_infeasible, bool& is_unbounded) override;

private:
   /** tolerance for comparing two double values in two different columns and for them being considered equal */
   const double limit_tol_compare_entries;

   /* pointers to the copied matrix blocks. We only consider the B and D blocks, since the linking variables are not
    * considered at this stage.
    */
   SparseStorageDynamic* Amat = nullptr;
   SparseStorageDynamic* Bmat = nullptr;
   SparseStorageDynamic* Blmat = nullptr;
   SparseStorageDynamic* Cmat = nullptr;
   SparseStorageDynamic* Dmat = nullptr;
   SparseStorageDynamic* Dlmat = nullptr;
   DenseVector<double>* objective_gradient = nullptr;

   /* storing the transpose of the matrices to access the columns of the matrix */
   SparseStorageDynamic* AmatTrans = nullptr;
   SparseStorageDynamic* BmatTrans = nullptr;
   SparseStorageDynamic* BlmatTrans = nullptr;
   SparseStorageDynamic* CmatTrans = nullptr;
   SparseStorageDynamic* DmatTrans = nullptr;
   SparseStorageDynamic* DlmatTrans = nullptr;

   /* number of rows of the B block. */
   int mA{0};
   /* number of columns of the B/D block */
   int nA{0};

   /* investigating the block and linking row matrices for parallel columns. These are the (B, Bl) and (D, Dl) matrix pairs.
    *
    * The linking columns are not considered in this method, since they are processed separately.
    */
   void preprocess_parallel_block_columns(bool& infeasible, bool& unbounded);

   /** Investigates the linking columns to identify those that are parallel. This process has the following steps:
    *  1. for each block, store the column coefficients and row indices. This will just store the block level data. The
    *  scaling factors are initially set to 1.0 and the row offsets are collected separately. We require row offsets so
    *  that the row indices per block are correct when considering the full linking column
    *  2. A global support hash is computed by performing an XOR on the support hash for all block support hashes. An XOR
    *  reduction is performed to synchronise the global hash across all processes. The global support hash is used to
    *  identify columns that have the same support. These columns are then checked whether their coefficients are parallel.
    *  3. identify the globally parallel columns by checking whether the columns with the same support are parallel within
    *  each block. The check stores a flag to indicate if a column is parallel in a block. If it is not parallel in at
    *  least one block, then the column is marked as not parallel. A logical AND reduction is performed to synchronise the
    *  parallel column pairs across all processes.
    *  4. Given the pairs of columns identified as globally parallel, remove them from the problem.
    *
    *  NOTE: the column data, factors and offsets are stored by node. The indices are different to the normal use in PIPS.
    *  Indices {0, ..., nChildren - 1} identify the blocks A_0 (C_0), A_1 (C_1), ... A_(nChildren - 1) (C_(nChildren - 1)). Then the indices nChildren
    * and nChildren + 1 correspond to blocks B_0 and BL_0 respectively. The indices are used in this way because we collect the column data, factors
    * and offsets from blocks B_0 and BL_0 after collecting all children blocks. Also, for the correctness of the algorithm, it doesn't matter which
    * order the data is collected, because it is only necessary to ensure a column is locally parallel in all block to identify the column as globally
    * parallel.
    *
    *  NOTE: there are synchronisation points in this method, collect_linking_columns_data_and_offset and
    *  identify_identical_support_columns. This is for the factors, offsets and column_pair_parallel_flags.
    */
   void preprocess_parallel_linking_columns(bool& infeasible, bool& unbounded);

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

   /** for a given node, stores the local linking column data, the first coefficient for the block for the normalisation
    * factor and the number of rows in each block for the index offsets.
    */
   void get_linking_columns_data_and_node_offset(std::vector<collib::colData>& col_data, std::vector<MpiIntDouble>& factors, int& offset_A,
         int& offset_C, const SparseStorageDynamic* a_matTrans, const SparseStorageDynamic* c_matTrans, const DenseVector<int>* nnz_col_orig,
         const DenseVector<double>* grad, const int node, const int num_matrices);

   /** stores the data, first coefficient and offset for each column per block. The A and C blocks are treated separately,
    * since an offset of the full A blocks must be applied to the C indices.
    */
   void collect_linking_columns_data_and_offset(
         std::vector<std::vector<collib::colData>>& col_data, std::vector<MpiIntDouble>& factors, std::vector<int>& offsets, int num_matrices);

   /** computes the column support hashes for the local node and stores them in a vector. */
   void compute_local_column_hashes_node(
         std::vector<collib::colData>& col_data, std::vector<uint64_t>& col_hashes, const int& offset_A, const int& offset_C);

   /** collects the column support hashes from each node, then performs a reduction to compute a global support hash from all nodes. The global hashes
    * are then compared to identify the columns with the same support
    */
   void identify_identical_support_columns(std::vector<std::vector<collib::colData>>& col_data, std::vector<int>& col_index,
         std::vector<int>& support_id, const std::vector<int>& offsets, const int& num_matrices);

   /** finds all start and end for the buckets of linking columns with the same support hashes. The total number of
    * possible parallel column pairs is stored in total_pairs
    */
   void get_linking_column_buckets(
         const std::vector<int>& col_index, const std::vector<int>& support_id, std::vector<std::pair<size_t, size_t>>& buckets, int& total_pairs);

   /** finds the pair of columns that are parallel in all blocks. A pair of linking columns is globally parallel if the
    * columns are local parallel in all blocks.
    */
   void find_globally_parallel_linking_columns(std::vector<std::vector<collib::colData>>& col_data, const std::vector<int>& col_index,
         const std::vector<MpiIntDouble>& factors, const std::vector<std::pair<size_t, size_t>>& buckets,
         std::vector<unsigned int>& column_pair_parallel_flags);

   /** performs a presolve reduction on the pairs of columns that are marked as globally parallel. This will either be a
    * parallel or nearly parallel column reduction. No further checking of whether the columns are parallel is performed.
    */
   void perform_globally_parallel_linking_columns_reduction(const std::vector<std::vector<collib::colData>>& col_data,
         const std::vector<int>& col_index, const std::vector<std::pair<size_t, size_t>>& buckets,
         const std::vector<unsigned int>& column_pair_parallel_flags, bool& infeasible, bool& unbounded);

   /** given a start index, determines the end index of the bucket.
    *  The bucket requires the support id and coefficient hash values to be the same.
    */
   size_t get_bucket_end(const std::vector<int>& col_index, const std::vector<collib::colData>& col_data, size_t start);
   size_t get_bucket_end(const std::vector<int>& col_index, const std::vector<int>& support_id, size_t start);

   /** Per bucket in col_coefficients_hashtable, compare the containing columns and check if they are parallel.
    *  If so, consider the different possible cases. If a column can be removed, the action is applied
    *  to the original matrices (not the copies).
    *  The column_pair_parallel_flags array is passed in to store the pairs that could potentially be removed. When the column_pair_parallel_flags
    * array is not NULL, then only a check is performed, and no actual removal takes place. The column_pair_parallel_flags array has a length of
    *  col_data.size().
    */
   void compare_columns_in_bucket(size_t start, size_t end, const std::vector<int>& col_index, const std::vector<collib::colData>& col_data,
         std::vector<unsigned int>* column_pair_parallel_flags, int node, bool& infeasible, bool& unbounded, int& pairs_idx);

   /** Compare two columns if the normalized coefficients are the same, at the same columns indices. */
   bool check_columns_are_parallel(const collib::colData& col1, const collib::colData& col2) const;

   /** two columns are identified as parallel. One of the columns will be discarded. */
   bool two_parallel_columns(
         const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2, const int& node);

   /** two columns are parallel in their constraints coefficients, but the objective coefficients have a different ratio.
    * In this case, one of the columns may be fixed based on the dual solutions. If the check_only flag is set to True,
    * the removal check is done but no column removal is performed.
    */
   bool two_nearly_parallel_columns(const COL_INDEX& col1, const COL_INDEX& col2, const collib::colData& col_data1, const collib::colData& col_data2,
         const int& node, bool& infeasible, bool& unbounded, const bool check_only = false) const;

   /** given a pair of parallel columns, one of the columns is removed and the remaining is the aggregation of the two
    * columns. Column j is remove and column k becomes the aggregated column
    *
    * NOTE: this method can only be used when the objective coefficients are in the same ratio as the column coefficients.
    */
   void remove_redundant_parallel_column(const COL_INDEX& colj, const COL_INDEX& colk, const double factor, const int& node);
};
