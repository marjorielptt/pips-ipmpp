#ifndef DISTRIBUTEDQP_H
#define DISTRIBUTEDQP_H

#include "Problem.hpp"
#include "DistributedResiduals.hpp"
#include "DistributedVariables.h"
#include "DistributedSymmetricMatrix.h"
#include "SparseSymmetricMatrix.h"
#include "DistributedMatrix.h"
#include "DistributedVector.h"
#include "PIPSIPMppOptions.h"
#include "DistributedTreeCallbacks.h"
#include "pipschecks.h"

#include <vector>
#include <memory>

class DistributedTree;

class DistributedProblem : public Problem {
protected:
   DistributedProblem() = default;

public:
   /** constructor that sets up pointers to the data objects that are passed as arguments */
   DistributedProblem(const DistributedTree* stochNode, std::shared_ptr<Vector<double>> c, std::shared_ptr<SymmetricMatrix> Q,
         double objective_constant, std::shared_ptr<Vector<double>> xlow, std::shared_ptr<Vector<double>> ixlow, std::shared_ptr<Vector<double>> xupp,
         std::shared_ptr<Vector<double>> ixupp, std::shared_ptr<GeneralMatrix> A, std::shared_ptr<Vector<double>> bA,
         std::shared_ptr<GeneralMatrix> C, std::shared_ptr<Vector<double>> clow, std::shared_ptr<Vector<double>> iclow,
         std::shared_ptr<Vector<double>> cupp, std::shared_ptr<Vector<double>> icupp, bool add_children = true, bool is_hierarchy_root = false,
         bool is_hierarchy_inner_root = false, bool is_hierarchy_inner_leaf = false);

   std::vector<DistributedProblem*> children;

   void add_child(DistributedProblem* child);

   const DistributedTree* stochNode{};

   [[nodiscard]] Permutation getLinkVarsPermInv() const;

   [[nodiscard]] Permutation getLinkConsEqPermInv() const;

   [[nodiscard]] Permutation getLinkConsIneqPermInv() const;

public:
   [[nodiscard]] int getLocalnx() const;

   [[nodiscard]] int getLocalmy() const;

   [[nodiscard]] int getLocalmyl() const;

   [[nodiscard]] int getLocalmz() const;

   [[nodiscard]] int getLocalmzl() const;

   void getLocalSizes(int& nx, int& my, int& mz, int& myl, int& mzl) const;

   void getLocalNnz(int& nnzQ, int& nnzB, int& nnzD) const;

   [[nodiscard]] int getN0LinkVars() const { return n_0link_vars; }

   /** Returns the number of non-zeros allocated in the distributed Schur complement for the two-link blocks specified by blocks_start,..,blocks_end.
    * If blocks_start == 0 and blocks_end == n_blocks, return the total allocated non-zero count of the (non-distributed) Schur complement. */
   int get_schur_complement_max_nnz(int blocks_start, int blocks_end, bool eliminate_c, const SparseSymmetricMatrix* CTDC) const;

   [[nodiscard]] bool exploitingLinkStructure() const { return use_2link_structure; };

   /** Method for sparse Schur complement creation. Creates the upper symbolic pattern of the distributed Schur complement. Either, we create the
    * augmented Schur complement with C0 eliminated
    *
    *   [ x      - C0T Om0^-1 C00    A0T   x    x   ]
    *   [ 0  Q00 - C00T Om0^-1 C00T  A00T F00T G00T ]
    *   [ 0            0              0    0    0   ]
    *   [ 0            0              0    x    x   ]
    *   [ 0            0              0    0    x   ]
    *
    * or we create the non-augmented version
    *
    *   [ x   0   A0T  C0T   x    x   ]
    *   [ 0  Q00  A00T C00T F00T G00T ]
    *   [ 0   0    0    0    0    0   ]
    *   [ 0   0    0   Om0   0    0   ]
    *   [ 0   0    0    0    x    x   ]
    *   [ 0   0    0    0    0    x   ]
    *
    * for eliminate_c == false; Creates the Schur complement for two link blocks in [blocks_start,..,blocks_end). If blocks_start == 0 and
    * blocks_end == n_children, creates full Schur complement.
    *
    * @note if eliminate_c == false, CTDC is ignored.
    */
   std::unique_ptr<SparseSymmetricMatrix> create_sparse_upper_schur_complement(
         int blocks_start, int blocks_end, bool eliminate_c, const SparseSymmetricMatrix* CTDC) const;

public:
   const SparseSymmetricMatrix& getLocalQ() const;

   const SparseMatrix& getLocalCrossHessian() const;

   const SparseMatrix& getLocalA() const;

   const SparseMatrix& getLocalB() const;

   const SparseMatrix& getLocalF() const;

   const SparseMatrix& getLocalC() const;

   const SparseMatrix& getLocalD() const;

   const SparseMatrix& getLocalG() const;

   const StripMatrix& getLocalGBorder() const;

   const StripMatrix& getLocalFBorder() const;

   void printLinkVarsStats();

   void printLinkConsStats();

   /** Detect structure in the Schur complement. This will determine whether or not the Schur complement can be treated as a dense or sparse matrix.
    *
    * Detects zero link variables, e.g., variables that only appear in B/D_0 and B/Dl_0 and two links, e.g.,
    * linking rows that are non-zero in Bl_i, Bl_i+1 and Bl_0 (or Dl) for exactly one i.
    *
    * Zero link variables will always be permuted to the back of the linking variable block. These appear sparse in the global Schur complement. If we
    * find sufficient 2-link structure, the Schur complement is assembled as a sparse matrix. */
   void activate_link_structure_exploitation();

   DistributedResiduals* getResidsUnperm(const Residuals& resids, const Problem& unpermData) const;

   DistributedVariables* getVarsUnperm(const Variables& vars, const Problem& unpermData) const;

   bool isRootNodeInSync() const;

protected:
   /** Initializes n_blocks_per_link_var. Counts for each linking variable the amount of blocks it appears in and stores this in
    * n_blocks_per_link_var[i]. */
   void detect_zero_link_structure();

   /** Detect the two link row structure of the problem. Initializes link_start_block_id_A/C, n_blocks_per_link_row_A/C, and
    * link_start_block_lengths_A/C. */
   void detect_two_link_structure();

   /** Removes all variables that appear in two links from the zero linking variables. Needed for the hierarchical approach only.
    * In the hierarchical approach, two-link vectors can be permuted 'into' the problem destroying the 0link structure in the outer sparse Schur
    * complement.
    */
   void remove_0link_vars_from_2links();

   static Permutation get_child_link_cons_first_own_link_cons_last_permutation(
         const std::vector<unsigned int>& map_block_subtree, const std::vector<int>& link_start_block_id, int n_links_after_split);

   void addChildrenForSplit();

   void splitData();

   void reorderLinkingConstraintsAccordingToSplit();

   void splitDataAndAddAsChildLayer();

   DistributedProblem* shaveBorderFromDataAndCreateNewTop(const DistributedTree& tree);

public:
   DistributedProblem* shaveDenseBorder(const DistributedTree& tree);

   void splitDataAccordingToTree();

   void recomputeSize();

   void splitStringMatricesAccordingToSubtreeStructure();

   int getNGlobalVars() const { return n_global_linking_vars; };

   int getNGlobalEQConss() const { return n_global_eq_linking_conss; };

   int getNGlobalINEQConss() const { return n_global_ineq_linking_conss; };

   void write_to_streamDense(std::ostream& out) const override;

   /** Deep clone the given problem and return an exact copy of it. */
   std::unique_ptr<Problem> clone_full() const override { return clone_full(false); }

   /** Deep clone the given problem and return an exact copy of it. For matrices with underlying SparesStorage (the lowest level spares matrix storage
    * in PIPS), if 'switch_to_dynamic_storage' is set, return a (deep) copy that uses SparseStorageDynamic instead. For dense underlying storages,
    * `switch_to_dynamic_storage` has no effect. */
   std::unique_ptr<DistributedProblem> clone_full(bool switchToDynamicStorage = false) const;

   double evaluate_objective(const Variables& variables) const override;

   void cleanUpPresolvedData(
         const DistributedVector<int>& rowNnzVecA, const DistributedVector<int>& rowNnzVecC, const DistributedVector<int>& colNnzVec);

   /** Return is_schur_complement_row_local: for each Schur complement row, whether this row is associated with local two links */
   const std::vector<bool>& getSCrowMarkerLocal() const;

   /** Return isScRowMyLocal: for each Schur complement row, whether this row is a two link row starting at this process. */
   const std::vector<bool>& getSCrowMarkerMyLocal() const;

   // number of sparse 2-link equality rows
   int n_2link_rows_eq() const;

   // number of sparse 2-link inequality rows
   int n_2link_rows_ineq() const;

   /** Return start and end row positions of the local equality linking and inequality linking part associated with blocks_start and blocks_end, e.g.,
    * return the SC-global start and end positions of the local linking structures. If start_only == false, actually return the start position of the
    * blocks_start-1'th diagonal block. */
   template <bool start_only>
   std::tuple<int, int, int, int> get_schur_complement_start_end_rows_of_local_two_links(int blocks_start, int blocks_end, bool eliminate_c) const;

   bool isHierarchySparseTopLayerOnlyTwolinks() const {
      return (pipsipmpp_options::get_bool_parameter("HIERARCHICAL")) && (pipsipmpp_options::get_int_parameter("HIERARCHICAL_APPROACH_N_LAYERS") > 1);
   };

   bool isHierarchyRoot() const { return is_hierarchy_root; };

   bool isHierarchyInnerRoot() const { return is_hierarchy_inner_root; };

   bool isHierarchyInnerLeaf() const { return is_hierarchy_inner_leaf; };

   bool hasRAC() const { return has_RAC; };

   ~DistributedProblem() override;

protected:
   void createChildren();

   void destroyChildren();

private:
   /** Get a permutation vector for the linking variables that permutes all zero link variables to the back of the linking variable block. All other
    * linking variables are classified as global linking variables and will be moved into the dense layer of the hierarchical approach. Permutes
    * link_vars_n_blocks on exit. */
   static Permutation get_0link_vars_last_globals_first_permutation(std::vector<int>& link_vars_n_blocks, int& n_globals);

   /** Get a permutation vector ordering all consecutive two block linking rows first, and all other linking constraints last. The two links are
    * ordered in ascending blockwise order starting with all two links linking block Bl_1 and Bl_2, and ending with all two-links linking Bl_n-1 and
    * Bl_n. Permutes link_start_block_id and n_blocks_per_row on exit. */
   static Permutation get_ascending_2links_first_globals_last_permutation(
         std::vector<int>& link_start_block_id, std::vector<int>& n_blocks_per_row, size_t nBlocks, int& n_globals);

   /** For the given range of child nodes, return the numer of 2-links associated with these children. If start_only == true, return only the number
    * of two links that start in the specified blocks. We have previously sorted all linking rows like
    *
    *         [Bl_1   to Bl_2] n_1
    * B/D_l : [Bl_2   to Bl_3] n_2
    *         [Bl_3   to Bl_4] n_3
    *                 ...       .
    *         [Bl_n-1 to Bl_n] n_n-1
    *         [ global links ]
    *
    * For blocks_start = 3 and blocks_end = 5, this returns n_2 + n_3 + n_4 + n_5 (as n_2 is the number of two links from Bl_2 to Bl_3).
    */
   template <bool start_only>
   static int get_n_two_links(const std::vector<int>& link_start_block_lengths, int blocks_start, int blocks_end);

   /** Return the number of all two links. */
   // TODO: this should be removed
   static int get_n_two_links(const std::vector<int>& link_start_block_lengths) {
      return get_n_two_links<true>(link_start_block_lengths, 0, (int)(link_start_block_lengths.size()));
   }

   /** Return the number of non-zeros required for accommodating the linking block structure of the given block range. This includes the diagonal
    * block of the block before the blocksStart.
    *
    *    [ 0  0                             0 ]
    *    [ 0  .  .                          0 ]
    *    [    .  .  0                       0 ]
    *    [       .  x  x                    0 ]
    *    [          o  x  x                 x ]  <- i
    *    [             o  x  x              x ]
    *    [                o  x  0           x ]  <- j
    *    [                   0  0  0        0 ]
    *    [                      0  0  .     0 ]
    *    [                         .  .  .  0 ]
    *    [                            .  .  0 ]
    *    [ 0  0  0  0  o  o  o  0  0  0  0  x ]
    *                  ^     ^
    *                  i     j
    * (x are dense blocks, o are dense blocks in the full system that are not part of the upper triangular half)
    *
    * We allocate block (i-1, i-1) for reduction with the previous process and block (j, j+1) is reduced to the next process.
    */
   int get_nonzeros_in_linking_part(int n_rows, const std::vector<int>& link_start_block_lengths, int blocks_start, int blocks_end) const;

   /** Return the number of non-zeros required for accommodating the mixed linking block structure of the given block range. This includes the
    * diagonal block of the block before the blocksStart. Similar to get_nonzeros_in_linking_part but uses two arrays for the block length
    * computation. Also, appends the full block structure as the mixed part lies fully within the upper triangular part of the Schur complement.
    *
    *    [ 0  0                             0 ] l1
    *    [ 0  .  .                          0 ] l2
    *    [    .  .  0                       0 ] .
    *    [       .  x  x                    0 ] .
    *    [          x  x  x                 x ] li    <- i
    *    [             x  x  x              x ] .
    *    [                x  x  0           x ] lj    <- j
    *    [                   0  0  0        0 ] lj+1
    *    [                      0  0  .     0 ] .
    *    [                         .  .  .  0 ] .
    *    [                            .  .  0 ] .
    *    [ 0  0  0  0  x  x  x  0  0  0  0  x ] ln
    *      r1 r2 ..   ri .. rj rj+1   ..    rn
    *                  ^     ^
    *                  i     j
    * (x are dense blocks)
    *
    * We allocate block (i-1, i-1) for reduction with the previous process and block (j, j+1) is reduced to the next process.
    */
   int get_nonzeros_in_mixed_linking_part(int n_rows, int n_cols, const std::vector<int>& link_start_block_length_Left,
         const std::vector<int>& link_start_block_length_Right, int blocks_start, int blocks_end) const;

   /** Returns the sum of link_start_block_lengths. */
   static int n_2link_rows(const std::vector<int>& link_start_block_lengths);

   /** Return vector link_start_block_lengths.
    * For each block 0,..,n_blocks-1, link_start_block_lengths[iBlock] contains the number of 2links in link_start_block_id that start in iBlock. */
   static std::vector<int> get_2link_lengths_vec(const std::vector<int>& link_start_block_id, const size_t n_blocks);

public:
   const std::vector<int>& get_two_link_start_block_A() { return link_start_block_lengths_A; }

   const std::vector<int>& get_two_link_start_block_C() { return link_start_block_lengths_C; }

   /** Write out the given distributed problem in .lp format. */
   void write_lp_format(const std::string& out_file_name) const;

private:
   /** Initializes is_schur_complement_row_local and is_schur_complement_row_my_local.
    *
    * The vector is_schur_complement_row_local contains for each Schur complement row/column (the Schur complement is symmetric), whether the row is
    * associated with a two-link row.
    *
    * The vector is_schur_complement_row_my_local contains, for each two-link row, whether the respecitve two-link is local/associated to/with this
    * process, e.g., whether it starts in [blocksStart, blocksEnd). This is only relevant for the distributed Schur complement. If we don't compute a
    * distributed Schur complement, blocksStart = 0 and blocksEnd = nBlocks and is_schur_complement_row_local == is_schur_complement_row_my_local.
    */
   void init_dist_marker(int blocksStart, int blocksEnd, bool eliminate_c) const;

   /** Permute all arrays associated with two link detection according to perm_A and perm_C */
   void permuteLinkStructureDetection(const Permutation& perm_A, const Permutation& perm_C);

   /** Permute the linking variable part of the whole problem. */
   void permuteLinkingVars(const Permutation& perm);

   /** Permute the linking variable part of the whole problem. */
   void permuteLinkingCons(const Permutation& permA, const Permutation& permC);

   /** Write the objective vector to ostream out. */
   void write_lp_objective(std::ostream& out) const;
   /** Write LP bounds section to out. */
   void write_lp_bounds(std::ostream& out) const;

   /* trimming everything that is not a 2 link and everything that is not a 0vec at the moment - makes border computations sparser */
   constexpr static bool shave_nonlocal_2links{true};

   /* a two link must be in two blocks directly after one another */
   const bool is_hierarchy_root{false};
   bool is_hierarchy_inner_root{false};
   bool is_hierarchy_inner_leaf{false};
   /* only for leafs: indicate whether A_mat belongs to the child (true) or is part of the border (false) */
   bool has_RAC{true};

   /** Before running PIPS, we print the amount of n-links in the problem. This is done up to n = n_link_stats. */
   constexpr static int n_link_stats{6};
   /** Required ratio of two-links + 0link variables to total linking rows and variables in order to enable sparse Schur complement computations. This
    * can be overridden by SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS. */
   constexpr static double min_structured_linking_rows_and_vars_ratio{0.5};

   bool use_2link_structure{false};

   int n_global_linking_vars{-1};
   int n_global_eq_linking_conss{-1};
   int n_global_ineq_linking_conss{-1};

   /* Number of zero linking variables, so variables for which n_blocks_per_link_var[i] == 0. */
   int n_0link_vars{0};

   /* Number of non-empty A/C_i blocks for each linking column. Does not include B/D_0 or B/Dl_0. */
   std::vector<int> n_blocks_per_link_var;

   /* For each two block linking row which block B/Dl_i the two-link starts in; -1 for non-two links. */
   std::vector<int> link_start_block_id_A;
   std::vector<int> link_start_block_id_C;

   /* For each linking row the number of B/Dl_i blocks it appears in. */
   std::vector<int> n_blocks_per_link_row_A;
   std::vector<int> n_blocks_per_link_row_C;

   /* For each block B/Dl_i, how many consecutive two-links start in block i. After sparsity detection, these two links get moved  */
   std::vector<int> link_start_block_lengths_A;
   std::vector<int> link_start_block_lengths_C;

   /* Permutation applied to the linking variables to exploit sparsity of zero link variables in the Schur complement. */
   Permutation linking_variables_permutation;

   /* Permutation applied to the linking rows to exploit sparsity of the two link structure. */
   Permutation linking_constraints_permutation_A;
   Permutation linking_constraint_permutation_C;

   /* get initialized lazily */

   /* For each Schur complement row, whether this row is associated with local two links. */
   mutable std::vector<bool> is_schur_complement_row_local;
   /* For each Schur complement row, whether this row is a two link row starting at this process. */
   mutable std::vector<bool> is_schur_complement_row_my_local;
};

#endif
