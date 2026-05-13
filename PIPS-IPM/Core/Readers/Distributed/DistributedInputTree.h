/**
 * @file DistributedInputTree.h
 * @brief Defines the DistributedInputTree and DistributedInputNode classes for representing
 *        the problem structure in PIPS-IPM++ using callback functions.
 *
 * This file provides the core data structures for inputting problem data into PIPS-IPM++
 * when using a callback-based approach. It defines a tree structure where each node
 * represents a block or stage an optimization problem with bordered block-diagonal structure,
 * and data for these nodes is provided via C-style function pointers.
 */
#ifndef STOCH_INPUT_TREE
#define STOCH_INPUT_TREE

#include <vector>
#include <memory>

/**
 * @brief Function pointer type for callbacks that return a single integer value (e.g., a size or non-zero count).
 * @param user_data A pointer to user-defined data, passed through from the DistributedInputNode.
 * @param id The ID of the node in the problem tree for which data is being requested.
 * @param[out] val A pointer to an integer where the result (e.g., number of variables, non-zeros) will be stored.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (*FNNZ)(void* user_data, int id, int* val);

/**
 * @brief Function pointer type for callbacks that provide matrix data in compressed sparse row (CSR) format.
 *        The matrix is assumed to be row-major.
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node.
 * @param[out] krowM Array of row pointers for the CSR matrix. krowM[i] contains the index of the first non-zero element in row i.
 * @param[out] jcolM Array of column indices for the non-zero elements.
 * @param[out] M Array of non-zero matrix values.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (* FMAT)(void* user_data, int id, int* krowM, int* jcolM, double* M);

/**
 * @brief Function pointer type for callbacks that provide vector data.
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node.
 * @param[out] vec A pointer to a pre-allocated array to be filled with vector data.
 * @param len The length of the `vec` array, indicating how many elements to fill.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (* FVEC)(void* user_data, int id, double* vec, int len);

/**
 * @brief Function pointer type for callbacks that provide a single scalar value.
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node.
 * @param[out] scalar A pointer to a double where the scalar value will be stored.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (* FSCALAR)(void* user_data, int id, double* scalar);

/**
 * @brief Function pointer type for callbacks that return a single integer value representing a length.
 *        (Note: Functionally similar to FNNZ, but semantically indicates a length).
 * @param user_data A pointer to user-defined data.
 * @param id The ID of the node.
 * @param[out] len A pointer to an integer where the length will be stored.
 * @return 0 on success, non-zero on failure.
 */
extern "C" typedef int (* FLEN)(void* user_data, int id, int* len);

/**
 * @brief Represents a node in the distributed input tree, holding problem data
 *        or callback functions to retrieve that data.
 *
 * This class is used internally by DistributedInputTree to represent a single
 * node (e.g., a block) in the problem structure. It stores either
 * concrete problem dimensions or, more commonly, function pointers (callbacks)
 * that the solver can invoke to obtain problem data on demand.
 *
 * @see DistributedInputTree
 * @see DistributedTreeCallbacks
 */
class DistributedInputTree {
   friend class DistributedTreeCallbacks;

public:

   /**
    * Inner class that contains the node related data.
    */
   class DistributedInputNode {
      friend class DistributedInputTree;

      friend class DistributedTreeCallbacks;

   public:
      /**
       * @brief Constructor for a DistributedInputNode with fixed problem dimensions.
       *        This constructor is typically used when all problem dimensions are known upfront.
       * @param id_ The unique identifier for this node.
       * @param n_ The number of primal variables (x) for this node.
       * @param my_ The number of equality constraints (Ax=b) for this node.
       * @param myl_ The number of linking equality constraints (Bl*x_parent + Dl*x_this = bl) between this node and its parent.
       * @param mz_ The number of inequality constraints (Cl*x <= cupp) for this node.
       * @param mzl_ The number of linking inequality constraints (Dl*x_parent + El*x_this <= dl) between this node and its parent.
       */
      DistributedInputNode(int id_, int n_, int my_, int myl_, int mz_, int mzl_);

      /**
       * @brief Full callback constructor for a DistributedInputNode, including linking constraints.
       *        This is the primary constructor used when problem data is provided via callback functions.
       * @param user_data A pointer to user-defined data that will be passed to all callback functions.
       * @param id The unique identifier for this node.
       * @param n Callback to get the number of primal variables (x) for this node.
       * @param my Callback to get the number of equality constraints (Ax=b) for this node.
       * @param myl Callback to get the number of linking equality constraints between this node and its parent.
       * @param mz Callback to get the number of inequality constraints (Cl*x <= cupp) for this node.
       * @param mzl Callback to get the number of linking inequality constraints between this node and its parent.
       * @param fQ Callback to get the Hessian matrix (Q) data.
       * @param fnnzQ Callback to get the number of non-zeros in Q.
       * @param fc Callback to get the objective function vector (c).
       * @param fA Callback to get the equality constraint matrix (A) data.
       * @param fnnzA Callback to get the number of non-zeros in A.
       * @param fB Callback to get the linking matrix (B) data from this node's variables to its children's constraints.
       * @param fnnzB Callback to get the number of non-zeros in B.
       * @param fBl Callback to get the equality linking matrix (Bl) data from parent to this node.
       * @param fnnzBl Callback to get the number of non-zeros in Bl.
       * @param fb Callback to get the right-hand-side vector (b) for equality constraints.
       * @param fbl Callback to get the right-hand-side vector (bl) for linking equality constraints.
       * @param fC Callback to get the inequality constraint matrix (C) data.
       * @param fnnzC Callback to get the number of non-zeros in C.
       * @param fD Callback to get the linking matrix (D) data from this node's variables to its children's inequality constraints.
       * @param fnnzD Callback to get the number of non-zeros in D.
       * @param fDl Callback to get the inequality linking matrix (Dl) data from parent to this node.
       * @param fnnzDl Callback to get the number of non-zeros in Dl.
       * @param fclow Callback to get the lower bounds for inequality constraints (Cl*x >= clow).
       * @param ficlow Callback to get the indicators for lower bounds of inequality constraints.
       * @param fcupp Callback to get the upper bounds for inequality constraints (Cl*x <= cupp).
       * @param ficupp Callback to get the indicators for upper bounds of inequality constraints.
       * @param fdllow Callback to get the lower bounds for linking inequality constraints.
       * @param fidllow Callback to get the indicators for lower bounds of linking inequality constraints.
       * @param fdlupp Callback to get the upper bounds for linking inequality constraints.
       * @param fidlupp Callback to get the indicators for upper bounds of linking inequality constraints.
       * @param fxlow Callback to get the lower bounds for primal variables (x >= xlow).
       * @param fixlow Callback to get the indicators for lower bounds of primal variables.
       * @param fxupp Callback to get the upper bounds for primal variables (x <= xupp).
       * @param fixupp Callback to get the indicators for upper bounds of primal variables.
       * @param fixtyp Callback to get the variable type (e.g., continuous, binary, integer).
       * @param objconst Callback to get the objective function constant. Defaults to nullptr.
       * @param deleteUserData If true, `user_data` will be `free()`d when this node is destructed. Defaults to false.
       */
      DistributedInputNode(void* user_data, int id, FNNZ n, FNNZ my, FNNZ myl, FNNZ mz, FNNZ mzl, FMAT fQ, FNNZ fnnzQ, FVEC fc, FMAT fA, FNNZ fnnzA,
            FMAT fB, FNNZ fnnzB, FMAT fBl, FNNZ fnnzBl, FVEC fb, FVEC fbl, FMAT fC, FNNZ fnnzC, FMAT fD, FNNZ fnnzD, FMAT fDl, FNNZ fnnzDl,
            FVEC fclow, FVEC ficlow, FVEC fcupp, FVEC ficupp, FVEC fdllow, FVEC fidllow, FVEC fdlupp, FVEC fidlupp, FVEC fxlow, FVEC fixlow,
            FVEC fxupp, FVEC fixupp, FVEC fixtyp, FSCALAR objconst = nullptr, bool deleteUserData = false);

      /**
       * @brief Destructor for DistributedInputNode.
       *        If `deleteUserData` was set to true, `user_data` will be `free()`d.
       */
      ~DistributedInputNode();

   protected:
      int id{-1};  /**< @brief The unique identifier for this node. */
      int n{-1};   /**< @brief Number of primal variables (x) if fixed, otherwise determined by nCall. */
      int my{-1};  /**< @brief Number of equality constraints (Ax=b) if fixed, otherwise determined by myCall. */
      int myl{-1}; /**< @brief Number of linking equality constraints if fixed, otherwise determined by mylCall. */
      int mz{-1};  /**< @brief Number of inequality constraints (Cl*x <= cupp) if fixed, otherwise determined by mzCall. */
      int mzl{-1}; /**< @brief Number of linking inequality constraints if fixed, otherwise determined by mzlCall. */

      int nnzQ{-1};  /**< @brief Number of non-zeros in the Hessian matrix (Q) if fixed, otherwise determined by fnnzQ. */
      int nnzA{-1};  /**< @brief Number of non-zeros in the equality constraint matrix (A) if fixed, otherwise determined by fnnzA. */
      int nnzB{-1};  /**< @brief Number of non-zeros in the linking matrix (B) if fixed, otherwise determined by fnnzB. */
      int nnzBl{-1}; /**< @brief Number of non-zeros in the equality linking matrix (Bl) if fixed, otherwise determined by fnnzBl. */
      int nnzC{-1};  /**< @brief Number of non-zeros in the inequality constraint matrix (C) if fixed, otherwise determined by fnnzC. */
      int nnzD{-1};  /**< @brief Number of non-zeros in the linking matrix (D) if fixed, otherwise determined by fnnzD. */
      int nnzDl{-1}; /**< @brief Number of non-zeros in the inequality linking matrix (Dl) if fixed, otherwise determined by fnnzDl. */

      //callback functions nCall, myCall, mzCall, mylCall, mzlCall can be nullptr if data is provided through int n, my, mz, myl, mzl
      FNNZ nCall{};   /**< @brief Callback for the number of primal variables (x). */
      FNNZ myCall{};  /**< @brief Callback for the number of equality constraints. */
      FNNZ mzCall{};  /**< @brief Callback for the number of inequality constraints. */
      FNNZ mylCall{}; /**< @brief Callback for the number of linking equality constraints. */
      FNNZ mzlCall{}; /**< @brief Callback for the number of linking inequality constraints. */

      FNNZ fnnzQ{};  /**< @brief Callback for the number of non-zeros in Q matrix. */
      FNNZ fnnzA{};  /**< @brief Callback for the number of non-zeros in A matrix. */
      FNNZ fnnzB{};  /**< @brief Callback for the number of non-zeros in B matrix. */
      FNNZ fnnzBl{}; /**< @brief Callback for the number of non-zeros in Bl matrix. */
      FNNZ fnnzC{};  /**< @brief Callback for the number of non-zeros in C matrix. */
      FNNZ fnnzD{};  /**< @brief Callback for the number of non-zeros in D matrix. */
      FNNZ fnnzDl{}; /**< @brief Callback for the number of non-zeros in Dl matrix. */

      FMAT fQ{};  /**< @brief Callback for the Q matrix data. */
      FMAT fA{};  /**< @brief Callback for the A matrix data. */
      FMAT fB{};  /**< @brief Callback for the B matrix data. */
      FMAT fBl{}; /**< @brief Callback for the Bl matrix data. */
      FMAT fC{};  /**< @brief Callback for the C matrix data. */
      FMAT fD{};  /**< @brief Callback for the D matrix data. */
      FMAT fDl{}; /**< @brief Callback for the Dl matrix data. */

      FVEC fc{};  /**< @brief Callback for the objective function coefficients (c). */
      FVEC fb{};  /**< @brief Callback for the right-hand-side of equality constraints (b). */
      FVEC fbl{}; /**< @brief Callback for the right-hand-side of linking equality constraints (bl). */

      FVEC fclow{};  /**< @brief Callback for the lower bounds of inequality constraints. */
      FVEC fcupp{};  /**< @brief Callback for the upper bounds of inequality constraints. */
      FVEC ficlow{}; /**< @brief Callback for the indicator of lower bounds of inequality constraints. */
      FVEC ficupp{}; /**< @brief Callback for the indicator of upper bounds of inequality constraints. */

      FVEC fdllow{};  /**< @brief Callback for the lower bounds of linking inequality constraints. */
      FVEC fdlupp{};  /**< @brief Callback for the upper bounds of linking inequality constraints. */
      FVEC fidllow{}; /**< @brief Callback for the indicator of lower bounds of linking inequality constraints. */
      FVEC fidlupp{}; /**< @brief Callback for the indicator of upper bounds of linking inequality constraints. */

      FVEC fxlow{};  /**< @brief Callback for the lower bounds of primal variables (x). */
      FVEC fxupp{};  /**< @brief Callback for the upper bounds of primal variables (x). */
      FVEC fixlow{}; /**< @brief Callback for the indicator of lower bounds of primal variables. */
      FVEC fixupp{}; /**< @brief Callback for the indicator of upper bounds of primal variables. */

      FVEC fixtyp{}; /**< @brief Callback for the variable types (e.g., continuous, binary, integer). */

      FSCALAR objconst{}; /**< @brief Callback for the objective function constant. */

      void* user_data{}; /**< @brief User-defined data pointer, passed to all callbacks. */

      bool deleteUserData{false}; /**< @brief If true, `user_data` will be `free()`d upon destruction. */

   }; // end of inner class DistributedInputNode

public:
   /**
    * @brief Constructs a DistributedInputTree with a given root node.
    * @param root A unique pointer to the root node of the problem tree.
    */
   explicit DistributedInputTree(std::unique_ptr<DistributedInputNode> root);

   /**
    * @brief Default destructor.
    */
   ~DistributedInputTree() = default;

   /**
    * @brief Adds a new child node to the current tree node.
    *        The child is wrapped in a new DistributedInputTree instance.
    * @param node A unique pointer to the DistributedInputNode to be added as a child.
    */
   void add_child(std::unique_ptr<DistributedInputNode> node);

   /**
    * @brief Adds a pre-constructed subtree as a child to the current tree node.
    * @param subTree A unique pointer to the DistributedInputTree instance to be added as a child.
    */
   void add_child(std::unique_ptr<DistributedInputTree> subTree);

protected:
   /**
    * @brief A unique pointer to the DistributedInputNode that this tree node represents.
    *        This holds the actual problem data or callback functions for this specific node.
    */
   std::unique_ptr<DistributedInputNode> nodeInput{};
   /**
    * @brief A vector of unique pointers to child DistributedInputTree instances.
    *        This represents the branches of the problem tree (e.g., blocks in the borderd block-diagonal structure).
    */
   std::vector<std::unique_ptr<DistributedInputTree>> children;
};

#endif
