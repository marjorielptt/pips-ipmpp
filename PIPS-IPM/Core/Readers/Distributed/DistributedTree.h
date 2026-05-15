/**
 * @file DistributedTree.h
 * @author Cosmin G. Petra
 * @brief Base class for representing the tree structure of a distributed optimization problem.
 * @date 2012
 * @copyright PIPS-IPM, (C) 2012 Argonne National Laboratory. See Copyright Notification.
 */

#ifndef STOCH_TREE_BASE
#define STOCH_TREE_BASE

#include "StochResourcesMonitor.hpp"
#include "DistributedVector.h"
#include "DistributedMatrix.h"
#include "DistributedSymmetricMatrix.h"

#include <list>
#include <utility>
#include "mpi.h"

class DistributedTreeCallbacks;

class DistributedProblem;

/**
 * @brief Represents the hierarchical structure of a distributed optimization problem.
 *
 * This is an abstract base class that defines the tree structure of a stochastic
 * or distributed optimization problem. Each node in the tree can represent a
 * subproblem, a scenario, a stage, or a block. The tree structure is used to manage
 * the distribution of data and computations across multiple processes in an MPI
 * environment.
 *
 * Derived classes are responsible for implementing the pure virtual functions
 * to provide the actual problem data (matrices, vectors, etc.) for each node.
 */
class DistributedTree {
   friend DistributedTreeCallbacks;
public:
   /** @brief Monitors resources for stochastic nodes. */
   StochNodeResourcesMonitor resMon;
   /** @brief Timer for IPM iterations. */
   static Timer iterMon;

   /** @brief Get the number of primal variables in this node and its children. */
   [[nodiscard]] long long getN() const { return N; };
   /** @brief Get the number of equality constraints in this node and its children. */
   [[nodiscard]] long long getMY() const { return MY; };
   /** @brief Get the number of linking equality constraints in this node and its children. */
   [[nodiscard]] long long getMYL() const { return MYL; };
   /** @brief Get the number of inequality constraints in this node and its children. */
   [[nodiscard]] long long getMZ() const { return MZ; };
   /** @brief Get the number of linking inequality constraints in this node and its children. */
   [[nodiscard]] long long getMZL() const { return MZL; };

   /** @brief Create a deep copy of this tree node. */
   [[nodiscard]] virtual std::unique_ptr<DistributedTree> clone() const = 0;
protected:
   /**
    * @brief Copy constructor.
    * @param other The DistributedTree to copy.
    */
   DistributedTree(const DistributedTree& other);

   /** @brief MPI communicator for the workers assigned to this subtree. */
   MPI_Comm commWrkrs{MPI_COMM_NULL};
   /** @brief Ranks of processes assigned to this node. */
   std::vector<int> myProcs;
   /** @brief Ranks of processes previously assigned to this node (used for load balancing). */
   std::vector<int> myOldProcs;

   /** @brief Communicator between preconditioner (rank P+1) and the root worker (rank 0). */
   MPI_Comm commP2ZeroW{MPI_COMM_NULL};
   /** @brief Rank of the preconditioner process. */
   static int rankPrcnd;
   /** @brief Rank of the root worker process (usually 0). */
   static int rankZeroW;
   /** @brief Rank of the current process. */
   static int rankMe;

   /* global sizes - global meaning on this process - so the sum of all local matrices - MY, MZ do not include linking constraints */
   /** @brief Total number of primal variables in the subtree rooted at this node. */
   long long N{0};
   /** @brief Total number of equality constraints in the subtree rooted at this node. */
   long long MY{0};
   /** @brief Total number of inequality constraints in the subtree rooted at this node. */
   long long MZ{0};
   /** @brief Total number of linking equality constraints in the subtree rooted at this node. */
   long long MYL{0};
   /** @brief Total number of linking inequality constraints in the subtree rooted at this node. */
   long long MZL{0};
   /** @brief Number of variables in the parent node. */
   int np{-1}; //n for the parent

   /** @brief Execution time for an IPM iteration, used for load balancing.
    * Not used since loads of nodes and processes are currently not computed.
    */
   double IPMIterExecTIME{-1.0};
   /** @brief Children of this node in the tree. */
   std::vector<std::unique_ptr<DistributedTree>> children;
   /** @brief Sub-tree for hierarchical approach.
    *  Implies sub structure inside the current Bmat.
    */
   std::unique_ptr<DistributedTree> sub_root{};

   /** @brief Total number of available MPI processes. */
   static int numProcs;

   /** @brief Flag indicating if this is the root of a hierarchical problem structure. */
   bool is_hierarchical_root{false};
   /** @brief Flag indicating if this is an inner root in a hierarchical structure. */
   bool is_hierarchical_inner_root{false};
   /** @brief Flag indicating if this is an inner leaf in a hierarchical structure. */
   bool is_hierarchical_inner_leaf{false};

public:
   /**
    * @brief Computes the total problem dimensions for the subtree rooted at this node.
    *
    * This is a pure virtual function that must be implemented by derived classes.
    * It should recursively calculate the total number of variables and constraints
    * for this node and all its descendants.
    */
   virtual void computeGlobalSizes() = 0;
   /**
    * @brief Get the total problem dimensions for the subtree rooted at this node.
    * @param[out] n Total number of primal variables.
    * @param[out] my Total number of equality constraints.
    * @param[out] mz Total number of inequality constraints.
    */
   void getGlobalSizes(long long& n, long long& my, long long& mz) const;
   /**
    * @brief Get the total problem dimensions including linking constraints for the subtree rooted at this node.
    * @param[out] n Total number of primal variables.
    * @param[out] my Total number of equality constraints.
    * @param[out] myl Total number of linking equality constraints.
    * @param[out] mz Total number of inequality constraints.
    * @param[out] mzl Total number of linking inequality constraints.
    */
   void getGlobalSizes(long long& n, long long& my, long long& myl, long long& mzlong, long long& mzl) const;

   /**
    * @brief Assigns MPI processes to the nodes of the tree.
    * @param comm The MPI communicator for all available processes.
    */
   void assignProcesses(MPI_Comm comm = MPI_COMM_WORLD);

   /** @brief Virtual destructor. */
   virtual ~DistributedTree() = default;

   /** @brief Check if a distributed preconditioner is active. */
   [[nodiscard]] bool distributedPreconditionerActive() const;

   /** @brief Start performance monitors for IPM iterations. */
   void startMonitors();
   /** @brief Start performance monitors for this node. */
   void startNodeMonitors();
   /** @brief Stop performance monitors for IPM iterations. */
   void stopMonitors();
   /** @brief Stop performance monitors for this node. */
   void stopNodeMonitors();
   /** @brief Perform load balancing. Currently disabled. */
   static bool balanceLoad();

   /**
    * @brief Get synchronization information for load balancing.
    * @param myRank Rank of the process requesting info.
    * @param[out] syncNeeded 1 if synchronization is needed, 0 otherwise.
    * @param[out] sendOrRecv 1 for send, 0 for receive.
    * @param[out] toFromCPU The rank of the process to communicate with.
    */
   void getSyncInfo(int myRank, int& syncNeeded, int& sendOrRecv, int& toFromCPU);

   /** @brief Create the Hessian matrix (Q) for this node. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedSymmetricMatrix> createQ() const = 0;
   /** @brief Create the objective vector (c) for this node. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createc() const = 0;
   /** @brief Create the objective constant for this node. Pure virtual. */
   [[nodiscard]] virtual double createobjconst() const = 0;

   /** @brief Create the lower bound vector for primal variables (x). Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createxlow() const = 0;
   /** @brief Create the indicator vector for lower bounds on x. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createixlow() const = 0;
   /** @brief Create the upper bound vector for primal variables (x). Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createxupp() const = 0;
   /** @brief Create the indicator vector for upper bounds on x. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createixupp() const = 0;

   /** @brief Create the vector indicating the integrality type of variables. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> create_variable_integrality_type() const = 0;

   /** @brief Create the equality constraint matrix (A) for this node. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedMatrix> createA() const = 0;
   /** @brief Create the right-hand side vector for equality constraints (b). Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createb() const = 0;

   /** @brief Create the inequality constraint matrix (C) for this node. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedMatrix> createC() const = 0;
   /** @brief Create the lower bound vector for inequality constraints. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createclow() const = 0;
   /** @brief Create the indicator vector for lower bounds on inequality constraints. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createiclow() const = 0;
   /** @brief Create the upper bound vector for inequality constraints. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createcupp() const = 0;
   /** @brief Create the indicator vector for upper bounds on inequality constraints. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedVector<double>> createicupp() const = 0;

   /**
    * @brief Create a new distributed vector for primal variables.
    * @tparam T The data type of the vector elements (e.g., double, int).
    * @param empty If true, create an empty vector.
    * @return A unique pointer to the new primal vector.
    */
   template<typename T>
   [[nodiscard]] std::unique_ptr<DistributedVector<T>> new_primal_vector(bool empty = false) const;

   /**
    * @brief Create a new distributed vector for equality constraint duals.
    * @tparam T The data type of the vector elements (e.g., double, int).
    * @param empty If true, create an empty vector.
    * @return A unique pointer to the new equality dual vector.
    */
   template<typename T>
   [[nodiscard]] std::unique_ptr<DistributedVector<T>> new_equalities_dual_vector(bool empty = false) const;

   /**
    * @brief Create a new distributed vector for inequality constraint duals.
    * @tparam T The data type of the vector elements (e.g., double, int).
    * @param empty If true, create an empty vector.
    * @return A unique pointer to the new inequality dual vector.
    */
   template<typename T>
   [[nodiscard]] std::unique_ptr<DistributedVector<T>> new_inequalities_dual_vector(bool empty = false) const;

   /** @brief Create a new distributed vector for the right-hand side of the augmented system. */
   [[nodiscard]] std::unique_ptr<DistributedVector<double>> new_right_hand_side() const;

   /** @brief Get the sub-root of this node for hierarchical structures. */
   [[nodiscard]] const DistributedTree* getSubRoot() const { return sub_root.get(); };
   /** @brief Get the children of this node. */
   [[nodiscard]] const std::vector<std::unique_ptr<DistributedTree>>& getChildren() const { return children; };
   /** @brief Get the number of children of this node. */
   [[nodiscard]] unsigned int nChildren() const { return children.size(); }
   /** @brief Get the MPI communicator for the workers of this node. */
   [[nodiscard]] MPI_Comm getCommWorkers() const { return commWrkrs; };

   /** @brief Get the local number of primal variables. Pure virtual. */
   [[nodiscard]] virtual int nx() const = 0;
   /** @brief Get the local number of equality constraints. Pure virtual. */
   [[nodiscard]] virtual int my() const = 0;
   /** @brief Get the local number of linking equality constraints. Pure virtual. */
   [[nodiscard]] virtual int myl() const = 0;
   /** @brief Get the local number of linking inequality constraints. Pure virtual. */
   [[nodiscard]] virtual int mzl() const = 0;
   /** @brief Get the local number of inequality constraints. Pure virtual. */
   [[nodiscard]] virtual int mz() const = 0;
   /** @brief Get the ID of this node. Pure virtual. */
   [[nodiscard]] virtual int id() const = 0;

   //returns the global load, i.e. statistic based on the NNZs and
   //dimensions of the node (and subnodes) subproblem before any iteration or the CPU
   //time of this node and its subnodes  after the first iteration.
   /** @brief Get the processing load of this node and its subtree. */
   [[nodiscard]] double processLoad() const;

   /** @brief Check if this node is a hierarchical root. */
   [[nodiscard]] bool isHierarchicalRoot() const { return is_hierarchical_root; };

   /** @brief Set this node as a hierarchical inner root. */
   void setHierarchicalInnerRoot() { is_hierarchical_inner_root = true; };
   /** @brief Check if this node is a hierarchical inner root. */
   [[nodiscard]] bool isHierarchicalInnerRoot() const { return is_hierarchical_inner_root; };

   /** @brief Set this node as a hierarchical inner leaf. */
   void setHierarchicalInnerLeaf() { is_hierarchical_inner_leaf = true; };
   /** @brief Check if this node is a hierarchical inner leaf. */
   [[nodiscard]] bool isHierarchicalInnerLeaf() const { return is_hierarchical_inner_leaf; };

   /** @brief Shave off a dense border from the problem structure. Pure virtual.
    * Adds an additional top layer.
    */
   [[nodiscard]] virtual std::unique_ptr<DistributedTree> shaveDenseBorder(int nx_to_shave, int myl_to_shave, int mzl_to_shave, std::unique_ptr<DistributedTree> pointer_to_this) = 0;
   /** @brief Split the tree to introduce more layers for hierarchical parallelism. Pure virtual.
    * Adds an additional layer below this one by adding sqrt(nChildren) children each with sqrt(nChildren) of our current children.
    */
   [[nodiscard]] virtual std::pair<int, int> splitTree(int n_layers, DistributedProblem* data) = 0;

   // TODO : make sure that none of the not suitable methods get called...
   /** @brief Switch to a hierarchical tree structure. Pure virtual. */
   [[nodiscard]] virtual std::unique_ptr<DistributedTree> switchToHierarchicalTree(DistributedProblem*& data, std::unique_ptr<DistributedTree> pointer_to_this) = 0;

   /** @brief Print the process tree to standard output. */
   void printProcessTree() const;
   /** @brief Check if the A0 matrix was moved to the border. */
   [[nodiscard]] bool was_A0_moved_to_border() const { return was_a0_moved_to_border; };
protected:
   /** @brief Flag indicating if the A0 matrix was moved to the border. */
   bool was_a0_moved_to_border{false};

   /**
    * @brief Appends a string representation of a tree layer to a vector of strings.
    * @param[in,out] layer_outputs Vector of strings, each representing a layer.
    * @param level The current level in the tree to print.
    */
   void appendPrintTreeLayer(std::vector<std::string>& layer_outputs, unsigned int level) const;

   /** @brief Default constructor. */
   DistributedTree() = default;

   /** @brief Serialize monitor data to a list. */
   void toMonitorsList(std::list<NodeTimer>&);
   /** @brief Deserialize monitor data from a list. */
   void fromMonitorsList(std::list<NodeTimer>&);

   /** @brief Compute total execution time for this node. */
   void computeNodeTotal();

   /** @brief Save the current CPU assignment for this node and its children. */
   void saveCurrentCPUState();

   /**
    * @brief Maps a number of children to a number of subtrees.
    * @param[out] map_child_to_sub_tree Output vector mapping each child to a subtree index.
    * @param n_children The number of children to map.
    * @param n_subtrees The number of subtrees to map to.
    */
   static void mapChildrenToNSubTrees(std::vector<unsigned int>& map_child_to_sub_tree, unsigned int n_children, unsigned int n_subtrees);
};

#endif
