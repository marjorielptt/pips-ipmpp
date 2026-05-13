/**
 * @file DistributedInputTree.C
 * @brief Implements the DistributedInputTree and DistributedInputNode classes.
 *
 * This file provides the implementation details for the tree structure used to represent
 * and input optimization problems with bordered block-diagonal structure into PIPS-IPM++
 * using a callback mechanism. The methods defined here handle the construction and
 * manipulation of the tree nodes.
 */
#include "DistributedInputTree.h"
#include <cstdlib>

//***********************************************************
//************************** TREE ***************************
//***********************************************************

/**
 * @brief Constructs a DistributedInputTree with a given root node.
 * @param root A unique pointer to the root node of the problem tree.
 */
DistributedInputTree::DistributedInputTree(std::unique_ptr<DistributedInputNode> root) : nodeInput{std::move(root)} {
}

/**
 * @brief Adds a new child node to the current tree node.
 *        The child is wrapped in a new DistributedInputTree instance.
 * @param node A unique pointer to the DistributedInputNode to be added as a child.
 */
void DistributedInputTree::add_child(std::unique_ptr<DistributedInputNode> node) {
   children.push_back(std::make_unique<DistributedInputTree>(std::move(node)));
}

/**
 * @brief Adds a pre-constructed subtree as a child to the current tree node.
 * @param subTree A unique pointer to the DistributedInputTree instance to be added as a child.
 */
void DistributedInputTree::add_child(std::unique_ptr<DistributedInputTree> subTree) {
   children.push_back(std::move(subTree));
}

//***********************************************************
//************************** NODE ***************************
//***********************************************************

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
DistributedInputTree::DistributedInputNode::DistributedInputNode(int id_, int n_, int my_, int myl_, int mz_, int mzl_) : id{id_}, n{n_}, my{my_}, myl{myl_}, mz{mz_},
      mzl{mzl_} {}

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
 * @param objconst Callback to get the objective function constant.
 * @param deleteUserData If true, `user_data` will be `free()`d when this node is destructed.
 */
DistributedInputTree::DistributedInputNode::DistributedInputNode(void* user_data_, int id_, FNNZ n_, FNNZ my_, FNNZ myl_, FNNZ mz_, FNNZ mzl_, FMAT fQ_, FNNZ fnnzQ_,
      FVEC fc_, FMAT fA_, FNNZ fnnzA_, FMAT fB_, FNNZ fnnzB_, FMAT fBl_, FNNZ fnnzBl_, FVEC fb_, FVEC fbl_, FMAT fC_, FNNZ fnnzC_, FMAT fD_,
      FNNZ fnnzD_, FMAT fDl_, FNNZ fnnzDl_, FVEC fclow_, FVEC ficlow_, FVEC fcupp_, FVEC ficupp_, FVEC fdllow_, FVEC fidllow_, FVEC fdlupp_,
      FVEC fidlupp_, FVEC fxlow_, FVEC fixlow_, FVEC fxupp_, FVEC fixupp_, FVEC fixtyp_, FSCALAR objconst_/*=nullptr*/, bool deleteUserData_/*=false*/)
      : id(id_), nCall(n_), myCall(my_),
      mzCall(mz_), mylCall(myl_), mzlCall(mzl_), fnnzQ(fnnzQ_), fnnzA(fnnzA_), fnnzB(fnnzB_), fnnzBl(fnnzBl_), fnnzC(fnnzC_), fnnzD(fnnzD_),
      fnnzDl(fnnzDl_), fQ(fQ_), fA(fA_), fB(fB_), fBl(fBl_), fC(fC_), fD(fD_), fDl(fDl_), fc(fc_), fb(fb_), fbl(fbl_), fclow(fclow_), fcupp(fcupp_),
      ficlow(ficlow_), ficupp(ficupp_), fdllow(fdllow_), fdlupp(fdlupp_), fidllow(fidllow_), fidlupp(fidlupp_), fxlow(fxlow_), fxupp(fxupp_),
      fixlow(fixlow_), fixupp(fixupp_), fixtyp(fixtyp_), objconst(objconst_), user_data(user_data_), deleteUserData(deleteUserData_) {}

/**
 * @brief Destructor for DistributedInputNode.
 *        If `deleteUserData` was set to true, `user_data` will be `free()`d.
 */
DistributedInputTree::DistributedInputNode::~DistributedInputNode() {
   if (deleteUserData)
      free(user_data);
}
