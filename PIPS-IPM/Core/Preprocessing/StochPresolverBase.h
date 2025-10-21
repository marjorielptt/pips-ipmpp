/*
 * StochPresolverBase.h
 *
 *  Created on: 06.04.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBASE_H_
#define PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBASE_H_

#include "DistributedVector.h"
#include "DistributedMatrix.h"
#include "PresolveData.h"
#include "DistributedProblem.hpp"
#include "PresolveStatistics.h"
#include "StochPostsolver.h"

#include <vector>

enum class PresolveStatus { SUCCESS = 0, DIDNOTFIND, INFEASIBLE, UNBOUNDED, UNKNOWN, DIDNOTRUN };

class StochPresolverBase {
public:
   StochPresolverBase(PresolveData& presolve_data, const DistributedProblem& origProb, const std::string& presolver_name);
   virtual ~StochPresolverBase() = default;

   void countRowsCols(); // theoretically const but sets pointers
   PresolveStatus apply_presolver();

   const std::string& name() const { return presolver_name; };
   const PresolveStatistics& get_statistics() const { return statistics; };
   const double elapsed() const { return elapsed_seconds; };

protected:
   void updatePointersForCurrentNode(int node, SystemType system_type);

   /** Execution method of the presolver. The presolver needs to make sure that infeasible and unbounded are synchronised between all MPI processes.
    */
   virtual void run(bool& infeasible, bool& unbounded) = 0;

   /** Print the current presolver statistics. */
   void print_presolve_statistics(std::ostream& os) const;

private:
   void countRowsBlock(int& n_rows_total, int& n_rows_empty, int& n_rows_onesided, int& n_rows_boxed, int& n_rows_fixed, int& n_rows_singleton,
         SystemType system_type, BlockType block_type) const;
   void countBoxedColumns(int& n_cols_total, int& n_cols_empty, int& n_cols_free, int& n_cols_onesided, int& n_cols_boxed, int& n_cols_singleton,
         int& n_cols_orig_free, int& n_cols_orig_free_removed, const DenseVector<double>& ixlow_orig, const DenseVector<double>& ixupp_orig,
         bool at_root_node) const;

   void setPointersMatrices(const GeneralMatrix& mat, int node);
   void setPointersMatrixBoundsActivities(SystemType system_type, int node);
   void setPointersVarBounds(int node);
   void setPointersObjective(int node);
   void setReductionPointers(SystemType system_type, int node);
   void setPointersToNull();

protected:
   /** Presolve name; should not be more than 15 characters for the statistics table. */
   const std::string presolver_name;

   PresolveStatistics statistics;
   /** Time spent in the presolver. Will be slightly different on all presolvers; we do not care and only print the time measured by rank 0. */
   double elapsed_seconds{};

   const int my_rank;
   const bool distributed;

   const int verbosity;

   const double INF_NEG;
   const double INF_POS;

   /* not owned by the class itself - given from the outside */
   PresolveData& presolve_data;

   // pointers to the currently needed matrices and vectors for presolving
   const DistributedProblem& origProb;

   int currNode{-2};
   SystemType currSystem{SystemType::EQUALITY_SYSTEM};

   const SparseStorageDynamic* currAmat;
   const SparseStorageDynamic* currAmatTrans;
   const SparseStorageDynamic* currBmat;
   const SparseStorageDynamic* currBmatTrans;
   const SparseStorageDynamic* currBlmat;
   const SparseStorageDynamic* currBlmatTrans;

   const DenseVector<double>* currxlowParent;
   const DenseVector<double>* currIxlowParent;
   const DenseVector<double>* currxuppParent;
   const DenseVector<double>* currIxuppParent;
   const DenseVector<double>* currxlowChild;
   const DenseVector<double>* currIxlowChild;
   const DenseVector<double>* currxuppChild;
   const DenseVector<double>* currIxuppChild;

   const DenseVector<double>* currEqRhs;
   const DenseVector<double>* currIneqLhs;
   const DenseVector<double>* currIclow;
   const DenseVector<double>* currIneqRhs;
   const DenseVector<double>* currIcupp;
   const DenseVector<double>* currEqRhsLink;
   const DenseVector<double>* currIneqLhsLink;
   const DenseVector<double>* currIclowLink;
   const DenseVector<double>* currIneqRhsLink;
   const DenseVector<double>* currIcuppLink;

   const DenseVector<double>* currgParent;
   const DenseVector<double>* currgChild;

   const DenseVector<int>* currNnzRow;
   const DenseVector<int>* currNnzRowLink;

   const DenseVector<int>* currNnzColParent;
   const DenseVector<int>* currNnzColChild;

   /** the number of children */
   int nChildren;
};

#endif /* PIPS_IPM_CORE_QPPREPROCESS_STOCHPRESOLVERBASE_H_ */
