/*
 * StochPresolverDualFixing.C
 *
 *  Created on: 02.05.2018
 *      Author: bzfkempk
 */

#include "StochPresolverDualFixing.h"
#include <vector>
#include <numeric>

StochPresolverDualFixing::StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& orig_prob) :
   StochPresolverBase(presolve_data, orig_prob), fixed_columns(0)
{
}

bool StochPresolverDualFixing::applyPresolving()
{
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   int n_fixed_cols_run = 0;\

#ifndef NDEBUG
   if( my_rank == 0 && verbosity > 1 )
   {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
      std::cout << "--- Before dual fixing:\n";
   }
   countRowsCols();
#endif

   presolve_data.startColumnFixation();

   n_fixed_cols_run += applyDualFixingNode(-1);
   if( my_rank != 0 )
      n_fixed_cols_run = 0;

   for( int i = 0; i < nChildren; ++i )
      n_fixed_cols_run += applyDualFixingNode(i);

   PIPS_MPIgetSumInPlace(n_fixed_cols_run);

   fixed_columns += n_fixed_cols_run;
#ifndef NDEBUG
   if( my_rank == 0 && verbosity > 1 )
   {
      std::cout << "\tFixed columns in dual fixing: " << fixed_columns << "\n";
      std::cout << "--- After dual fixing:\n";
   }
   else if( my_rank == 0 && verbosity == 1)
      std::cout << "DuFix:\t removed " << fixed_columns << " cols\n";

   countRowsCols();
   if( my_rank == 0 && verbosity > 1 )
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n";
#endif

   presolve_data.allreduceAndApplyLinkingRowActivities();
   presolve_data.allreduceAndApplyNnzChanges();
   presolve_data.allreduceAndApplyObjVecChanges();
   presolve_data.allreduceObjOffset();
   presolve_data.allreduceLinkingVarBounds();

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   return n_fixed_cols_run != 0;
}

int StochPresolverDualFixing::applyDualFixingNode(int node)
{
   if( presolve_data.nodeIsDummy(node) )
      return 0;
   else if( node == -1 )
      return applyDualFixingRoot();
   else
      return applyDualFixingChild(node);
}

void checkSameDualFixingDirectionForZeroObjectiveCandidates( const DenseVector<double>& objective, std::vector<int>& fixing_candidates, std::vector<int>& all_pos )
{
   assert( fixing_candidates.size() == static_cast<size_t>(objective.length()) );
   // TODO : optimize only for obj != 0 ..

   std::vector<int> min( all_pos );
   std::vector<int> max( all_pos );

   // hide own entry if all_pos == -1 (so the row was empty on our process)
   std::transform( min.begin(), min.end(), min.begin(), []( int a ) { return a == 0 ? 0 : 1; } );
   std::transform( max.begin(), max.end(), max.begin(), []( int a ) { return a == 1 ? 1 : 0; } );

   PIPS_MPIminArrayInPlace( min );
   PIPS_MPImaxArrayInPlace( max );

   for( size_t i = 0; i < fixing_candidates.size(); ++i )
   {
      if( PIPSisZero(objective[i]) )
      {
         if( fixing_candidates[i] && ( min[i] != max[i] ) )
            fixing_candidates[i] = 0;
         else
            all_pos[i] = min[i];
      }
   }

#ifndef NDEBUG
   auto equal = PIPS_MPIisVectorEqual(fixing_candidates);
   assert( std::all_of(equal.begin(), equal.end(), [](bool eq){ return eq; } ) );
#endif
}

int StochPresolverDualFixing::applyDualFixingRoot()
{
   updatePointersForCurrentNode(-1, EQUALITY_SYSTEM);
   assert( currBmatTrans );

   const int n_link = currBmat->n_columns();
   assert( n_link == currBmatTrans->n_rows() );

   std::vector<int> candidates(n_link, 1);

   for( size_t i = 0; i < candidates.size(); ++i )
   {
      const INDEX col(COL, -1, i);
      if( presolve_data.wasColumnRemoved(col) || presolve_data.getNnzsCol( col ) == 0 )
         candidates[i] = 0;
   }

   checkEqualitiesEmpty(-1, B_MAT, candidates);
   checkEqualitiesEmpty(-1, BL_MAT, candidates);

   for( int i = 0; i < nChildren; ++i )
      checkEqualitiesEmpty( i, A_MAT, candidates );

   /* to indicate whether a line with obj == 0 was >= zero or <= zero */
   std::vector<int> all_pos(candidates.size(), -1);

   checkInequalitiesSatisfyDualFixing(-1, B_MAT, candidates, all_pos);
   checkInequalitiesSatisfyDualFixing(-1, BL_MAT, candidates, all_pos);

   for( int i = 0; i < nChildren; ++i )
      checkInequalitiesSatisfyDualFixing(i, A_MAT, candidates, all_pos);

   PIPS_MPIminArrayInPlace(candidates);

   checkSameDualFixingDirectionForZeroObjectiveCandidates( getObjective(-1, B_MAT) ,candidates, all_pos );

   return dualFixColumns(-1, candidates, all_pos);
}

int StochPresolverDualFixing::applyDualFixingChild(int child)
{
   assert( child != -1 );

   updatePointersForCurrentNode(child, EQUALITY_SYSTEM);
   assert( currBmatTrans );

   std::vector<int> candidates(currBmat->n_columns(), 1);

   for( size_t i = 0; i < candidates.size(); ++i )
   {
      const INDEX col(COL, child, i);
      if( presolve_data.wasColumnRemoved(col) || presolve_data.getNnzsCol( col ) == 0 )
         candidates[i] = 0;
   }

   checkEqualitiesEmpty(child, B_MAT, candidates);
   checkEqualitiesEmpty(child, BL_MAT, candidates);

   /* to indicate whether a line with obj == 0 was >= zero or <= zero */
   std::vector<int> all_pos(candidates.size(), -1);

   checkInequalitiesSatisfyDualFixing(child, B_MAT, candidates, all_pos);
   checkInequalitiesSatisfyDualFixing(child, BL_MAT, candidates, all_pos);

   return dualFixColumns( child, candidates, all_pos );
}

void StochPresolverDualFixing::checkEqualitiesEmpty(int node, BlockType block_type, std::vector<int>& fixing_candidates )
{
   if( presolve_data.nodeIsDummy(node) || (block_type == BL_MAT && !presolve_data.hasLinking(EQUALITY_SYSTEM)) )
      return;

   const SparseStorageDynamic& mat = getCurrentTransposedStorage(EQUALITY_SYSTEM, node, block_type);

   assert( static_cast<unsigned int>(mat.n_rows()) == fixing_candidates.size() );

   for( int i = 0; i < mat.n_rows(); ++i )
   {
      if( mat.getRowPtr(i).start != mat.getRowPtr(i).end )
         fixing_candidates[i] = 0;
   }
//   std::transform( mat.getRowPtr(), mat.getRowPtr() + mat.getM(), fixing_candidates.begin(), fixing_candidates.begin(), [](const auto& row, int& cand){
//      return ( row.start != row.end ) ? 0 : cand;
//   } );
}

/* For a row for each coeff a_i we define:
 *      i is pos if     cupp && clow && a_i == 0
 *                   || clow && a_i <= 0
 *                   || cupp && a_i >= 0
 *      i is neg if     cupp && clow && a_i == 0
 *                   || clow && a_i >= 0
 *                   || cupp && a_i <= 0
 */
std::pair<bool,bool> checkRowAllCoeffsPositiveOrNegative( const SparseStorageDynamic& mat, int row, const DenseVector<double>& iclow, const DenseVector<double>& icupp )
{
   assert( mat.n_columns() == iclow.length() );
   assert( mat.n_columns() == icupp.length() );

   const int row_beg = mat.getRowPtr(row).start;
   const int row_end = mat.getRowPtr(row).end;
   const double* M = mat.getMat();

   bool all_pos_test = true;
   for( int i = row_beg; i < row_end; ++i )
   {
      const int col = mat.getJcolM(i);
      const double val = mat.getMat(i);

      if( iclow[col] != 0 && icupp[col] != 0 )
         all_pos_test = all_pos_test && PIPSisZero(val);
      else if( iclow[col] != 0 )
         all_pos_test = all_pos_test && val <= 0.0;
      else if( icupp[col] != 0 )
         all_pos_test = all_pos_test && val >= 0.0;
   }

   const bool all_pos = std::all_of( M + row_beg, M + row_end, [&iclow, &icupp, col_it = mat.getJcolM() + row_beg]( const double a ) mutable {
      const int col = *col_it;
      bool res = false;
      if( iclow[col] && icupp[col] )
         res = PIPSisZero( a );
      else if( iclow[col] )
         res = ( a <= 0.0 );
      else if( icupp[col] )
         res = ( a >= 0 );
      ++col_it;
      return res;
   });

   if( all_pos != all_pos_test )
   {
      for( int i = row_beg; i < row_end; ++i )
      {
         const double val = mat.getMat(i);
         const double col = mat.getJcolM(i);
         const double clow = iclow[col];
         const double cupp = icupp[col];

         std::cout << clow << " val_" << col << " " << val << " " << cupp << std::endl;
      }
      assert(false);
   }
   assert( all_pos == all_pos_test );

   const bool all_neg = std::all_of( M + row_beg, M + row_end, [&iclow, &icupp, col_it = mat.getJcolM() + row_beg]( const double a ) mutable {
      const int col = *col_it;
      bool res = false;
      if( iclow[col] && icupp[col] )
         res = PIPSisZero( a );
      else if( iclow[col] )
         res = ( a >= 0.0 );
      else if( icupp[col] )
         res = ( a <= 0.0 );
      ++col_it;
      return res;
   });

   return { all_pos, all_neg };
}

void StochPresolverDualFixing::checkInequalitiesSatisfyDualFixing(int node, BlockType block_type, std::vector<int>& fixing_candidates, std::vector<int>& zero_obj_all_pos)
{
   if( presolve_data.nodeIsDummy(node) || (block_type == BL_MAT && !presolve_data.hasLinking(INEQUALITY_SYSTEM)) )
      return;

   const SparseStorageDynamic& mat = getCurrentTransposedStorage(INEQUALITY_SYSTEM, node, block_type);
   assert( static_cast<unsigned int>( mat.n_rows() ) == fixing_candidates.size() );

   const DenseVector<double>& objective = getObjective(node, block_type);
   assert( objective.length() == mat.n_rows() );

   const DenseVector<double>& iclow = getIclow(block_type, node);
   const DenseVector<double>& icupp = getIcupp(block_type, node);

   /* go through all rows of transposed == cols of matrix */
   for( int row = 0; row < mat.n_rows(); ++row )
   {
      if( fixing_candidates[row] == 0 || mat.is_row_empty(row) )
         continue;

      bool all_pos, all_neg;
      std::tie(all_pos, all_neg) = checkRowAllCoeffsPositiveOrNegative( mat, row, iclow, icupp );
      assert( !(all_pos && all_neg) );
      const double obj_coeff = objective[row];

      if( PIPSisZero( obj_coeff ) )
      {
         int& all_pos_last_blocks = zero_obj_all_pos[row];
         assert( all_pos_last_blocks == 0 || all_pos_last_blocks == 1 || all_pos_last_blocks == -1 );

         /* if neither dual fixing condition holds we cannot fix */
         if( (!all_pos && !all_neg) )
            fixing_candidates[row] = 0;
         /* if we earlier determined a direction for this column the dual fixing directions must coincide */
         else if( all_pos_last_blocks != -1 )
         {
            if( all_pos && all_pos_last_blocks != 1 )
               fixing_candidates[row] = 0;
            else if( all_neg && all_pos_last_blocks != 0 )
               fixing_candidates[row] = 0;
            else
               assert( (all_pos && all_pos_last_blocks == 1) || (all_neg && all_pos_last_blocks == 0 ) );
         }
         /* the needed direction of this row has not yet been set so we are the first to do so */
         else if( all_pos )
            all_pos_last_blocks = 1;
         else if( all_neg )
            all_pos_last_blocks = 0;
      }
      else if( obj_coeff > 0 && !all_pos )
         fixing_candidates[row] = 0;
      else if( obj_coeff < 0 && !all_neg )
         fixing_candidates[row] = 0;
   }
}

int StochPresolverDualFixing::dualFixColumns(int node, const std::vector<int>& fixing_candidates, const std::vector<int>& fixing_direction_pos )
{
   updatePointersForCurrentNode(node, INEQUALITY_SYSTEM);

   const DenseVector<double>& objective = getObjective(node);
   const DenseVector<double>& ixlow = getIxlow(node);
   const DenseVector<double>& ixupp = getIxupp(node);

   int n_fixed = 0;

   for( size_t col = 0; col < fixing_candidates.size(); ++col )
   {
      if( fixing_candidates[col] == 0 || presolve_data.getNnzsCol( INDEX(COL, node, col ) ) == 0 )
         continue;

      const double obj_coeff = objective[col];

      if( PIPSisZero( obj_coeff ) )
      {
         const int all_pos = fixing_direction_pos[col];
         assert( all_pos == 1 || all_pos == 0 );

         if( all_pos && ixlow[col] )
            presolve_data.dualFixColumnLowerBound( INDEX(COL, node, col) );
         else if( !all_pos && ixupp[col] )
            presolve_data.dualFixColumnUpperBound( INDEX(COL, node, col) );
         else
            presolve_data.dualFixColumnFree( INDEX(COL, node, col) );
      }
      else if( 0.0 <= obj_coeff )
      {
         if( PIPSisZero( ixlow[col] ) )
            PIPS_MPIabortInfeasible("Duals fixing found unbounded variable! Unbounded or Infeasible!",
               "StochPresolverDualFixing.C", "applyDualFixingNonRoot");
         else
            presolve_data.dualFixColumnLowerBound( INDEX(COL, node, col) );
      }
      else
      {
         assert( obj_coeff <= 0.0 );
         if( PIPSisZero( ixupp[col] ) )
            PIPS_MPIabortInfeasible("Duals fixing found unbounded variable! Unbounded or Infeasible!",
               "StochPresolverDualFixing.C", "applyDualFixingNonRoot");
         else
            presolve_data.dualFixColumnUpperBound( INDEX(COL, node, col) );
      }
      ++n_fixed;
   }

   return n_fixed;
}
