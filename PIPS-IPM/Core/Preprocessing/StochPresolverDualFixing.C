/*
 * StochPresolverDualFixing.C
 *
 *  Created on: 02.05.2018
 *      Author: bzfkempk
 */

#include "StochPresolverDualFixing.h"
#include <vector>

StochPresolverDualFixing::StochPresolverDualFixing(PresolveData& presolve_data, const DistributedProblem& orig_prob) :
   StochPresolverBase(presolve_data, orig_prob), fixed_columns(0)
{
}

//StochPresolverDualFixing::~StochPresolverDualFixing()
//{
//}

bool StochPresolverDualFixing::applyPresolving()
{
   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   int n_fixed_cols_run = 0;\

#ifndef NDEBUG
   if( my_rank == 0 && verbosity > 1 )
   {
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << std::endl;
      std::cout << "--- Before dual fixing:" << std::endl;
   }
   countRowsCols();
#endif

   /* check root node */
   /* allreduce findings and remove synced */
   n_fixed_cols_run = applyDualFixingNode(-1);


   /* check all other nodes if not dummy */

   for( int i = 0; i < nChildren; ++i )
   {
      if( !presolve_data.nodeIsDummy(i) )
      {
         n_fixed_cols_run += applyDualFixingNode(i);
      }
   }

#ifndef NDEBUG
   if( my_rank == 0 && verbosity > 1 )
   {
      std::cout << "\tFixed columns in dual fixing: " << fixed_columns << std::endl;
      std::cout << "--- After dual fixing:" << std::endl;
   }
   else if( my_rank == 0 && verbosity == 1)
      std::cout << "DuFix:\t removed " << fixed_columns << " cols" << std::endl;

   countRowsCols();
   if( my_rank == 0 && verbosity > 1 )
      std::cout << "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<" << std::endl;
#endif

   assert(presolve_data.reductionsEmpty());
   assert(presolve_data.presolve_dataInSync());

   if( n_fixed_cols_run != 0 )
      return true;
   else
      return false;

}

int StochPresolverDualFixing::applyDualFixingNode(int node)
{
   if( node == -1 )
      return applyDualFixingRoot();
   else
      return applyDualFixingNonRoot(node);
}

int StochPresolverDualFixing::applyDualFixingRoot()
{
   updatePointersForCurrentNode(-1, EQUALITY_SYSTEM);
   assert( currBmatTrans );

   const int n_link = currBmat->n_columns();
   assert( n_link == currBmatTrans->n_rows() );
   std::vector<int> linking_col_cands(n_link, 1);

   /* check for empty equality part of matrices */
   checkEqualitiesEmpty(-1, B_MAT, linking_col_cands);
   if( presolve_data.hasLinking(EQUALITY_SYSTEM) )
      checkEqualitiesEmpty(-1, BL_MAT, linking_col_cands);

   for( int i = 0; i < nChildren; ++i )
      if( !presolve_data.nodeIsDummy(i) )
         checkEqualitiesEmpty( i, A_MAT, linking_col_cands );

   /* check wether inequlities fulfill dual fixing criterion */
   checkInequalitiesForDualFixing(-1, B_MAT, linking_col_cands);
   if( presolve_data.hasLinking(INEQUALITY_SYSTEM) )
      checkInequalitiesForDualFixing(-1, BL_MAT, linking_col_cands);

   for( int i = 0; i < nChildren; ++i )
      if( !presolve_data.nodeIsDummy(i) )
         checkInequalitiesForDualFixing(i, A_MAT, linking_col_cands);

   return dualFixColumns(-1, linking_col_cands);
}

int StochPresolverDualFixing::applyDualFixingNonRoot(int node)
{
   assert( node != -1 );

   /* go through A_MAT^T and B_MAT^T (column wise in the EQUALITY_SYSTEM) and determine candidates for dual fixing */
   updatePointersForCurrentNode(node, EQUALITY_SYSTEM);
   assert( currBmatTrans );

   const int n_bmat = currBmat->n_columns();
   assert( n_bmat == currBmatTrans->n_rows() );

   std::vector<int> b_mat_cands(n_bmat, 1);

   checkEqualitiesEmpty(node, B_MAT, b_mat_cands);
   if( presolve_data.hasLinking(EQUALITY_SYSTEM) )
      checkEqualitiesEmpty(node, BL_MAT, b_mat_cands);

   /* go though the INEQUALITY_SYSTEM and check whether columns actually qualify for dual fixing and fix them */
   /* check the columns */
   checkInequalitiesForDualFixing(node, B_MAT, b_mat_cands);
   if( presolve_data.hasLinking(INEQUALITY_SYSTEM) )
      checkInequalitiesForDualFixing(node, BL_MAT, b_mat_cands);

   return dualFixColumns(node, b_mat_cands);
}

void StochPresolverDualFixing::checkEqualitiesEmpty(int node, BlockType block_type, std::vector<int>& fixing_candidates )
{
   updatePointersForCurrentNode(node, EQUALITY_SYSTEM);

   if( block_type == BL_MAT )
      assert( presolve_data.hasLinking(EQUALITY_SYSTEM) );

   /* get transposed of matrix */
   const SparseStorageDynamic* mat;
   if( block_type == A_MAT )
      mat = currAmatTrans;
   else if ( block_type == B_MAT )
      mat = currBmatTrans;
   else
      mat = currBlmatTrans;
   assert( mat );
   assert( mat->n_rows() > 0 );
   assert( static_cast<unsigned int>(mat->n_rows()) == fixing_candidates.size() );

   for( int i = 0; i < mat->n_rows(); ++i )
   {
      if( mat->getRowPtr(i).start != mat->getRowPtr(i).end || presolve_data.wasColumnRemoved( INDEX(COL, node, i) ) )
         fixing_candidates[i] = 0;
   }
}

void StochPresolverDualFixing::checkInequalitiesForDualFixing(int node, BlockType block_type, std::vector<int>& fixing_candidates)
{
   updatePointersForCurrentNode(node, INEQUALITY_SYSTEM);

   if( block_type == BL_MAT )
      assert( presolve_data.hasLinking(INEQUALITY_SYSTEM) );

   /* get transposed of matrix */
   const SparseStorageDynamic* mat;
   if( block_type == A_MAT )
      mat = currAmatTrans;
   else if ( block_type == B_MAT )
      mat = currBmatTrans;
   else
      mat = currBlmatTrans;

   assert( mat );
   assert( mat->n_rows() > 0 );
   assert( static_cast<unsigned int>(mat->n_rows()) == fixing_candidates.size() );

   /* get objective vector */
   const DenseVector<double>* objective;
   if( (node == -1) || block_type == A_MAT )
      objective = currgParent;
   else
      objective = currgChild;

   assert( objective );
   assert( objective->length() == mat->n_rows() );

   /* get icupp and iclow */
   const DenseVector<double>* icupp = ( block_type == BL_MAT ) ? currIcuppLink : currIcupp;
   const DenseVector<double>* iclow = ( block_type == BL_MAT ) ? currIclowLink : currIclow;

   /* go through all rows of transposed == cols of original matrix */
   for( int i = 0; i < mat->n_rows(); ++i )
   {
      if( fixing_candidates[i] == 0 )
         continue;

      const double obj_coeff = (*objective)[i];
      const bool pos_coeff_obj = PIPSisLT(0.0, obj_coeff);
      const bool zero_coeff_obj = PIPSisZero( obj_coeff );

      for( int j = mat->getRowPtr(i).start; j < mat->getRowPtr(i).end; ++j )
      {
         const double entry = mat->getMat(j);
         const double row = mat->getJcolM(j);

         /* check orientation of row */
         if( !PIPSisZero( (*icupp)[row] ) && !PIPSisZero( (*iclow)[row] ) )
         {
            fixing_candidates[i] = 0;
            break;
         }
         assert( !PIPSisZero( (*icupp)[row] ) || !PIPSisZero( (*iclow)[row] ) );

         /* convert row into <= row */
         const bool pos_coeff_row = PIPSisZero( (*iclow)[row] ) ? pos_coeff_obj : !pos_coeff_obj;

         if( pos_coeff_row && !PIPSisLT( 0.0, entry ) )
         {
            fixing_candidates[i] = 0;
            break;
         }
         else if( !PIPSisLT( entry, 0.0 ) )
         {
            fixing_candidates[i] = 0;
            break;
         }
      }
   }
}

int StochPresolverDualFixing::dualFixColumns(int node, std::vector<int>& fixing_candidates )
{
   /* if we are trying to fix linking columns - communicate the findings first */
   if( node == -1 )
   {
      assert( PIPS_MPIisValueEqual( static_cast<unsigned int>(fixing_candidates.size())) );
      PIPS_MPIminArrayInPlace(fixing_candidates);
   }

   updatePointersForCurrentNode(node, INEQUALITY_SYSTEM);
   const DenseVector<double>& objective = (node == -1) ? *currgParent : *currgChild;
   const DenseVector<double>& ixlow = (node == -1) ? *currIxlowParent : *currIxlowChild;
   const DenseVector<double>& ixupp = (node == -1) ? *currIxuppParent : *currIxuppChild;
   const DenseVector<double>& xlow = (node == -1) ? *currxlowParent : *currxlowChild;
   const DenseVector<double>& xupp = (node == -1) ? *currxuppParent : *currxuppChild;

   /* after finding all candidates - fix them */
   int n_fixed = 0;
   for( unsigned int i = 0; i < fixing_candidates.size(); ++i )
   {
      if( fixing_candidates[i] == 0 )
         continue;

      const double obj_coeff = objective[i];

      if( PIPSisLT( 0.0, obj_coeff ) )
      {
         if( PIPSisZero( ixlow[i] ) )
            PIPS_MPIabortInfeasible("Duals fixing found unbounded variable! Unbounded or Infeasible!",
               "StochPresolverDualFixing.C", "applyDualFixingNonRoot");
         else if( PIPSisZero(obj_coeff) )
         {
            // TODO : what is small enough here...
            // We want to remove the variable and all constraints it appears in - set variable to something very small
            presolve_data.fixColumn( INDEX(COL, node, i), -1e20 );
         }
         else
         {
            // TODO : maybe postsolve needs a different method here - not sure
            presolve_data.fixColumn( INDEX(COL, node, i), xlow[i] );
         }
      }
      else
      {
         if( PIPSisZero( ixupp[i] ) )
            PIPS_MPIabortInfeasible("Duals fixing found unbounded variable! Unbounded or Infeasible!",
               "StochPresolverDualFixing.C", "applyDualFixingNonRoot");
         else if( PIPSisZero(obj_coeff) )
         {
            // TODO : what is small enough here...
            // We want to remove the variable and all constraints it appears in - set variable to something very small
            presolve_data.fixColumn( INDEX(COL, node, i), 1e20 );
         }
         else
         {
            // TODO : maybe postsolve needs a different method here - not sure
            presolve_data.fixColumn( INDEX(COL, node, i), xupp[i] );
         }
      }
      ++n_fixed;
   }

   return n_fixed;
}
