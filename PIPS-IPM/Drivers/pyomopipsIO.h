#ifndef PYOMOPIPS_IO
#define PYOMOPIPS_IO

#include <stdint.h>
#include <string>

struct PyomoBlock
{
   // todo default dummy costructor

   /* put all necessary data here */
   int n_blocks;          /**< total number of blocks */
   int block_id = -10;    /**< id of block */

   /* Counts */
   int n_col0;            /**< number of variables in block 0 */
   int n_coli;            /**< number of variables in block i iff block_id != -1 */
   int mA;                /**< number of equality constraints fA */
   int mC;                /**< number of inequality constraints fC */
   int mBL;               /**< number of equality linking constraints fBL */
   int mDL;               /**< number of inequality linking constraints fDL */
   int nnzA;              /**< number of nonzeros in fA */
   int nnzB;              /**< number of nonzeros in recourse matrix fB */
   int nnzC;              /**< number of nonzeros in fC */
   int nnzD;              /**< number of nonzeros in recourse matrix fD */
   int nnzBL;             /**< number of nonzeros in fBL */
   int nnzDL;             /**< number of nonzeros in fDL */

   /* Vectors */
   double *c;                 /**< objective coefficients c_i, length : blockID==0? n0:ni */
   double *b;                 /**< right hand side of A_i, length: mA */
   double *clow;              /**< lower bound of C_i, length: mC */
   double *cupp;              /**< upper bound of C_i, length: mC */
   int *iclow;            /**< lower bound indicator of C_i, length: mC */
   int *icupp;            /**< upper bound indicator of C_i, length: mC */
   double *xlow;              /**< lower bound of x_i, length: blockID==0? n0:ni */
   double *xupp;              /**< upper bound of x_i, length: blockID==0? n0:ni */
   int *ixlow;            /**< lower bound indicator of x_i, length: blockID==0? n0:ni */
   int *ixupp;            /**< upper bound indicator of x_i, length: blockID==0? n0:ni */
   double *bL;                /**< right hand side of BL, length: mBL */
   double *dlow;              /**< lower bound of DL, length: mDL */
   double *dupp;              /**< upper bound of DL, length: mDL */
   int *idlow;            /**< lower bound indicator of DL, length: mDL */
   int *idupp;            /**< upper bound indicator of DL, length: mDL */

   /* Matrices */
   /* Amat */
   int *rmA;              /**< row major of A, length: mA+1 */
   int *ciA;              /**< column index of A, length: nnzA */
   double *valA;              /**< coefficient value of A, length: nnzA */

   /* Bmat */
   int *rmB;              /**< row major of B, length: mA+1 */
   int *ciB;              /**< column index of B, length: nnzB */
   double *valB;              /**< coefficient value of B, length: nnzB */

   /* Cmat */
   int *rmC;              /**< row major of C, length: mC+1 */
   int *ciC;              /**< column index of C, length: nnzC */
   double *valC;              /**< coefficient value of C, length: nnzC */

   /* Dmat */
   int *rmD;              /**< row major of D, length: mD+1 */
   int *ciD;              /**< column index of D, length: nnzD */
   double *valD;              /**< coefficient value of D, length: nnzD */

   /* Blmat */
   int *rmBL;             /**< row major of BL, length: (blockID==0? n0:ni)+1 */
   int *ciBL;             /**< column index of BL, length: nnzBL */
   double *valBL;             /**< coefficient value of BL, length: nnzBL */

   /* Dlmat */
   int *rmDL;             /**< row major of DL, length: (blockID==0? n0:ni)+1 */
   int *ciDL;             /**< column index of DL, length: nnzDL */
   double *valDL;             /**< coefficient value of DL, length: nnzDL */

   bool isDummyBlock()
   {
      return block_id == -10;
   }
   ;
};

// TODO: let also other methods read blocks somehow?
class PyomoReader
{
public:
   /* reads in one block of id previously written to a file filename by the pyomo pips interface (on the pyomo side) */
   bool readBlock(PyomoBlock& block, const std::string& filename, int id) const;

};

#endif
