#ifndef PYOMOPIPS_IO
#define PYOMOPIPS_IO

#include <string>
#include <vector>
#include <limits>
#include <fstream>

#include "../pips_reader.h"

struct PyomoBlock
{
   // todo default dummy costructor

   /* put all necessary data here */
   size_t n_blocks;       /**< total number of blocks */
   size_t block_id = std::numeric_limits<size_t>::max(); /**< id of block */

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
   std::vector<double> c;                 /**< objective coefficients c_i, length : blockID==0? n0:ni */
   std::vector<double> b;                 /**< right hand side of A_i, length: mA */
   std::vector<double> clow;              /**< lower bound of C_i, length: mC */
   std::vector<double> cupp;              /**< upper bound of C_i, length: mC */
   std::vector<int> iclow;            /**< lower bound indicator of C_i, length: mC */
   std::vector<int> icupp;            /**< upper bound indicator of C_i, length: mC */
   std::vector<double> xlow;              /**< lower bound of x_i, length: blockID==0? n0:ni */
   std::vector<double> xupp;              /**< upper bound of x_i, length: blockID==0? n0:ni */
   std::vector<int> ixlow;            /**< lower bound indicator of x_i, length: blockID==0? n0:ni */
   std::vector<int> ixupp;            /**< upper bound indicator of x_i, length: blockID==0? n0:ni */
   std::vector<double> bL;                /**< right hand side of BL, length: mBL */
   std::vector<double> dlow;              /**< lower bound of DL, length: mDL */
   std::vector<double> dupp;              /**< upper bound of DL, length: mDL */
   std::vector<int> idlow;            /**< lower bound indicator of DL, length: mDL */
   std::vector<int> idupp;            /**< upper bound indicator of DL, length: mDL */

   /* Matrices */
   /* Amat */
   std::vector<int> rmA;              /**< row major of A, length: mA+1 */
   std::vector<int> ciA;              /**< column index of A, length: nnzA */
   std::vector<double> valA;              /**< coefficient value of A, length: nnzA */

   /* Bmat */
   std::vector<int> rmB;              /**< row major of B, length: mA+1 */
   std::vector<int> ciB;              /**< column index of B, length: nnzB */
   std::vector<double> valB;              /**< coefficient value of B, length: nnzB */

   /* Cmat */
   std::vector<int> rmC;              /**< row major of C, length: mC+1 */
   std::vector<int> ciC;              /**< column index of C, length: nnzC */
   std::vector<double> valC;              /**< coefficient value of C, length: nnzC */

   /* Dmat */
   std::vector<int> rmD;              /**< row major of D, length: mC+1 */
   std::vector<int> ciD;              /**< column index of D, length: nnzD */
   std::vector<double> valD;              /**< coefficient value of D, length: nnzD */

   /* Blmat */
   std::vector<int> rmBL;             /**< row major of BL, length: mBL */
   std::vector<int> ciBL;             /**< column index of BL, length: nnzBL */
   std::vector<double> valBL;             /**< coefficient value of BL, length: nnzBL */

   /* Dlmat */
   std::vector<int> rmDL;             /**< row major of DL, length: mDL */
   std::vector<int> ciDL;             /**< column index of DL, length: nnzDL */
   std::vector<double> valDL;             /**< coefficient value of DL, length: nnzDL */

   [[nodiscard]] bool isDummyBlock() const
   {
      return block_id == std::numeric_limits<size_t>::max();
   }
   ;
};

// TODO: let also other methods read blocks somehow?
class PyomoReader : pips_reader
{
private:
   std::ofstream logfile;

   std::vector<PyomoBlock> blocks;
   const std::string file_ending;

public:
   PyomoReader(std::string file_name, size_t n_blocks, std::string file_ending = ".txt");
   ~PyomoReader() override;

   std::unique_ptr<DistributedInputTree> read_problem() override;
   void write_solution(PIPSIPMppInterface& solver_instance, const std::string& file_name) const override;

   void check_and_alloc(size_t id);
private:

   /* reads in one block of id previously written to a file filename by the pyomo pips interface (on the pyomo side) */
   bool readBlock(PyomoBlock& block, const std::string& filename, size_t id) const;
   bool readBlockInOrder(PyomoBlock& block, const std::string& filename, size_t id) const;

   [[nodiscard]] static bool checkSuccessRead( bool success, const std::string& type, const std::string&& name, size_t block_id) ;

   bool readCounts(PyomoBlock& block, std::ifstream& file) const;
   bool readCountsInOrder(PyomoBlock& block, std::ifstream& file) const;

   bool readVectors(PyomoBlock& block, std::ifstream& file) const;
   bool readVectorsInOrder(PyomoBlock& block, std::ifstream& file) const;

   bool readMatrices(PyomoBlock& block, std::ifstream& file) const;
   bool readMatricesInOrder(PyomoBlock& block, std::ifstream& file) const;

   template<class T>
   bool findValue(T& vlaue, std::ifstream& file, const std::string&& identifier, bool reset_inputstream = false) const;

   template<class T>
   void convertStringToValue(T& value, const std::string& string) const;

   template<class T>
   bool readVector(std::vector<T>& vec, unsigned int length, std::ifstream& file, const std::string&& identifier,
         const std::string& separator, bool reset_inputstream = false) const;

   bool readMatrix(std::vector<int>& krowM, std::vector<int>& jcolM, std::vector<double>& M, unsigned int rows, unsigned int cols, unsigned int nnzs, std::ifstream& file, const std::string&& identifier,
         const std::string& separator, bool reset_inputstream = false) const;
};

#endif
