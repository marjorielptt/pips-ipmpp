#include "pyomopipsIO.h"

#include <assert.h>
#include <sstream>
#include <fstream>
#include <iostream>
#include <algorithm>

PyomoReader::PyomoReader(int n_scenarios, const std::string& file_ending) :
   n_scenarios(n_scenarios), file_ending(file_ending)
{

}

bool PyomoReader::readBlockInOrder(PyomoBlock& block, const std::string& filename, int id) const
{
   assert( 0 <= id && id <= n_scenarios);
   const std::string filename_block = filename + std::to_string(id) + file_ending;

   std::ifstream ifile;
   ifile.open(filename_block);

   if( !ifile.is_open() )
   {
      std::cerr << "Could not open file " << filename << " for block of id " << id << std::endl;
      return false;
   }

   block.n_blocks = n_scenarios + 1;
   block.block_id = id;

   if( !checkSuccessRead( readCountsInOrder(block, ifile), "counts", "", id) )
      return false;

   /* reset file to beginning */
   ifile.seekg(0, std::ios::beg);

   if( !checkSuccessRead( readMatricesInOrder(block, ifile), "matrices", "", id) )
      return false;

   if( !checkSuccessRead( readVectorsInOrder(block, ifile), "vectors", "", id) )
      return false;

   ifile.close();

   return true;
}

bool PyomoReader::readBlock(PyomoBlock& block, const std::string& filename, int id) const
{
   assert( 0 <= id && id <= n_scenarios);

   const std::string filename_block = filename + std::to_string(id) + file_ending;

   std::ifstream ifile;
   ifile.open(filename_block);

   if( !ifile.is_open() )
   {
      std::cerr << "Could not open file " << filename << " for block of id " << id << std::endl;
      return false;
   }

   block.n_blocks = n_scenarios + 1; // TODO maybe n_scenarios + 1?
   block.block_id = id;

   if( !checkSuccessRead( readCounts(block, ifile), "counts", "", id) )
      return false;

   if( !checkSuccessRead( readVectors(block, ifile), "vectors", "", id) )
      return false;

   if( !checkSuccessRead( readMatrices(block, ifile), "matrices", "", id) )
      return false;

   return true;
}

bool PyomoReader::readCounts(PyomoBlock& block, std::ifstream& file) const
{
   const std::string type = "constant";
   const int block_id = block.block_id;

   bool success = true;

   success = success && checkSuccessRead( findValue(block.mA, file, "mA"), type, "mA", block_id);
   success = success && checkSuccessRead( findValue(block.nnzA, file, "nnzA"), type, "nnzA", block_id);

   success = success && checkSuccessRead( findValue(block.mC, file, "mC"), type, "mC", block_id);
   success = success && checkSuccessRead( findValue(block.nnzC, file, "nnzC"), type, "nnzC", block_id);

   success = success && checkSuccessRead( findValue(block.mBL, file, "mBL"), type, "mBL", block_id);
   success = success && checkSuccessRead( findValue(block.nnzBL, file, "nnzBL"), type, "nnzBL", block_id);

   success = success && checkSuccessRead( findValue(block.mDL, file, "mDL"), type, "mDL", block_id);
   success = success && checkSuccessRead( findValue(block.nnzDL, file, "nnzDL"), type, "nnzDL", block_id);

   success = success && checkSuccessRead( findValue(block.n_col0, file, "nA"), type, "nA", block_id);

   /* the 0 block has no B and D matrix and thus also n_coli = 0 */
   if( block.block_id != 0 )
   {
      success = success && checkSuccessRead( findValue(block.nnzB, file, "nnzB"), type, "nnzB", block_id);
      success = success && checkSuccessRead( findValue(block.nnzD, file, "nnzD"), type, "nnzD", block_id);
      success = success && checkSuccessRead( findValue(block.n_coli, file, "nB"), type, "nB", block_id);
   }
   else
   {
      block.nnzB = 0;
      block.nnzD = 0;

      block.n_coli = block.n_col0;
   }
   return success;
}

bool PyomoReader::readCountsInOrder(PyomoBlock& block, std::ifstream& file) const
{
   const std::string type = "constant";
   const int block_id = block.block_id;

   bool success = true;

   success = success && checkSuccessRead( findValue(block.nnzA, file, "nnzA", false), type, "nnzA", block_id);
   success = success && checkSuccessRead( findValue(block.mA, file, "mA", false), type, "mA", block_id);
   success = success && checkSuccessRead( findValue(block.n_col0, file, "nA", false), type, "nA", block_id);

   /* the 0 block has no B and D matrix and thus also n_coli = 0 */
   if( block.block_id != 0 )
   {
      success = success && checkSuccessRead( findValue(block.nnzB, file, "nnzB", false), type, "nnzB", block_id);
      success = success && checkSuccessRead( findValue(block.n_coli, file, "nB", false), type, "nB", block_id);
   }
   else
   {
      block.nnzB = 0;
      block.n_coli = block.n_col0;

   }

   success = success && checkSuccessRead( findValue(block.nnzBL, file, "nnzBL", false), type, "nnzBL", block_id);
   success = success && checkSuccessRead( findValue(block.mBL, file, "mBL", false), type, "mBL", block_id);

   success = success && checkSuccessRead( findValue(block.nnzC, file, "nnzC", false), type, "nnzC", block_id);
   success = success && checkSuccessRead( findValue(block.mC, file, "mC", false), type, "mC", block_id);

   if( block.block_id != 0 )
      success = success && checkSuccessRead( findValue(block.nnzD, file, "nnzD", false), type, "nnzD", block_id);
   else
      block.nnzD = 0;

   success = success && checkSuccessRead( findValue(block.nnzDL, file, "nnzDL", false), type, "nnzDL", block_id);
   success = success && checkSuccessRead( findValue(block.mDL, file, "mDL", false), type, "mDL", block_id);

   return success;
}

bool PyomoReader::readVectors(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;

   const std::string type = "vector";
   const std::string separator = " ";

   const int block_id = block.block_id;
   const int len_col = (block.block_id == 0) ? block.n_col0 : block.n_coli;

   success = success && checkSuccessRead( readVector<double>(block.c, len_col, file, "obj", separator), type, "obj", block_id);
   success = success && checkSuccessRead( readVector<double>(block.b, block.mA, file, "b", separator), type, "b", block_id);
   success = success && checkSuccessRead( readVector<double>(block.clow, block.mC, file, "clow", separator), type, "clow", block_id);
   success = success && checkSuccessRead( readVector<double>(block.cupp, block.mC, file, "cupp", separator), type, "cupp", block_id);

   success = success && checkSuccessRead( readVector<int>(block.iclow, block.mC, file, "iclow", separator), type, "iclow", block_id);
   success = success && checkSuccessRead( readVector<int>(block.icupp, block.mC, file, "icupp", separator), type, "icupp", block_id);

   success = success && checkSuccessRead( readVector<double>(block.xlow, len_col, file, "xlow", separator), type, "xlow", block_id);
   success = success && checkSuccessRead( readVector<double>(block.xupp, len_col, file, "xupp", separator), type, "xupp", block_id);

   success = success && checkSuccessRead( readVector<int>(block.ixlow, len_col, file, "ixlow", separator), type, "ixlow", block_id);
   success = success && checkSuccessRead( readVector<int>(block.ixupp, len_col, file, "ixupp", separator), type, "ixupp", block_id);

   success = success && checkSuccessRead( readVector<double>(block.bL, block.mBL, file, "bL", separator), type, "bL", block_id);
   success = success && checkSuccessRead( readVector<double>(block.dlow, block.mDL, file, "dlow", separator), type, "dlow", block_id);
   success = success && checkSuccessRead( readVector<double>(block.dupp, block.mDL, file, "dupp", separator), type, "dupp", block_id);

   success = success && checkSuccessRead( readVector<int>(block.idlow, block.mDL, file, "idlow", separator), type, "idlow", block_id);
   success = success && checkSuccessRead( readVector<int>(block.idupp, block.mDL, file, "idupp", separator), type, "idupp", block_id);

   return success;
}

bool PyomoReader::readVectorsInOrder(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;

   const std::string type = "vector";
   const std::string separator = " ";

   const int block_id = block.block_id;
   const int len_col = (block.block_id == 0) ? block.n_col0 : block.n_coli;

   success = success && checkSuccessRead( readVector<double>(block.b, block.mA, file, "b", separator, false), type, "b", block_id);

   success = success && checkSuccessRead( readVector<double>(block.clow, block.mC, file, "clow", separator, false), type, "clow", block_id);
   success = success && checkSuccessRead( readVector<int>(block.iclow, block.mC, file, "iclow", separator, false), type, "iclow", block_id);

   success = success && checkSuccessRead( readVector<double>(block.cupp, block.mC, file, "cupp", separator, false), type, "cupp", block_id);
   success = success && checkSuccessRead( readVector<int>(block.icupp, block.mC, file, "icupp", separator, false), type, "icupp", block_id);

   success = success && checkSuccessRead( readVector<double>(block.bL, block.mBL, file, "bL", separator, false), type, "bL", block_id);

   success = success && checkSuccessRead( readVector<double>(block.dlow, block.mDL, file, "dlow", separator, false), type, "dlow", block_id);
   success = success && checkSuccessRead( readVector<int>(block.idlow, block.mDL, file, "idlow", separator, false), type, "idlow", block_id);

   success = success && checkSuccessRead( readVector<double>(block.dupp, block.mDL, file, "dupp", separator, false), type, "dupp", block_id);
   success = success && checkSuccessRead( readVector<int>(block.idupp, block.mDL, file, "idupp", separator, false), type, "idupp", block_id);

   success = success && checkSuccessRead( readVector<double>(block.xlow, len_col, file, "xlow", separator, false), type, "xlow", block_id);
   success = success && checkSuccessRead( readVector<int>(block.ixlow, len_col, file, "ixlow", separator, false), type, "ixlow", block_id);

   success = success && checkSuccessRead( readVector<double>(block.xupp, len_col, file, "xupp", separator, false), type, "xupp", block_id);
   success = success && checkSuccessRead( readVector<int>(block.ixupp, len_col, file, "ixupp", separator, false), type, "ixupp", block_id);

   success = success && checkSuccessRead( readVector<double>(block.c, len_col, file, "obj", separator, false), type, "obj", block_id);

   return success;
}

bool PyomoReader::readMatrices(PyomoBlock& block, std::ifstream& file) const
{
   const std::string type = "matrix";
   const int block_id = block.block_id;
   const int nA = block.n_col0;
   const int nB = block.n_coli;

   bool success = true;

   const std::string separator = " ";


   success = success && checkSuccessRead( readMatrix(block.rmA, block.ciA, block.valA, block.mA, nA, block.nnzA, file, "A", separator), type, "A", block_id );

   if( block.block_id != 0)
      success = success && checkSuccessRead( readMatrix(block.rmB, block.ciB, block.valB, block.mA, nB, block.nnzB, file, "B", separator), type, "B", block_id );

   success = success && checkSuccessRead( readMatrix(block.rmC, block.ciC, block.valC, block.mC, nA, block.nnzC, file, "C", separator), type, "C", block_id );

   if( block.block_id != 0 )
      success = success && checkSuccessRead( readMatrix(block.rmD, block.ciD, block.valD, block.mC, nB, block.nnzD, file, "D", separator), type, "D", block_id );

   success = success && checkSuccessRead( readMatrix(block.rmBL, block.ciBL, block.valBL, block.mBL, nB, block.nnzBL, file, "BL", separator), type, "BL", block_id );
   success = success && checkSuccessRead( readMatrix(block.rmDL, block.ciDL, block.valDL, block.mDL, nB, block.nnzDL, file, "DL", separator), type, "DL", block_id );

   return success;
}

bool PyomoReader::readMatricesInOrder(PyomoBlock& block, std::ifstream& file) const
{
   const std::string type = "matrix";
   const int block_id = block.block_id;
   const int nA = block.n_col0;
   const int nB = block.n_coli;

   bool success = true;

   const std::string separator = " ";

   success = success && checkSuccessRead( readMatrix(block.rmA, block.ciA, block.valA, block.mA, nA, block.nnzA, file, "A", separator, false), type, "A", block_id );
   if( block.block_id != 0)
      success = success && checkSuccessRead( readMatrix(block.rmB, block.ciB, block.valB, block.mA, nB, block.nnzB, file, "B", separator, false), type, "B", block_id );
   success = success && checkSuccessRead( readMatrix(block.rmBL, block.ciBL, block.valBL, block.mBL, nB, block.nnzBL, file, "BL", separator, false), type, "BL", block_id );

   success = success && checkSuccessRead( readMatrix(block.rmC, block.ciC, block.valC, block.mC, nA, block.nnzC, file, "C", separator, false), type, "C", block_id );
   if( block.block_id != 0 )
      success = success && checkSuccessRead( readMatrix(block.rmD, block.ciD, block.valD, block.mC, nB, block.nnzD, file, "D", separator, false), type, "D", block_id );
   success = success && checkSuccessRead( readMatrix(block.rmDL, block.ciDL, block.valDL, block.mDL, nB, block.nnzDL, file, "DL", separator, false), type, "DL", block_id );

   return success;
}

template<class T>
bool PyomoReader::findValue(T &value, std::ifstream& file, const std::string&& identifier, bool reset_inputstream) const
{
   if( reset_inputstream )
      file.seekg(0, std::ios::beg);

   std::string line;
   while( std::getline(file, line) )
   {
      if( line.compare(identifier) == 0  )
      {
         std::getline(file, line);

         convertStringToValue(value, line);
         return true;
      }
   }

   std::cerr << "Error while reading constant " << identifier << std::endl;
   std::cerr << "\tCould not find identifier in file" << std::endl;

   return false;
}

template <class T>
bool PyomoReader::readVector(std::vector<T>& vec, unsigned int length, std::ifstream& file,
      const std::string&& identifier, const std::string& separator, bool reset_inputstream) const
{
   vec.clear();
   vec.resize(length);

   if(length == 0)
      return true;

   if( reset_inputstream )
      file.seekg(0, std::ios::beg);

   std::string line;
   while( std::getline(file, line) )
   {
      if( line.compare(identifier) == 0 )
      {

         std::getline(file, line);

         /* extract all elements from the separated string */
         unsigned int pos = 0;
         unsigned int n_found = 0;
         std::string token;

         while( (pos = line.find(separator)) != std::string::npos && (line.compare("") != 0) )
         {
            if( n_found >= vec.size() )
            {
               std::cerr << "Error while reading vector " << identifier << " of length " << length << std::endl;
               std::cerr << "\tFound more entries than expected" << std::endl;

               return false;
            }

            token = line.substr(0, pos);

            T value;
            convertStringToValue(value, token);
            vec.at(n_found) = value;
            ++n_found;

            line.erase( 0, pos + separator.length() );
         }

         if( n_found == length )
            return true;
         else
         {
            std::cerr << "Error while reading vector " << identifier << " of length " << length << std::endl;
            std::cerr << "\tCound not find enough entries - only found " << n_found << std::endl;
            return false;
         }
      }
   }

   std::cerr << "Error while reading vector " << identifier << " of length " << length << std::endl;
   std::cerr << "\tCould not find identifier in file" << std::endl;

   return false;
}

bool isValidCSR( std::vector<int>& krowM, std::vector<int>& jcolM, std::vector<double>& M, unsigned int rows, unsigned int cols, unsigned int nnzs )
{
   bool is_valid = true;

   /// sizes of arrays
   if( krowM.size() != rows + 1 )
   {
      std::cerr << "CSR invalid - rowPrt.size() = " << krowM.size() << " != n_rows + 1 = " << rows + 1 << std::endl;
      is_valid = false;
   }

   if( jcolM.size() != nnzs )
   {
      std::cerr << "CSR invalid - cols.size() = " << jcolM.size() << " != #nonzeros = " << nnzs << std::endl;
      is_valid = false;
   }

   if( M.size() != nnzs )
   {
      std::cerr << "CSR invalid - vals.size() = " << M.size() << " != #nonzeros = " << nnzs << std::endl;
      is_valid = false;
   }

   /// row-pointers begin and end + ascending
   if( krowM[0] != 0 )
   {
      std::cerr << "CSR invalid - rowPrt[0] != 0" << std::endl;
      is_valid = false;
   }

   if( krowM[rows] != nnzs )
   {
      std::cerr << "CSR invalid - rowPrt[rows] = " << krowM[rows] << " != #nonzeros = " << nnzs << std::endl;
      is_valid = false;
   }

   if( !std::is_sorted(krowM.begin(), krowM.end()) )
   {
      std::cerr << "CSR invalid - rowPrt is not ascending!" << std::endl;
      is_valid = false;
   }

   for( int i = 0; i < nnzs; i++ )
   {
      if( jcolM[i] < 0 )
      {
         std::cerr << "CSR invalid - cols[" << i << "] = " << jcolM[i] << " < 0!" << std::endl;
         is_valid = false;
      }

      if( jcolM[i] >= cols )
      {
         std::cerr << "CSR invalid - cols[" << i << "] = " << jcolM[i] << " >= n_cols = " << cols << std::endl;
         is_valid = false;
      }
   }

   return is_valid;
}

template <>
void PyomoReader::convertStringToValue<int>(int& value, const std::string& string) const
{
   value = std::atoi(string.c_str());
}

template <>
void PyomoReader::convertStringToValue<double>(double& value, const std::string& string) const
{
   value = std::atof(string.c_str());
}

bool PyomoReader::readMatrix(std::vector<int>& krowM, std::vector<int>& jcolM, std::vector<double>& M, unsigned int rows, unsigned int cols, unsigned int nnzs,
      std::ifstream& file, const std::string&& identifier, const std::string& separator, bool reset_inputstream) const
{
   const std::string type = "matrix array";
   bool success = true;

   success = success && checkSuccessRead( readVector<double>(M, nnzs, file, "val" + identifier, separator,  reset_inputstream), type, "val" + identifier, -1);
   success = success && checkSuccessRead( readVector<int>(krowM, rows + 1, file, "rm" + identifier, separator, reset_inputstream), type, "rm" + identifier, -1);
   success = success && checkSuccessRead( readVector<int>(jcolM, nnzs, file, "ci" + identifier, separator,  reset_inputstream), type, "ci" + identifier, -1);

   success = success && checkSuccessRead( isValidCSR(krowM, jcolM, M, rows, cols, nnzs), type, "CSR_format_" + identifier, -1);

   return success;
}

bool PyomoReader::checkSuccessRead( bool success, const std::string& type, const std::string&& name, int block_id) const
{
   if( !success )
      std::cerr << "Error while reading " << type << " " << name << " in block " << block_id << std::endl;
   return success;
}
