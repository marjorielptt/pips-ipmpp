#include "pyomopipsIO.h"

#include <assert.h>
#include <sstream>
#include <fstream>
#include <iostream>

PyomoReader::PyomoReader(int n_scenarios, const std::string& file_ending) :
   n_scenarios(n_scenarios), file_ending(file_ending)
{

}
// todo id is between 0 and nszenarios
bool PyomoReader::readBlock(PyomoBlock& block, const std::string& filename, int id) const
{
   assert( 0 <= id && id <= n_scenarios);

   const std::string filename_block = filename + std::to_string(id) + file_ending;

   /* open the file read-only */
   std::ifstream ifile;
   ifile.open(filename_block);

   if( !ifile.is_open() )
   {
      std::cerr << "Could not open file " << filename << " for block of id " << id << std::endl;
      return false;
   }

   block.n_blocks = n_scenarios + 1; // TODO maybe n_scenarios + 1?
   block.block_id = id;

   if( !readCounts(block, ifile) )
   {
      std::cerr << "Error while reading counts for block " << id << " in file " << filename_block << std::endl;
      return false;
   }

   if( !readVectors(block, ifile) )
   {
      std::cerr << "Error while reading vectors for block " << id << " in file " << filename_block << std::endl;
      return false;
   }

   if( !readMatrices(block, ifile) )
   {
      std::cerr << "Error while reading matrices for block " << id << " in file " << filename_block << std::endl;
      return false;
   }

   return true;
}

bool PyomoReader::readCounts(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;
   /* A */
   if( !findValue(block.mA, file, "mA") )
   {
      success = false;
      std::cerr << "Error while reading constant mA in block " << block.block_id << std::endl;
   }
   if( !findValue(block.nnzA, file, "nnzA") )
   {
      success = false;
      std::cerr << "Error while reading constant nnzA in block " << block.block_id << std::endl;
   }

   /* C */
   if( !findValue(block.mC, file, "mC") )
   {
      success = false;
      std::cerr << "Error while reading constant mC in block " << block.block_id << std::endl;
   }
   if( !findValue(block.nnzC, file, "nnzC") )
   {
      success = false;
      std::cerr << "Error while reading constant nnzC in block " << block.block_id << std::endl;
   }

   /* Bl */
   if( !findValue(block.mBL, file, "mBL") )
   {
      success = false;
      std::cerr << "Error while reading constant mBL in block " << block.block_id << std::endl;
   }
   if( !findValue(block.nnzBL, file, "nnzBL") )
   {
      success = false;
      std::cerr << "Error while reading constant nnzBL in block " << block.block_id << std::endl;
   }

   /* Dl */
   if( !findValue(block.mDL, file, "mDL") )
   {
      success = false;
      std::cerr << "Error while reading constant mDL in block " << block.block_id << std::endl;
   }
   if( !findValue(block.nnzDL, file, "nnzDL") )
   {
      success = false;
      std::cerr << "Error while reading constant nnzDL in block " << block.block_id << std::endl;
   }

   if( !findValue(block.n_col0, file, "nA") )
   {
      success = false;
      std::cerr << "Error while reading constant nA in block " << block.block_id << std::endl;
   }

   /* the 0 block has no B and D matrix and thus also n_coli = 0 */
   if( block.block_id != 0 )
   {
      if( !findValue(block.nnzB, file, "nnzB") )
      {
         success = false;
         std::cerr << "Error while reading constant nnzB in block " << block.block_id << std::endl;
      }
      if( !findValue(block.nnzD, file, "nnzD") )
      {
         success = false;
         std::cerr << "Error while reading constant nnzD in block " << block.block_id << std::endl;
      }

      if( !findValue(block.n_coli, file, "nB") )
      {
         success = false;
         std::cerr << "Error while reading constant nB in block " << block.block_id << std::endl;
      }
   }
   else
   {
      block.nnzB = 0;
      block.nnzD = 0;

      block.n_coli = block.n_col0;
   }
   return success;
}

bool PyomoReader::readVectors(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;

   const std::string separator = " ";

   const int len_col = (block.block_id == 0) ? block.n_col0 : block.n_coli;

   if( !readVector<double>(block.c, len_col, file, "obj", separator) )
   {
      std::cerr << "Error while reading vector obj in block " << block.block_id << std::endl;
      success = false;
   }

   if( !readVector<double>(block.b, block.mA, file, "b", separator) )
   {
      std::cerr << "Error while reading vector b in block " << block.block_id << std::endl;
      success = false;
   }

   if( !readVector<double>(block.clow, block.mC, file, "clow", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector clow in block " << block.block_id << std::endl;
   }

   if( !readVector<double>(block.cupp, block.mC, file, "cupp", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector cupp in block " << block.block_id << std::endl;
   }

   if( !readVector<int>(block.iclow, block.mC, file, "iclow", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector iclow in block " << block.block_id << std::endl;
   }

   if( !readVector<int>(block.icupp, block.mC, file, "icupp", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector icupp in block " << block.block_id << std::endl;
   }

   if( !readVector<double>(block.xlow, len_col, file, "xlow", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector xlow in block " << block.block_id << std::endl;
   }

   if( !readVector<double>(block.xupp, len_col, file, "xupp", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector xupp in block " << block.block_id << std::endl;
   }

   if( !readVector<int>(block.ixlow, len_col, file, "ixlow", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector ixlow in block " << block.block_id << std::endl;
   }

   if( !readVector<int>(block.ixupp, len_col, file, "ixupp", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector ixupp in block " << block.block_id << std::endl;
   }

   if( !readVector<double>(block.bL, block.mBL, file, "bL", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector bL in block " << block.block_id << std::endl;
   }

   if( !readVector<double>(block.dlow, block.mDL, file, "dlow", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector dlow in block " << block.block_id << std::endl;
   }

   if( !readVector<double>(block.dupp, block.mDL, file, "dupp", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector dupp in block " << block.block_id << std::endl;
   }

   if( !readVector<int>(block.idlow, block.mDL, file, "idlow", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector idlow in block " << block.block_id << std::endl;
   }

   if( !readVector<int>(block.idupp, block.mDL, file, "idupp", separator) )
   {
      success = false;
      std::cerr << "Error while reading vector idupp in block " << block.block_id << std::endl;
   }

   return success;
}

bool PyomoReader::readMatrices(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;

   const std::string separator = " ";

   if( !readMatrix(block.rmA, block.ciA, block.valA, block.mA, block.nnzA, file, "A", separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix A in block " << block.block_id << std::endl;
   }

   if( block.block_id != 0)
   {
      /* Bmat */
      if( !readMatrix(block.rmB, block.ciB, block.valB, block.mA, block.nnzB, file, "B", separator) )
      {
         success = false;
         std::cerr << "Error while reading matrix B in block " << block.block_id << std::endl;
      }
   }

   /* Cmat */
   if( !readMatrix(block.rmC, block.ciC, block.valC, block.mC, block.nnzC, file, "C", separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix C in block " << block.block_id << std::endl;
   }

   if( block.block_id != 0 )
   {
      /* Dmat */
      if( !readMatrix(block.rmD, block.ciD, block.valD, block.mC, block.nnzD, file, "D", separator) )
      {
         success = false;
         std::cerr << "Error while reading matrix D in block " << block.block_id << std::endl;
      }
   }

   /* Blmat */
   if( !readMatrix(block.rmBL, block.ciBL, block.valBL, block.mBL, block.nnzBL, file, "BL", separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix BL in block " << block.block_id << std::endl;
   }

   /* Dlmat */
   if( !readMatrix(block.rmDL, block.ciDL, block.valDL, block.mDL, block.nnzDL, file, "DL", separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix DL in block " << block.block_id << std::endl;
   }

   return success;
}

template<class T>
bool PyomoReader::findValue(T &value, std::ifstream& file, const std::string&& identifier) const
{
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
bool PyomoReader::readVector(std::vector<T>& vec, unsigned int length, std::ifstream& file, const std::string&& identifier, const std::string& separator) const
{
   vec.clear();
   vec.resize(length);

   if(length == 0)
      return true;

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

         }
      }
   }

   std::cerr << "Error while reading vector " << identifier << " of length " << length << std::endl;
   std::cerr << "\tCould not find identifier in file" << std::endl;

   return false;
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

bool PyomoReader::readMatrix(std::vector<int>& krowM, std::vector<int>& jcolM, std::vector<double>& M, unsigned int rows, unsigned int nnzs,
      std::ifstream& file, const std::string&& identifier, const std::string& separator) const
{
   bool success = true;

   if( !readVector<int>(krowM, rows + 1, file, "rm" + identifier, separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix array rm" << identifier << std::endl;
   }

   if( !readVector<int>(jcolM, nnzs, file, "ci" + identifier, separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix array ci" << identifier << std::endl;
   }

   if( !readVector<double>(M, nnzs, file, "val" + identifier, separator) )
   {
      success = false;
      std::cerr << "Error while reading matrix array val" << identifier << std::endl;
   }

   return success;
}
