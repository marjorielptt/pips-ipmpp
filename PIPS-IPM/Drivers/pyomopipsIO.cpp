#include "pyomopipsIO.h"

#include <assert.h>
#include <sstream>
#include <fstream>
#include <iostream>

// todo id is between 0 and nszenarios
bool PyomoReader::readBlock(PyomoBlock& block, const std::string& filename, int id) const
{
   const std::string file_ending = ".txt";
   const int n_scenarios = 2;

   assert( 0 <= id && id <= n_scenarios );

   const std::string filename_block = "../PIPS-IPM/Drivers/pyomoTest/" + filename + std::to_string(id) + file_ending;

   /* open the file read-only */
   std::ifstream ifile;
   ifile.open(filename_block);

   assert(ifile.is_open());


   block.n_blocks = 2; // TODO maybe n_scenarios + 1?
   block.block_id = id;

   const bool success_counts = readCounts(block, ifile);
   assert(success_counts);

   const bool success_vectors = readVectors(block, ifile);
   assert(success_vectors);

   const bool success_matrices = readMatrices(block, ifile);
   assert(success_matrices);

   return true;
}

bool PyomoReader::readCounts(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;
   /* A */
   success = success && findValue(block.mA, file, "mA");
   success = success && findValue(block.nnzA, file, "nnzA");

   std::cout << "mA: " << block.mA << "\tnnzA: " << block.nnzA << std::endl;
   /* C */
   success = success && findValue(block.mC, file, "mC");
   success = success && findValue(block.nnzC, file, "nnzC");

   std::cout << "mC: " << block.mC << "\tnnzC: " << block.nnzC << std::endl;

   /* Bl */
   success = success && findValue(block.mBL, file, "mBL");
   success = success && findValue(block.nnzBL, file, "nnzBL");

   std::cout << "mBL: " << block.mBL << "\tnnzBL: " << block.nnzBL << std::endl;

   /* Dl */
   success = success && findValue(block.mDL, file, "mDL");
   success = success && findValue(block.nnzDL, file, "nnzDL");

   std::cout << "mDL: " << block.mDL << "\tnnzDL: " << block.nnzDL << std::endl;

   success = success && findValue(block.n_col0, file, "nA");

   /* the 0 block has no B and D matrix and thus also n_coli = 0 */
   if( block.block_id != 0 )
   {
      success = success && findValue(block.nnzB, file, "nnzB");
      success = success && findValue(block.nnzD, file, "nnzD");

      success = success && findValue(block.n_coli, file, "nB");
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

   assert(success);
   success = success && readVector(block.c, len_col, file, "obj", separator);

   assert(success);
   success = success && readVector(block.b, block.mA, file, "b", separator);

   assert(success);
   success = success && readVector(block.clow, block.mC, file, "clow", separator);

   assert(success);
   success = success && readVector(block.cupp, block.mC, file, "cupp", separator);

   assert(success);
   success = success && readVector(block.iclow, block.mC, file, "iclow", separator);

   assert(success);
   success = success && readVector(block.icupp, block.mC, file, "icupp", separator);

   assert(success);
   success = success && readVector(block.xlow, len_col, file, "xlow", separator);

   assert(success);
   success = success && readVector(block.xupp, len_col, file, "xupp", separator);

   assert(success);
   success = success && readVector(block.ixlow, len_col, file, "ixlow", separator);

   assert(success);
   success = success && readVector(block.ixupp, len_col, file, "ixupp", separator);

   assert(success);
      success = success && readVector(block.bL, block.mBL, file, "bL", separator);
      assert(success);

      success = success && readVector(block.dlow, block.mDL, file, "dlow", separator);
      assert(success);

      success = success && readVector(block.dupp, block.mDL, file, "dupp", separator);
      assert(success);

      success = success && readVector(block.idlow, block.mDL, file, "idlow", separator);
      assert(success);

      success = success && readVector(block.idupp, block.mDL, file, "idupp", separator);
      assert(success);

   return success;
}

bool PyomoReader::readMatrices(PyomoBlock& block, std::ifstream& file) const
{
   bool success = true;

   const std::string separator = " ";

   success = success && readMatrix(block.rmA, block.ciA, block.valA, block.mA, block.nnzA, file, "A", separator);
   assert(success);

   if( block.block_id != 0)
   {
      /* Bmat */
      success = success && readMatrix(block.rmB, block.ciB, block.valB, block.mA, block.nnzB, file, "B", separator);
      assert(success);
   }

   /* Cmat */
   success = success && readMatrix(block.rmC, block.ciC, block.valC, block.mC, block.nnzC, file, "C", separator);
   assert(success);

   if( block.block_id != 0 )
   {
      /* Dmat */
      success = success && readMatrix(block.rmD, block.ciD, block.valD, block.mC, block.nnzD, file, "D", separator);
      assert(success);
   }

   /* Blmat */
   success = success && readMatrix(block.rmBL, block.ciBL, block.valBL, block.mBL, block.nnzBL, file, "BL", separator);
   assert(success);

   /* Dlmat */
   success = success && readMatrix(block.rmDL, block.ciDL, block.valDL, block.mDL, block.nnzDL, file, "DL", separator);
   assert(success);

   return success;
}

bool PyomoReader::findValue(int &value, std::ifstream& file, const std::string&& identifier) const
{
   file.seekg(0, std::ios::beg);

   std::string line;
   while( std::getline(file, line) )
   {
      if( line.compare(identifier) == 0  )
      {
         std::getline(file, line);

         value = std::atoi(line.c_str());
         return true;
      }
   }
   return false;
}

bool PyomoReader::findValue(double &value, std::ifstream& file, const std::string&& identifier) const
{
   file.seekg(0, std::ios::beg);

   std::string line;
   while( std::getline(file, line) )
   {
      if( line.compare(identifier) == 0 )
      {
         std::getline(file, line);

         value = std::atof(line.c_str());
         return true;
      }
   }
   return false;
}

bool PyomoReader::readVector(std::vector<int>& vec, unsigned int length, std::ifstream& file, const std::string&& identifier, const std::string& separator) const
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
            token = line.substr(0, pos);
            vec.at(n_found) = std::atoi(token.c_str());
            ++n_found;

            line.erase( 0, pos + separator.length() );
         }

         if( n_found == length )
            return true;
         else
            assert(0 && "Cound not find enough entries..");
      }
   }
   return false;
}

bool PyomoReader::readVector(std::vector<double>& vec, unsigned int length, std::ifstream& file, const std::string&& identifier, const std::string& separator) const
{
   vec.clear();
   vec.resize(length);

   if(length == 0)
      return true;

   file.seekg(0, std::ios::beg);

   std::string line;
   while( std::getline(file, line) )
   {
      if( line.compare(identifier) == 0  )
      {
         std::getline(file, line);

         /* extract all elements from the separated string */
         unsigned int pos = 0;
         unsigned int n_found = 0;
         std::string token;

         while( (pos = line.find(separator)) != std::string::npos && (line.compare("") != 0) )
         {
            token = line.substr(0, pos);

            vec.at(n_found) = std::atof(token.c_str());
            ++n_found;

            line.erase( 0, pos + separator.length() );
         }

         if( n_found == length )
            return true;
         else
            assert(0 && "Could not find enough entries..");
      }
   }
   return false;
}

bool PyomoReader::readMatrix(std::vector<int>& krowM, std::vector<int>& jcolM, std::vector<double>& M, unsigned int rows, unsigned int nnzs,
      std::ifstream& file, const std::string&& identifier, const std::string& separator) const
{
   bool success = true;

   success = success && readVector(krowM, rows + 1, file, "rm" + identifier, separator);
   success = success && readVector(jcolM, nnzs, file, "ci" + identifier, separator);
   success = success && readVector(M, nnzs, file, "val" + identifier, separator);

   return success;
}
