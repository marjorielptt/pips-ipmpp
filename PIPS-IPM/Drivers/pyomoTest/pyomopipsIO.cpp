#include "pyomopipsIO.h"
#include "DistributedInputTree.h"
#include "../../Core/Interface/PIPSIPMppInterface.hpp"

#include <cassert>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <utility>

extern "C" typedef int (*FNNZ)(void*, int id, int* nnz);
/* Row-major format */
extern "C" typedef int (*FMAT)(void*, int id, int* krowM, int* jcolM, double* M);

extern "C" typedef int (*FVEC)(void*, int id, double* vec, int len);

PyomoReader* global_reader{};
size_t global_n_blocks;
const std::vector<PyomoBlock>* global_blocks;

extern "C" {

/* callbacks for problem sizes m rows and n columns */
int n_cols(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.n_coli;
   return 0;
}

int m_eq(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.mA;
   return 0;
}

int m_ineq(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.mC;
   return 0;
}

int m_eq_link(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.mBL;
   return 0;
}

int m_ineq_link(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.mDL;
   return 0;
}

/* callbacks for non-zeros in matrices - stage1 is linking variables stage two is non-linking vars */
int nnz_mat_eq_stage1(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.nnzA;
   return 0;
}


int nnz_mat_ineq_stage1(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.nnzC;
   return 0;
}

int nnz_mat_eq_stage2(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.nnzB;
   return 0;
}


int nnz_mat_ineq_stage2(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.nnzD;
   return 0;
}

int nnz_mat_eq_link(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.nnzBL;
   return 0;
}

int nnz_mat_ineq_link(void*, int id, int* nnz)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   *nnz = block.nnzDL;
   return 0;
}

/* callbacks for vectors b, xlow, xupp, ixlow, ixupp, clow, cupp, iclow, icupp, obj */
int vec_b(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.b.begin(), block.b.end(), vec);
   return 0;
}

int vec_b_link(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.bL.begin(), block.bL.end(), vec);
   return 0;
}

int vec_cupp(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.cupp.begin(), block.cupp.end(), vec);
   return 0;
}

int vec_cupp_link(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.dupp.begin(), block.dupp.end(), vec);
   return 0;
}

int vec_icupp(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.icupp.begin(), block.icupp.end(), vec);
   return 0;
}

int vec_icupp_link(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.idupp.begin(), block.idupp.end(), vec);
   return 0;
}

int vec_clow(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.clow.begin(), block.clow.end(), vec);
   return 0;
}

int vec_clow_link(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.dlow.begin(), block.dlow.end(), vec);
   return 0;
}

int vec_iclow(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.iclow.begin(), block.iclow.end(), vec);
   return 0;
}

int vec_iclow_link(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.idlow.begin(), block.idlow.end(), vec);
   return 0;
}

int vec_obj(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.c.begin(), block.c.end(), vec);
   return 0;
}

int vec_xlow(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.xlow.begin(), block.xlow.end(), vec);
   return 0;
}

int vec_ixlow(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.ixlow.begin(), block.ixlow.end(), vec);
   return 0;
}

int vec_xupp(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.xupp.begin(), block.xupp.end(), vec);
   return 0;
}

int vec_ixupp(void*, int id, double* vec, int)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.ixupp.begin(), block.ixupp.end(), vec);
   return 0;
}

/* callbacks for matrices */
int mat_eq_stage1(void*, int id, int* krowM, int* jcolM, double* M)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.ciA.begin(), block.ciA.end(), jcolM);
   std::copy(block.valA.begin(), block.valA.end(), M);
   std::copy(block.rmA.begin(), block.rmA.end(), krowM);
   return 0;
}

int mat_eq_link(void*, int id, int* krowM, int* jcolM, double* M)
{
   assert(0 <= id && id < static_cast<int>(global_n_blocks));
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.rmBL.begin(), block.rmBL.end(), krowM);
   std::copy(block.ciBL.begin(), block.ciBL.end(), jcolM);
   std::copy(block.valBL.begin(), block.valBL.end(), M);
   return 0;
}

int mat_eq_stage2(void*, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.rmB.begin(), block.rmB.end(), krowM);
   std::copy(block.ciB.begin(), block.ciB.end(), jcolM);
   std::copy(block.valB.begin(), block.valB.end(), M);
   return 0;
}

int mat_ineq_stage1(void*, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.rmC.begin(), block.rmC.end(), krowM);
   std::copy(block.ciC.begin(), block.ciC.end(), jcolM);
   std::copy(block.valC.begin(), block.valC.end(), M);
   return 0;
}

int mat_ineq_link(void*, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.rmDL.begin(), block.rmDL.end(), krowM);
   std::copy(block.ciDL.begin(), block.ciDL.end(), jcolM);
   std::copy(block.valDL.begin(), block.valDL.end(), M);
   return 0;
}

int mat_ineq_stage2(void*, int id, int* krowM, int* jcolM, double* M)
{
   assert( 0 <= id && id < static_cast<int>(global_n_blocks) );
   global_reader->check_and_alloc(id);
   const PyomoBlock& block = global_blocks->at(id);

   std::copy(block.rmD.begin(), block.rmD.end(), krowM);
   std::copy(block.ciD.begin(), block.ciD.end(), jcolM);
   std::copy(block.valD.begin(), block.valD.end(), M);
   return 0;
}

/* dummy callbacks for empty vec/nnz/mat */
int nnz_all_zero(void*, int, int* nnz)
{
   *nnz = 0;
   return 0;
}

int vec_all_zero(void*, int, double*, int) {
   return 0;
}

int mat_all_zero(void*, int, int*, int*, double*)
{
   return 0;
}

} /* extern C */


PyomoReader::PyomoReader(std::string file_name, size_t n_blocks, std::string file_ending) : pips_reader(std::move(file_name), n_blocks),
   file_ending(std::move(file_ending))
{
   ::global_blocks = &blocks;
   ::global_n_blocks = n_blocks;
   ::global_reader = this;
   if( my_rank == 0 )
      logfile.open("pyomo_read_log.txt", std::ios_base::out);
}

PyomoReader::~PyomoReader() {
   logfile.close();
}

std::unique_ptr<DistributedInputTree> PyomoReader::read_problem() {
   this->blocks.resize(n_blocks);
   std::fill(blocks.begin(), blocks.end(), PyomoBlock());

   // set callbacks
   /* problem dimensions */
   FNNZ nCall = &n_cols;
   FNNZ myCall = &m_eq;
   FNNZ mzCall = &m_ineq;
   FNNZ mylCall = &m_eq_link;
   FNNZ mzlCall = &m_ineq_link;

   /* non-zeros */
   FNNZ fnnzQ = &nnz_all_zero;
   FNNZ fnnzA = &nnz_mat_eq_stage1;
   FNNZ fnnzB = &nnz_mat_eq_stage2;

   FNNZ fnnzC = &nnz_mat_ineq_stage1;
   FNNZ fnnzD = &nnz_mat_ineq_stage2;

   /* vectors */

   /* objective */
   FVEC fc = &vec_obj;

   /* rhs equalities */
   FVEC fb = &vec_b;

   /* upper lower bound inequalities */
   FVEC fclow = &vec_clow;
   FVEC ficlow = &vec_iclow;

   FVEC fcupp = &vec_cupp;
   FVEC ficupp = &vec_icupp;

   /* bounds variables */
   FVEC fxlow = &vec_xlow;
   FVEC fixlow = &vec_ixlow;

   FVEC fxupp = &vec_xupp;
   FVEC fixupp = &vec_ixupp;

   /* matrices */
   FMAT fQ = &mat_all_zero;
   FMAT fA = &mat_eq_stage1;
   FMAT fB = &mat_eq_stage2;
   FMAT fC = &mat_ineq_stage1;
   FMAT fD = &mat_ineq_stage2;

   /* linking parts of everything */
   /* non-zeros */
   FNNZ fnnzBl = &nnz_mat_eq_link;
   FNNZ fnnzDl = &nnz_mat_ineq_link;

   /* vectors */

   /* rhs equalities */
   FVEC fbl = &vec_b_link;

   /* upper lower bound inequalities */
   FVEC fdllow = &vec_clow_link;
   FVEC fidllow = &vec_iclow_link;

   FVEC fdlupp = &vec_cupp_link;
   FVEC fidlupp = &vec_icupp_link;

   FVEC empty_integrality_type = &vec_all_zero;

   /* matrices */
   FMAT fBl = &mat_eq_link;
   FMAT fDl = &mat_ineq_link;

   //build the problem tree
   std::unique_ptr<DistributedInputTree::DistributedInputNode> data_root = std::make_unique<DistributedInputTree::DistributedInputNode>(
      nullptr, 0,
      nCall, myCall, mylCall, mzCall, mzlCall,
      fQ, fnnzQ, fc,
      fA, fnnzA,
      fB, fnnzB,
      fBl, fnnzBl,
      fb, fbl,
      fC, fnnzC,
      fD, fnnzD,
      fDl, fnnzDl,
      fclow, ficlow, fcupp, ficupp,
      fdllow, fidllow, fdlupp, fidlupp,
      fxlow, fixlow, fxupp, fixupp, empty_integrality_type, false );

   std::unique_ptr<DistributedInputTree> root = std::make_unique<DistributedInputTree>(std::move(data_root));

   for (size_t id = 1; id < n_blocks; id++) {
      std::unique_ptr<DistributedInputTree::DistributedInputNode> data_child = std::make_unique<DistributedInputTree::DistributedInputNode>(
         nullptr, id,
         nCall, myCall, mylCall, mzCall, mzlCall,
         fQ, fnnzQ, fc,
         fA, fnnzA,
         fB, fnnzB,
         fBl, fnnzBl,
         fb, fbl,
         fC, fnnzC,
         fD, fnnzD,
         fDl, fnnzDl,
         fclow, ficlow, fcupp, ficupp,
         fdllow, fidllow, fdlupp, fidlupp,
         fxlow, fixlow, fxupp, fixupp, empty_integrality_type, false);

      root->add_child(std::make_unique<DistributedInputTree>(std::move(data_child)));
   }

   return root;
}

void PyomoReader::check_and_alloc(size_t block_id)
{
   assert(block_id < n_blocks);

   if( this->blocks.at(block_id).isDummyBlock() )
   {
      if( my_rank == 0 )
         logfile << "Start reading block " << block_id << " on rank " << my_rank << "\n";

      const bool success = readBlockInOrder(blocks[block_id], path_to_problem, block_id);
      if (!success)
      {
         if( my_rank == 0 )
            logfile << "Reading of block " << block_id << " on rank " << my_rank << " failed\n";
         std::cerr << "Reading of block " << block_id << " on rank " << my_rank << " failed\n";
         std::cerr << "Aborting ...\n";

         PIPS_MPIabortFatal(MPI_COMM_WORLD, "Could not read problem properly", "pipsipmPyomo.cpp", "check_and_alloc");
      } else {
         if(my_rank == 0)
            logfile << "Reading of block " << block_id << " on rank " << my_rank << " successful\n";
      }
   }
};


bool PyomoReader::readBlockInOrder(PyomoBlock& block, const std::string& filename, size_t id) const
{
   assert(id < n_blocks);
   const std::string filename_block = filename + std::to_string(id) + file_ending;

   std::ifstream ifile;
   ifile.open(filename_block);

   if( !ifile.is_open() )
   {
      std::cerr << "Could not open file " << filename << " for block of id " << id << "\n";
      return false;
   }

   block.n_blocks = n_blocks;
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

bool PyomoReader::readBlock(PyomoBlock& block, const std::string& filename, size_t id) const
{
   assert(id < n_blocks);

   const std::string filename_block = filename + std::to_string(id) + file_ending;

   std::ifstream ifile;
   ifile.open(filename_block);

   if( !ifile.is_open() )
   {
      std::cerr << "Could not open file " << filename << " for block of id " << id << "\n";
      return false;
   }

   block.n_blocks = n_blocks;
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
   const size_t block_id = block.block_id;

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
   const size_t block_id = block.block_id;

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

   const size_t block_id = block.block_id;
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

   const size_t block_id = block.block_id;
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
   const size_t block_id = block.block_id;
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
   const size_t block_id = block.block_id;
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
      if( line == identifier  )
      {
         std::getline(file, line);

         convertStringToValue(value, line);
         return true;
      }
   }

   std::cerr << "Error while reading constant " << identifier << "\n";
   std::cerr << "\tCould not find identifier in file\n";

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
      if( line == identifier )
      {
         std::getline(file, line);

         /* extract all elements from the separated string */
         unsigned int pos = 0;
         unsigned int n_found = 0;
         std::string token;

         while( ((pos = line.find(separator))) != std::string::npos && (!line.empty()) )
         {
            if( n_found >= vec.size() )
            {
               std::cerr << "Error while reading vector " << identifier << " of length " << length << "\n";
               std::cerr << "\tFound more entries than expected" << "\n";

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
            std::cerr << "Error while reading vector " << identifier << " of length " << length << "\n";
            std::cerr << "\tCound not find enough entries - only found " << n_found << "\n";
            return false;
         }
      }
   }

   std::cerr << "Error while reading vector " << identifier << " of length " << length << "\n";
   std::cerr << "\tCould not find identifier in file" << "\n";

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

   if( krowM[rows] != static_cast<int>(nnzs) )
   {
      std::cerr << "CSR invalid - rowPrt[rows] = " << krowM[rows] << " != #nonzeros = " << nnzs << std::endl;
      is_valid = false;
   }

   if( !std::is_sorted(krowM.begin(), krowM.end()) )
   {
      std::cerr << "CSR invalid - rowPrt is not ascending!" << std::endl;
      is_valid = false;
   }

   for( size_t i = 0; i < nnzs; i++ )
   {
      if( jcolM[i] < 0 )
      {
         std::cerr << "CSR invalid - cols[" << i << "] = " << jcolM[i] << " < 0!" << std::endl;
         is_valid = false;
      }

      if( jcolM[i] >= static_cast<int>(cols) )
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
   value = std::stoi(string);
}

template <>
void PyomoReader::convertStringToValue<double>(double& value, const std::string& string) const
{
   value = std::stof(string);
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

bool PyomoReader::checkSuccessRead( bool success, const std::string& type, const std::string&& name, size_t block_id)
{
   if( !success )
      std::cerr << "Error while reading " << type << " " << name << " in block " << block_id << "\n";
   return success;
}

void PyomoReader::write_solution(PIPSIPMppInterface& solver_instance, const std::string& file_name) const {

   if (solver_instance.termination_status() != TerminationStatus::SUCCESSFUL_TERMINATION) {
      if (my_rank == 0) {
         std::cout << "Not printing solution even though requested - PIPSIPMpp did not terminate successfully\n";
      }
      return;
   }

   /// get objective
   const double objective = solver_instance.getObjective();

   /// gather primal residuals and abs errors
   std::vector<double> primal_resids_eq = solver_instance.gatherPrimalResidsEQ();
   std::vector<double> primal_resids_ineq_up = solver_instance.gatherPrimalResidsIneqUp();
   std::vector<double> primal_resids_ineq_low = solver_instance.gatherPrimalResidsIneqLow();

   /// gather dual residuals and errors
   std::vector<double> dual_resids = solver_instance.gatherDualResids();

   /// gather primal solution
   std::vector<double> x_vals = solver_instance.gatherPrimalSolution();

   /// gather dual solution
   std::vector<double> eq_duals = solver_instance.gatherDualSolutionEq();
   std::vector<double> ineq_duals = solver_instance.gatherDualSolutionIneq();

   /* reduced costs */
   std::vector<double> vars_duals = solver_instance.gatherDualSolutionVarBounds();

   /// gather slacks
   std::vector<double> slacks_ineq_up = solver_instance.gatherSlacksInequalityUp();
   std::vector<double> slacks_ineq_low = solver_instance.gatherSlacksInequalityLow();
   std::vector<double> slacks_vars_up = solver_instance.gatherSlacksVarsUp();
   std::vector<double> slacks_vars_low = solver_instance.gatherSlacksVarsLow();

   std::vector<unsigned int> col_block_lengths(n_blocks);
   std::vector<unsigned int> rowA_block_lengths(n_blocks + 1);
   std::vector<unsigned int> rowC_block_lengths(n_blocks + 1);
   solver_instance.allgatherBlocksizes(col_block_lengths, rowA_block_lengths, rowC_block_lengths);

   /// write solution
   if(PIPS_MPIgetRank() == 0 )
   {
      assert(std::accumulate(col_block_lengths.begin(), col_block_lengths.end(), decltype(col_block_lengths)::value_type(0)) == x_vals.size());
      assert(std::accumulate(rowA_block_lengths.begin(), rowA_block_lengths.end(), decltype(rowA_block_lengths)::value_type(0)) == eq_duals.size());
      assert(std::accumulate(rowC_block_lengths.begin(), rowC_block_lengths.end(), decltype(rowC_block_lengths)::value_type(0)) == ineq_duals.size());
      std::ofstream sol;
      sol.open(file_name);
      if( !sol.is_open() )
      {
         std::cout << "error when trying to create the sol-file pips.sol - cannot write solution\n";
         return;
      }

      auto abs_compare = [](const double a, const double b) { return std::abs(a) < std::abs(b); };

      const double max_res_eq = *std::max_element(primal_resids_eq.begin(), primal_resids_eq.end(), abs_compare);
      const double max_res_inequp = *std::max_element(primal_resids_ineq_up.begin(), primal_resids_ineq_up.end(), abs_compare);
      const double max_res_ineqlow = *std::max_element(primal_resids_ineq_low.begin(), primal_resids_ineq_low.end(), abs_compare);
      const double max_primal_res = std::max( std::max(max_res_eq, max_res_ineqlow), max_res_inequp );

      const double max_dual_res = *std::max_element( dual_resids.begin(), dual_resids.end(), abs_compare);
      const double max_primal_solution = *std::max_element(x_vals.begin(), x_vals.end(), abs_compare);
      const double max_eq_dual = *std::max_element(eq_duals.begin(), eq_duals.end(), abs_compare);
      const double max_ineq_dual = *std::max_element(ineq_duals.begin(), ineq_duals.end(), abs_compare);
      const double max_vars_dual = *std::max_element(vars_duals.begin(), vars_duals.end(), abs_compare);

      const double max_dual = std::max( max_eq_dual, max_ineq_dual );

      const double max_slack_ineq_up = *std::max_element(slacks_ineq_up.begin(), slacks_ineq_up.end(), abs_compare);
      const double max_slack_ineq_low = *std::max_element(slacks_ineq_low.begin(), slacks_ineq_low.end(), abs_compare);
      const double max_slack_vars_up = *std::max_element(slacks_vars_up.begin(), slacks_vars_up.end(), abs_compare);
      const double max_slack_vars_low = *std::max_element(slacks_vars_low.begin(), slacks_vars_low.end(), abs_compare);

      const double max_slack = std::max( std::max(max_slack_ineq_up, max_slack_ineq_low), std::max(max_slack_vars_low, max_slack_vars_up) );

      sol.precision(16);
      sol << "<?xml version = \"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
      sol << "<PIPSsolution version=\"1.0\">\n";
      /// write the header
      sol << "<header\n";
      sol << "   objectiveValue=\"" << objective << "\"\n";
      //   sol <<    solutionStatusValue="1"
      //      primalFeasible="1"
      //            dualFeasible="1"
      //   sol << "   ipmInterations=\"" << iter << "\"\n";
      sol << "/>\n";

      /// write the quality part
      sol << "<quality\n";
      //           epRHS="9.9999999999999995e-07"
      //           epOpt="9.9999999999999995e-07"
      //   sol << "   maxPrimalInfeas=\"" << max_primal_res << "\"\n";
      //   sol << "   maxDualInfeas=\"" << max_dual_res << "\"\n";
      sol << "   maxPrimalResidual=\"" << max_primal_res << "\"\n";
      sol << "   maxDualResidual=\"" << max_dual_res << "\"\n";
      sol << "   maxX=\"" << max_primal_solution << "\"\n";
      sol << "   maxPi=\"" << max_dual << "\"\n";
      sol << "   maxSlack=\"" << max_slack << "\"\n";
      sol << "   maxRedCost=\"" << max_vars_dual << "\"\n";
      sol << "/>\n";

      /// write all constraints
      sol << "<linearConstraints>\n";


      /// equality constraints
      unsigned int offset = 0;
      for( unsigned int block = 0; block < rowA_block_lengths.size(); ++block )
      {
         /* 0 to n block */
         if(block != n_blocks)
         {
            for( unsigned int i = 0; i < rowA_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"eq_b" << block << "_" << i << "\" slack=\"" << primal_resids_eq[offset] << "\" dual=\"" << eq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
            /* linking block */
         else
         {
            for( unsigned int i = 0; i < rowA_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"eq_bl" << "_" << i << "\" slack=\"" << primal_resids_eq[offset] << "\" dual=\"" << eq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
      }
      assert( offset == eq_duals.size() );

      /// inequality constraints
      offset = 0;
      for( unsigned int block = 0; block < rowC_block_lengths.size(); ++block )
      {
         /* 0 to n block */
         if(block != n_blocks)
         {
            for( unsigned int i = 0; i < rowC_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"ineq_b" << block << "_" << i << "\" slack_lower=\"" << slacks_ineq_low[offset] << "\" slack_upper=\"" <<
                   slacks_ineq_up[offset] << "\" dual=\"" << ineq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
            /* linking block */
         else
         {
            for( unsigned int i = 0; i < rowC_block_lengths[block]; ++i )
            {
               sol << "   <constraint name=\"ineq_bl" << "_" << i << "\" slack_lower=\"" << slacks_ineq_low[offset] << "\" slack_upper=\"" <<
                   slacks_ineq_up[offset] << "\" dual=\"" << ineq_duals[offset] << "\"/>\n";
               offset++;
            }
         }
      }
      assert( offset == ineq_duals.size() );
      sol <<  "</linearConstraints>\n";

      /// write out the variables
      sol << "<variables>\n";

      offset = 0;
      for( unsigned int block = 0; block < col_block_lengths.size(); ++block )
      {
         /* 0 to n block */
         for( unsigned int i = 0; i < col_block_lengths[block]; ++i )
         {
            sol << "   <variable name=\"var_b" << block << "_" << i << "\" index=\"" << offset << "\" value=\"" << x_vals[offset] << "\" reducedCost=\"" <<
                vars_duals[offset] << "\"/>\n";
            offset++;
         }
      }
      assert( offset == x_vals.size() );

      sol << "</variables>\n";
      sol << "</PIPSsolution>\n";
      sol.close();

      if (my_rank == 0) {
         std::cout << "Wrote solution to " << file_name << "\n";
      }
   }

}
