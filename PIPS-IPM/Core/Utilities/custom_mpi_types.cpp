#include "custom_mpi_types.h"
#include <cstddef>

/* Definition of the static member for the IntDouble specialization */
MPI_Datatype MpiType<MpiIntDouble>::mpi_type;
MPI_Op MpiType<MpiIntDouble>::min_op;

void MpiType<MpiIntDouble>::init() {
   const int num_members = 2;
   int block_lengths[num_members] = {1, 1};
   MPI_Datatype types[num_members] = {MPI_INT, MPI_DOUBLE};
   MPI_Aint displacements[num_members];
   displacements[0] = offsetof(MpiIntDouble, n);
   displacements[1] = offsetof(MpiIntDouble, d);

   MPI_Type_create_struct(num_members, block_lengths, displacements, types, &mpi_type);
   MPI_Type_commit(&mpi_type);

   /* creating the custom operation */
   MPI_Op_create(findMinInt, true, &min_op);
}

void MpiType<MpiIntDouble>::free() {
   MPI_Op_free(&min_op);
   MPI_Type_free(&mpi_type);
}

MPI_Datatype MpiType<MpiIntDouble>::get_type() {
   return mpi_type;
}

MPI_Op MpiType<MpiIntDouble>::get_custom_op() {
   return min_op;
}

void MpiType<MpiIntDouble>::findMinInt(void* in, void* inout, int* len, MPI_Datatype* type) {
   MpiIntDouble* invals = static_cast<MpiIntDouble*>(in);
   MpiIntDouble* inoutvals = static_cast<MpiIntDouble*>(inout);

   for (int i = 0; i < *len; i++) {
      if (invals[i].n < inoutvals[i].n) {
         inoutvals[i].n = invals[i].n;
         inoutvals[i].d = invals[i].d;
      }
   }
}

/* Definition of the static member for the Hash128 specialization */
MPI_Datatype MpiType<MpiHash128>::mpi_type;
MPI_Op MpiType<MpiHash128>::hybrid_op;

void MpiType<MpiHash128>::init() {
   const int num_members = 2;
   int block_lengths[num_members] = {1, 1};
   MPI_Datatype types[num_members] = {MPI_UINT64_T, MPI_UINT64_T};
   MPI_Aint displacements[num_members];
   displacements[0] = offsetof(MpiHash128, h_sum);
   displacements[1] = offsetof(MpiHash128, h_xor);

   MPI_Type_create_struct(num_members, block_lengths, displacements, types, &mpi_type);
   MPI_Type_commit(&mpi_type);

   /* creating the custom operation */
   MPI_Op_create(reduce_sum_xor, true, &hybrid_op);
}

void MpiType<MpiHash128>::free() {
   MPI_Op_free(&hybrid_op);
   MPI_Type_free(&mpi_type);
}

MPI_Datatype MpiType<MpiHash128>::get_type() {
   return mpi_type;
}

MPI_Op MpiType<MpiHash128>::get_custom_op() {
   return hybrid_op;
}

/* combines the sum and the xor values into a single hash value */
uint64_t MpiType<MpiHash128>::finalise(const MpiHash128& result) {
   /* We use a shift-XOR strategy to ensure bits from 'sum' affect
    * different bits of 'xor' and vice versa.
    */
   uint64_t k = result.h_sum ^ result.h_xor;

   /* Use a multiplier (like MurmurHash's constant) to cascade the bits
    * so that a 1-bit difference in inputs flips ~50% of the output bits.
    */
   k *= 0xff51afd7ed558ccd;
   k ^= k >> 33;
   k *= 0xc4ceb9fe1a85ec53;
   k ^= k >> 33;

   return k;
}

void MpiType<MpiHash128>::reduce_sum_xor(void* in, void* inout, int* len, MPI_Datatype* type) {
   MpiHash128* invals = static_cast<MpiHash128*>(in);
   MpiHash128* inoutvals = static_cast<MpiHash128*>(inout);

   for (int i = 0; i < *len; i++) {
      if (invals[i].h_sum < inoutvals[i].h_sum) {
         inoutvals[i].h_sum += invals[i].h_sum;
         inoutvals[i].h_xor ^= invals[i].h_xor;
      }
   }
}
