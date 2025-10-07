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
   printf("Here\n");
   MpiIntDouble* invals = static_cast<MpiIntDouble*>(in);
   MpiIntDouble* inoutvals = static_cast<MpiIntDouble*>(inout);

   for (int i = 0; i < *len; i++) {
      if (invals[i].n < inoutvals[i].n) {
         inoutvals[i].n = invals[i].n;
         inoutvals[i].d = invals[i].d;
      }
   }
}
