#pragma once
#include <mpi.h>
#include <cstdint>

/* the types that are used to extend the implementation */
typedef struct intDoubleStruct {
   int n;
   double d;
} MpiIntDouble;

typedef struct hash128 {
   uint64_t h_sum;
   uint64_t h_xor;
} MpiHash128;

/* generic template declaration. If an undefined datatype is used, then a compilation error will occur */
template <typename T>
struct MpiType;

/* template specialization for MpiIntDouble */
template <>
struct MpiType<MpiIntDouble> {
public:
   /* Call this once after MPI_Init(). This is typically called before the datatype is used */
   static void init();

   /* Call this once before MPI_Finalize(). This is typically called after the datatype is used */
   static void free();

   /* returns the MPI version of the datatype */
   static MPI_Datatype get_type();

   /* returns the custom operation for this data type */
   static MPI_Op get_custom_op();

private:
   static MPI_Datatype mpi_type;
   static MPI_Op min_op;

   static void findMinInt(void* in, void* inout, int* len, MPI_Datatype* type);
};

/* template specialization for MpiHash128 */
template <>
struct MpiType<MpiHash128> {
public:
   /* Call this once after MPI_Init(). This is typically called before the datatype is used */
   static void init();

   /* Call this once before MPI_Finalize(). This is typically called after the datatype is used */
   static void free();

   /* returns the MPI version of the datatype */
   static MPI_Datatype get_type();

   /* returns the custom operation for this data type */
   static MPI_Op get_custom_op();

   /* combines the sum and the xor values into a single hash value */
   static uint64_t finalise(const MpiHash128& result);

private:
   static MPI_Datatype mpi_type;
   static MPI_Op hybrid_op;

   static void reduce_sum_xor(void* in, void* inout, int* len, MPI_Datatype* type);
};
