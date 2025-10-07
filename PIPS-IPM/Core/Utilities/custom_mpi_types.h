#pragma once
#include <mpi.h>

/* the types that are used to extend the implementation */
typedef struct intDoubleStruct {
   int n;
   double d;
} MpiIntDouble;

/* creating a constexpr to indicate whether a custom type is being used. */
template<typename T>
constexpr bool is_custom_mpi_type = false;

/* generic template declaration. If an undefined datatype is used, then a compilation error will occur */
template<typename T>
struct MpiType;

template<>
constexpr bool is_custom_mpi_type<MpiIntDouble> = true;

/* template specialization for MpiIntDouble */
template<>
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
