#!/bin/sh  
module purge
module load GCC ParaStationMPI Boost OpenBLAS CMake Scalasca

SCOREP_WRAPPER=off cmake -DCMAKE_C_COMPILER="scorep-mpicc" \
      -DCMAKE_CXX_COMPILER="scorep-mpicxx" \
      -DCMAKE_Fortran_COMPILER="scorep-mpif90" \
      -DFC="scorep-mpif90" \
      -DCMAKE_BUILD_TYPE=DEBUG \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=OFF\
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=TRUE \
      .. 2>&1 | tee cmake.out


make -j 4 2>&1 | tee make.out

# -DCMAKE_VERBOSE_MAKEFILE=TRUE \
#      -DCMAKE_BUILD_TYPE=RELEASE \
#      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=ON \
