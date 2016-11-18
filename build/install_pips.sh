#!/bin/sh  

cmake -DCMAKE_C_COMPILER=mpicc \
      -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_Fortran_COMPILER=mpif90 \
      -DFC=mpif90 \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=ON \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=TRUE \
      .. 2>&1 | tee cmake.out

make 2>&1 | tee make.out

# -DCMAKE_VERBOSE_MAKEFILE=TRUE \