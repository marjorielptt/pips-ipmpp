#!/bin/sh  
module purge
module load Architecture/KNL
module load Stages/Devel-2017b
module load GCC ParaStationMPI Boost OpenBLAS CMake

cmake -DCMAKE_C_COMPILER=mpicc \
      -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_Fortran_COMPILER=mpif90 \
      -DFC=mpif90 \
      -DCMAKE_CXX_FLAGS="-march=knl" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=OFF\
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=TRUE \
      .. 2>&1 | tee cmake.out

make -j 4 2>&1 | tee make.out

# -DCMAKE_VERBOSE_MAKEFILE=TRUE \
#      -DCMAKE_BUILD_TYPE=DEBUG \
#      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=ON \
