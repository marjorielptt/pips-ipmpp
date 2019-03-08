#!/bin/sh  
module purge
module load Architecture/KNL
module load GCC ParaStationMPI Boost imkl CMake

cmake -DCMAKE_C_COMPILER=mpicc \
      -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_Fortran_COMPILER=mpif90 \
      -DFC=mpif90 \
      -DCMAKE_CXX_FLAGS="-m64 -march=knl" \
      -DCMAKE_C_FLAGS="-m64 -march=knl" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_GDX_SOURCE=OFF \
      -DWITH_REDUCED_ACCURACY=ON \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=OFF \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=TRUE \
      .. 2>&1 | tee cmake_gps_knl.out

make -j 4 2>&1 | tee make_gps_knl.out
