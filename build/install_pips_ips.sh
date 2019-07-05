#!/bin/sh  
module purge
module load Intel ParaStationMPI Boost imkl CMake MUMPS

cmake -DCMAKE_C_COMPILER=mpicc \
      -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_Fortran_COMPILER=mpif90 \
      -DFC=mpif90 \
      -DCMAKE_CXX_FLAGS="-xHost" \
      -DCMAKE_C_FLAGS="-xHost" \
      -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_GDX_SOURCE=OFF \
      -DWITH_REDUCED_ACCURACY=ON \
      -DWITH_MUMPS_LEAF=OFF \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=OFF \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=TRUE \
      .. 2>&1 | tee cmake_ips.out

make -j 4 2>&1 | tee make_ips.out

# -DCMAKE_VERBOSE_MAKEFILE=TRUE \
#      -DCMAKE_BUILD_TYPE=DEBUG \
#      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=ON \
