#!/bin/sh  
module purge
module load Intel ParaStationMPI Boost imkl CMake Scalasca


SCOREP_WRAPPER=off cmake -DCMAKE_C_COMPILER="scorep-mpicc" \
      -DCMAKE_CXX_COMPILER="scorep-mpicxx" \
      -DCMAKE_Fortran_COMPILER="scorep-mpif90" \
      -DFC="scorep-mpif90" \
      -DCMAKE_CXX_FLAGS="-xHost -g" \
      -DCMAKE_C_FLAGS="-xHost -g" \
      -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_GDX_SOURCE=OFF \
      -DWITH_REDUCED_ACCURACY=ON \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=OFF \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=TRUE \
      .. 2>&1 | tee cmake_ips_scorep.out

make -j 4 2>&1 | tee make_ips_scorep.out

# -DCMAKE_VERBOSE_MAKEFILE=TRUE \
#      -DCMAKE_BUILD_TYPE=DEBUG \
#      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=ON \
