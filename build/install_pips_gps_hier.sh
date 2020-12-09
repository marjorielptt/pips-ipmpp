#!/bin/sh  
module purge
ml use $PROJECT_chbu25/software/modules
ml GAMS MA27/1.0.0 MA57/3.10.0 MC30/1.0.0 METIS/4.0.3
ml GCC ParaStationMPI Boost imkl CMake #MUMPS

cmake -DCMAKE_C_COMPILER=mpicc \
      -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_Fortran_COMPILER=mpif90 \
      -DFC=mpif90 \
      -DCMAKE_CXX_FLAGS="-m64 -march=native" \
      -DCMAKE_C_FLAGS="-m64 -march=native" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DWITH_HIERARCHICAL=TRUE -DUSE_MA27=TRUE -DUSE_MA57=FALSE \
      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=OFF \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=FALSE \
      .. 2>&1 | tee cmake_gps.out

#      -DBUILD_GDX_SOURCE=OFF \
#      -DWITH_REDUCED_ACCURACY=ON \
#      -DWITH_MUMPS_LEAF=OFF \


make -j 4 2>&1 | tee make_gps.out

# -DCMAKE_VERBOSE_MAKEFILE=TRUE \
#      -DCMAKE_BUILD_TYPE=DEBUG \
#      -DBUILD_ALL=OFF -DBUILD_PIPS_IPM=ON -DBUILD_PIPS_NLP=ON \
