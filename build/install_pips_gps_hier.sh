#!/bin/sh  
module purge
ml use $PROJECT_chbu25/software/modules
ml GAMS MA27/1.0.0-gcc MA57/3.10.0-gps MC30/1.0.0-gcc METIS/4.0.3-gcc
ml GCC ParaStationMPI Boost imkl CMake

ml 2>&1 | tee module_list.out

cmake -DCMAKE_C_COMPILER=gcc \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_CXX_FLAGS="-m64 -march=native" \
      -DCMAKE_C_FLAGS="-m64 -march=native" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=FALSE \
      .. 2>&1 | tee cmake_gps.out

make -j 8 2>&1 | tee make_gps.out
