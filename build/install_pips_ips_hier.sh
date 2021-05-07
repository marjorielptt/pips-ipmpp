#!/bin/sh
module purge
#ml use $PROJECT_chbu25/software/modules
#ml GAMS MA27/1.0.0-intel MA57/3.10.0-ips MC30/1.0.0-intel METIS/4.0.3-intel
ml Intel ParaStationMPI Boost imkl CMake
ml GAMS/34.2.0-cluster MA27/1.0.0-cluster MC30/1.0.0-cluster MA57/3.10.0-cluster METIS/4.0.3-cluster

ml 2>&1 | tee module_list.out

cmake -DCMAKE_C_COMPILER=icc \
      -DCMAKE_CXX_COMPILER=icpc \
      -DCMAKE_CXX_FLAGS="-xHost" \
      -DCMAKE_C_FLAGS="-xHost" \
      -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \
      -DCMAKE_BUILD_TYPE=RELEASE \
      -DBUILD_SHARED_LIBS=OFF \
      --warn-uninitialized \
      -DCMAKE_VERBOSE_MAKEFILE=FALSE \
      .. 2>&1 | tee cmake_ips_hier.out

make -j 8 2>&1 | tee make_ips_hier.out
