#!/bin/sh

echo "removing previous installation ..."
rm -rf C* cmake_install.cmake gms* Makefile PIPS-IPM/ pipsipmCallbackExample Utilities/ *.out

if [ $# -ne 1 ]
then
    echo "PIPS install script expects one argument"
    echo "supported arguments: ips and gps"
    echo "EXIT!"
    exit 1
elif [ $1 == "ips" ]
then
    echo "installation mode:" $1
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
      .. 2>&1 | tee cmake_ips.out

    make -j 8 2>&1 | tee make_ips.out

elif [ $1 == "gps" ]
then
    echo "installation mode:" $1
    module purge
    #ml use $PROJECT_chbu25/software/modules
    #ml GAMS MA27/1.0.0-gcc MA57/3.10.0-gps MC30/1.0.0-gcc METIS/4.0.3-gcc
    ml GCC ParaStationMPI Boost imkl CMake
    ml GAMS/34.2.0-cluster MA27/1.0.0-cluster MC30/1.0.0-cluster MA57/3.10.0-cluster METIS/4.0.3-cluster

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

elif [ $1 == "dummy" ]
then
    echo "supported arguments: ips and gps"
    exit 1
else
    echo "unsupported argument: " $1
    echo "supported arguments: ips and gps"
    echo "EXIT!"
    exit 1
fi

