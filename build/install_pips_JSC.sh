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
    ml Intel ParaStationMPI Boost imkl CMake
    ml GAMS/35.1.0 MA27/1.0.0 MC30/1.0.0 MA57/3.10.0 METIS/4.0.3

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
    ml Stages/2022
    ml GCC ParaStationMPI Boost imkl CMake
    ml GAMS/37.1.0 MA27/1.0.0 MC30/1.0.0 MA57/3.10.0 METIS/4.0.3
    #Stage 2020: ml imkl/2020.4.304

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



# gps + Scalasca
#export SCOREP_WRAPPER_INSTRUMENTER_FLAGS="--thread=omp"
#SCOREP_WRAPPER=off cmake -DCMAKE_C_COMPILER="scorep-mpicc" \
#      -DCMAKE_CXX_COMPILER="scorep-mpicxx" \
#      -DCMAKE_CXX_FLAGS="-m64 -march=native -g" \
#      -DCMAKE_C_FLAGS="-m64 -march=native -g" \
 
# ii
#cmake -DCMAKE_C_COMPILER=mpiicc \
#      -DCMAKE_CXX_COMPILER=mpiicpc \
#      -DCMAKE_Fortran_COMPILER=mpiifort \
#      -DCMAKE_CXX_FLAGS="-xHost" \
#      -DCMAKE_C_FLAGS="-xHost" \
#      -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \

# ii + Scalasca
#SCOREP_WRAPPER=off cmake -DCMAKE_C_COMPILER="scorep-mpicc" \
#      -DCMAKE_CXX_COMPILER="scorep-mpicxx" \
#      -DCMAKE_Fortran_COMPILER="scorep-mpif90" \
#      -DFC="scorep-mpif90" \
#      -DCMAKE_CXX_FLAGS="-xHost -g" \
#      -DCMAKE_C_FLAGS="-xHost -g" \
#      -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \

# ips + Scalsaca
#SCOREP_WRAPPER=off cmake -DCMAKE_C_COMPILER="scorep-mpicc" \
#      -DCMAKE_CXX_COMPILER="scorep-mpicxx" \
#      -DCMAKE_Fortran_COMPILER="scorep-mpif90" \
#      -DFC="scorep-mpif90" \
#      -DCMAKE_CXX_FLAGS="-xHost -g" \
#      -DCMAKE_C_FLAGS="-xHost -g" \
#     -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \     


# go
#cmake -DCMAKE_C_COMPILER=mpicc \
#      -DCMAKE_CXX_COMPILER=mpicxx \
#      -DCMAKE_Fortran_COMPILER=mpifort \
#      -DFC=mpifort \
#      -DCMAKE_CXX_FLAGS="-m64 -march=native" \
#      -DCMAKE_C_FLAGS="-m64 -march=native" \
      
# io
#cmake -DCMAKE_C_COMPILER=mpicc \
#      -DCMAKE_CXX_COMPILER=mpicxx \
#      -DCMAKE_Fortran_COMPILER=mpifort \
#      -DFC=mpifort \
#      -DCMAKE_CXX_FLAGS="-xHost" \
#      -DCMAKE_C_FLAGS="-xHost" \
#      -DCMAKE_EXE_LINKER_FLAGS="-lifcore -lirc" \

      
