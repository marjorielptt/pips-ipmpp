#!/bin/sh

fn=coinhsl-2011.12.21-gams.tar.gz
name=`basename ${fn} .tar.gz`
tar -xzf $fn

cd $name
mkdir build_hsl


echo "module purge; module load Intel ParaStationMPI Boost imkl CMake"
module purge
module load Intel ParaStationMPI Boost imkl CMake

./configure --enable-static=yes --enable-shared=no --prefix=`pwd`/build_hsl FC=mpif90 F77=mpif90 CC=mpicc CXX=mpicxx FCFLAGS="-fPIC -xHost" FFLAGS="-fPIC -qopenmp -xHost" CFLAGS="-fPIC -qopenmp -xHost" CXXFLAGS="-fPIC -qopenmp -xHost"

make
make install
