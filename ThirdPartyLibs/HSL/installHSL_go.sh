#!/bin/sh

fn=coinhsl-2011.12.21-gams.tar.gz
name=`basename ${fn} .tar.gz`
tar -xzf $fn

cd $name
mkdir build_hsl

echo "module purge; module load Stages/Devel-2019a; module load GCC OpenMPI Boost imkl CMake"
module purge
module load Stages/Devel-2019a; module load GCC OpenMPI Boost imkl CMake

./configure --enable-static=yes --enable-shared=no --prefix=`pwd`/build_hsl FC=mpifort F77=mpif77 CC=mpicc CXX=mpicxx FCFLAGS="-fPIC -fopenmp -march=native" FFLAGS="-fPIC -fopenmp -march=native" CFLAGS="-fPIC -fopenmp -march=native" CXXFLAGS="-fPIC -fopenmp -march=native"
make
make install
