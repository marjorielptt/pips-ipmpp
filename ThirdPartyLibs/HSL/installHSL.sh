#!/bin/sh

fn=coinhsl-2011.12.21-gams.tar.gz
name=`basename ${fn} .tar.gz`
tar -xzf $fn

cd $name
mkdir build_hsl
./configure --enable-static=yes --enable-shared=no --prefix=`pwd`/build_hsl FC=mpif90 F77=mpif77 CC=mpicc CXX=mpicxx FCFLAGS="-fPIC -fopenmp" FFLAGS="-fPIC -fopenmp" CFLAGS="-fPIC -fopenmp" CXXFLAGS="-fPIC -fopenmp"
make
make install
