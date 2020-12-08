#!/bin/sh
### install MA57
### Note: if using gcc compilers, running this script may give errors
### like "Reference to unimplemented intrinsic" if g77 is installed.
### Run using F77=gfortran ./installMa57.sh instead.

ml use $OTHERSTAGES
ml Stages/2020
ml GCC ParaStationMPI/5.4.7-1 imkl/2020.2.254
export F77=gfortran

export LDFLAGS="-L${MKLROOT}/lib/intel64"
export LIBS="-Wl,--no-as-needed -lmkl_gf_ilp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl"
#export BLAS_LIBS="-lmkl_gf_ilp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl"

#assume ma57 in tar.gz file
fn=`ls ma57*.tar.gz`
name=`basename ${fn} .tar.gz`
tar -zxvf $fn
ln -s ./${name} ./src

FULLPATH="$( cd "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

cd src
./configure FFLAGS=-fPIC --with-metis=${FULLPATH}/../METIS_4/src/libmetis.a --prefix=`pwd`
#--with-blas=${MKLROOT}/lib/intel64
make clean
make install
make check
