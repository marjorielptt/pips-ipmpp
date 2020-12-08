#!/bin/sh
### install MA60

ml use $OTHERSTAGES
#ml Stages/Devel-2020
ml GCC ParaStationMPI imkl #/5.4.7-1 #/2020.4.304 #imkl/2020.2.254
export LDFLAGS="-L${MKLROOT}/lib/intel64"
export LIBS="-Wl,--no-as-needed -lmkl_gf_ilp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl"

#we assume MA60 is in a tar.gz file
fn=`ls ma60*.tar.gz`
name=`basename ${fn} .tar.gz`
tar -zxvf $fn
ln -s ./${name} ./src

cd src
./configure FFLAGS=-fPIC --prefix=`pwd`
make -j4 install
make check
