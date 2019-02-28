#!/bin/sh
echo " "
echo "##### Downloading the third party packages for PIPS-NLP:"
echo " "

fn=metis-4.0.3.tar.gz
echo "### Downloading Metis:"
if wget http://glaros.dtc.umn.edu/gkhome/fetch/sw/metis/OLD/${fn}
then
  echo "### Metis: Download Successful.\n"
else
  echo "### Metis: Download Failed.\n"
  exit 1
fi

name=`basename ${fn} .tar.gz`
tar -zxvf $fn
ln -s ./${name} ./src

#compile metis
cd src

echo "module purge; module load GCC ParaStationMPI Boost imkl CMake"
module purge
module load GCC ParaStationMPI Boost imkl CMake

patch Makefile.in -i ../makefile_patch.txt
sed -i  "s/\bCOPTIONS =/COPTIONS = -O3 -fPIC -march=native /g" Makefile.in
make -j4

#make -j$1


