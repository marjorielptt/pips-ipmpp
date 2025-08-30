#!/bin/sh
set -e

fn=parmetis-4.0.3.tar.gz
if [ ! -f "parmetis-4.0.3.tar.gz" ]; then
  echo " "
  echo "##### Downloading the third party packages for  PIPS-IPM and PIPS-NLP:"
  echo " "

  echo "### Downloading ParMetis:"
  if wget http://glaros.dtc.umn.edu/gkhome/fetch/sw/parmetis/${fn}
  then
    printf "### ParMetis: Download Successful.\n\n"
  else
    printf "### ParMetis: Download Failed.\n\n"
    exit 1
  fi
fi

name=$(basename ${fn} .tar.gz)
tar -zxvf $fn
ln -s "./${name}" ./src

#compile metis
cd src
make config prefix="$PWD/../"
make
make install
cd metis
make config prefix="$PWD/../../"
make
make install
