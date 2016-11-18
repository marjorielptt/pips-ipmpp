#!/bin/sh
fn=cb_3.11.bugfix.tgz

name=`tar -tf ${fn} | cut -f1 -d"/" | uniq`
tar -xzf ${fn}
ln -s ${name} ./src

sed -i  "s/\bECHO.linux   = -e/ECHO.linux   =/g" src/Makefile
cd src
patch Makefile -i ../makefile_patch.txt
make
