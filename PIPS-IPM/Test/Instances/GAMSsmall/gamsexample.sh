#!/bin/bash

# set default values
debug=false
gams_file="eps"
nblocks="3"
np="1"
scale=""
stepLp=""
presolve="false"
memcheck="false"
pipsdir=build

for i in "$@"
do
case $i in
    -GAMSFILE=*|--GAMSFILE=*)
    gams_file_full="${i#*=}"
    shift # past argument=value
    ;;
    -BLOCKS=*|--BLOCKS=*)
    nblocks="${i#*=}"
    shift # past argument=value
    ;;
    -NP=*|--NP=*)
    np="${i#*=}"
    shift # past argument=value
    ;;
    -SCALE=*|--SCALE=*)
    scale="${i#*=}"
    shift # past argument=value
    ;;
    -STEPLP=*|--STEPLP=*)
    stepLp="${i#*=}"
    shift # past argument=value
    ;;
    -PRESOLVE=*|--PRESOLVE=*)
    presolve="${i#*=}"
    shift # past argument=value
    ;;
    -DEBUG|--DEBUG)
    debug=true
    shift # past argument=value
    ;;
    -MEMCHECK|--MEMCHECK)
    memcheck=true
    shift # past argument=value
    ;;
    -PIPSDIR=*|--PIPSDIR=*)
    pipsdir="${i#*=}"
    shift # past argument=value
    ;;
    *)
          # unknown option
    ;;
esac
done

gams_file=$(basename $gams_file_full)
file_path=$(dirname $gams_file_full)
if [ -f $gams_file_full.gms ]; then
   echo "File $FILE exists."
else
   echo "File $gams_file.gms does not exist. Please give a valid .gms file without the .gms extension. Exiting script."
   exit
fi

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"

cd $file_path
if [ -d "$gams_file" ]; then
   rm -r $gams_file
fi
mkdir $gams_file
if [ -f $file_path/PIPSIPMpp.opt ]; then
   cp $file_path/PIPSIPMpp.opt $gams_file/
fi

cd $gams_file
echo "running GAMS"
gams ../$gams_file --METHOD=PIPS > /dev/null

echo "executing gmschk"
$DIR/../../../../${pipsdir}/gmschk -T -X $nblocks $gams_file.gdx

if [ "${stepLp,,}" = "true" ]; then
  echo "IP_METHOD primal-dual" >> PIPSIPMpp.opt
fi

if [ "${presolve,,}" = "false" ]; then
  echo "PRESOLVE false" >> PIPSIPMpp.opt
fi

if [ "${scale,,}" = "true" ]; then
  echo "SCALER equilibrium" >> PIPSIPMpp.opt
fi

if [ "${debug,,}" = "true" ]; then
  debug="gdb --args"
else
  debug=""
fi

echo "executing PIPS"
if [ "${memcheck,,}" = "true" ]; then
  memcheck="valgrind"
else
  memcheck=""
fi
mpirun -np $np $memcheck $debug $DIR/../../../../${pipsdir}/gmspips $nblocks $gams_file 2>&1 | tee pips.out
