#!/bin/bash

GAMS=gams
MPS2GMS=mps2gms
MPS2JAC=/mps2jac.gms

MPSFILE=$1
DECFILE=$2

# if the first argument is not an MPS file, then we return -1 to indicate to the script to continue running
# PIPS-IPM++ with the gdx file.
if [[ "${MPSFILE#*.}" != "mps" ]] && [[ "${MPSFILE#*.}" != "mps.gz" ]]; then
   return -1
fi

# checking whether the second argument is a DEC file. If not, then PIPS-IPM++ must return with an error.
if [[ ${DECFILE#*.} != "dec" ]] && [[ ${DECFILE#*.} != "dec.gz" ]]; then
   echo "An MPS file can only be used if there is a corresponding DEC file"
   return 1
fi

# executing MPS2GMS to produce a GDX file that with the stage information given be the DEC file.
$MPS2GMS $MPSFILE DEC=$DECFILE GDX=mps2gms_with_dec.gdx

# if there was an error with the MPS2GMS, then we exit
if [[ $? -ne 0 ]]; then
   rm mps2gms_with_dec.* 2> /dev/null
   exit 1
fi

# executing the MPS2JAC script to produce a GDX file that has the Jacobian information. The input file is hard-coded as
# mps2gms_with_dec.gdx and the output file is hard-coded as mps2jac_with_dec.gdx
$GAMS $MPS2JAC

# cleaning up the MPS2GMS and MPS2JAC files
rm mps2gms_with_dec.*
rm mps2jac.lst 2> /dev/null
rm isEmpty.gms 2> /dev/null

if [[ $? -ne 0 ]]; then
   rm mps2jac_with_dec* 2> /dev/null
fi

# identifying the number of blocks in the problem. We first need to identify the section of the DEC file with NBLLOCKS.
# When the section heading if encountered, then the number of blocks is the next read line.
found=0
NBLOCKS=0
while read line; do
   if [[ $found -eq 1 ]]; then
      NBLOCKS=$((line +  1)) # we need to add 1 for the master block.
      break
   fi
   if [[ "$line" == "NBLOCKS" ]]; then
      found=1
   fi
done <$DECFILE

export NBLOCKS=$NBLOCKS
export INSTANCE="mps2jac_with_dec.gdx"
