#!/bin/bash

# Usage info
show_help() {
cat << EOF
Usage: docker run -v /path/to/workdir:/workdir -w /workdir pips-ipm [-hm] <command> <numblocks> <instance>
   read the GDX file instance, split this using gmschk, then solve this instance using PIPS-IPM++

   -h          display this help and exit
   -m          use MPI when executing PIPS-IPM++
   -l LIBPATH  the path to libraries for HSL linear solvers. The library must have the name "libcoinhsl.so".
   <command>   either "gmschk" or "gmspips".

   Using HSL linear solvers
   ------------------------
   When using HSL linear solvers, it is necessary to add the command similar to "-v /path/to/hsl/lib/:/workdir/lib" to
   the "docker run" call. Then LIBPATH is provided as "/workdir/lib".

   Additionally, an options file named "PIPSIPMpp.opt" must be in "/workdir" and have the following options set to
   enable MA57 as the linear solver:
      LINEAR_LEAF_SOLVER 2 int
      LINEAR_ROOT_SOLVER 2 int
      LINEAR_SUB_ROOT_SOLVER 2 int
EOF
}

PIPSDIR=/pips-ipmpp/build
GMSCHK=${PIPSDIR}/gmschk
GMSPIPS=${PIPSDIR}/gmspips

OPTIND=1

USEMPI=0
HSLLIB=""

if [ $# -eq 0 ]; then
   show_help
   exit 0
fi

while getopts hml: opt; do
   case $opt in
      h)
         show_help
         exit 0
         ;;
      m)
         USEMPI=1
         ;;
      l)
         HSLLIB=${OPTARG}
         ;;
      *)
         show_help >&2
         exit 1
         ;;
   esac
done

shift "$((OPTIND-1))"   # Discard the options and sentinel --

if [ $# -lt 3 ]; then
   show_help
   exit 0
fi

COMMAND=$1
NUMBLOCKS=$2
INSTANCE=$3

if [[ "$COMMAND" != "gmspips" ]] && [[ "$COMMAND" != "gmschk" ]]; then
   echo "$COMMAND is not a valid command."
   exit 1
fi

INSTANCEROOT=$(basename $INSTANCE .gdx)

# executing the gmschk to separate the gdx file into multiple blocks
if [[ "$COMMAND" == "gmschk" ]]; then
   $GMSCHK -T $NUMBLOCKS $INSTANCE
fi

if [[ "$COMMAND" == "gmspips" ]]; then
   if [[ "$HSLLIB" != "" ]]; then
      export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${HSLLIB}
   fi

   if [[ $USEMPI -eq 1 ]]; then
      EXECCMD="mpirun -n $(($NUMBLOCKS - 1)) $GMSPIPS"
   else
      EXECCMD=$GMSPIPS
   fi

   # executing pips on the separated instance
   $EXECCMD $NUMBLOCKS $INSTANCEROOT
fi
