#!/bin/bash

# Usage info
show_help() {
cat << EOF
Usage: docker run -v /path/to/workdir:/workdir -w /workdir pips-ipm [-hm] <command> [args]
   read the GDX file instance, split this using gmschk, then solve this instance using PIPS-IPM++

   -h          display this help and exit
   -m <nprocs> use MPI with "nprocs" number of processors when executing PIPS-IPM++
   -l LIBPATH  the path to libraries for HSL linear solvers. The library must have the name "libcoinhsl.so".
   <command>   either "gmschk", "gmspips" or "mpsgmspips".
   [args]      the arguments to be provided to "gmschk" or "gmspips".

   Example <command> and [args]
   ----------------------------
   Calling "gmschk" to separate an instance specified in "annot_6block.gdx" into 7 block gdx files

      gmschk -T 7 annot_6block.gdx

   Calling "gmspips" to solve the instance "annot_6block.gdx", following the separation of the instance.

      gmspips 7 annot_6block stepLp presolve

   It is possible to supply an MPS file with block annotations provided in a DEC file. The way to solve an
   instance given by an MPS file is as follows:

       mpsgmspips instance.mps instance.dec [args]

   where [args] are the arguments that will be provided to gmspips to solve the instance using PIPS-IPM++.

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

MPIPROCS=0
HSLLIB=""

if [ $# -eq 0 ]; then
   show_help
   exit 0
fi

while getopts hm:l: opt; do
   case $opt in
      h)
         show_help
         exit 0
         ;;
      m)
         MPIPROCS=${OPTARG}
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

if [ $# -lt 1 ]; then
   show_help
   exit 0
fi

COMMAND=$1
shift # moving past the command. The remaining are the arguments for the command
COMMANDARGS=$@

if [[ "$COMMAND" != "gmspips" ]] && [[ "$COMMAND" != "gmschk" ]] && [[ "$COMMAND" != "ctest" ]] && [[ "$COMMAND" != "mpsgmspips" ]]; then
   echo "$COMMAND is not a valid command."
   exit 1
fi

CLEANUP=0
if [[ "$COMMAND" == "mpsgmspips" ]]; then
   # extracting the MPS and DEC files, then removing them from the COMMANDARGS.
   MPSFILE=$1
   shift
   DECFILE=$1
   shift
   COMMANDARGS=$@

   echo "Checking the COMMANDARGS $MPSFILE $DECFILE $COMMANDARGS"

   # calling the script to convert the MPS file to an GDX file, which is then solved using PIPS. This will export the
   # environment variables NBLOCKS (the number of blocks) and INSTANCE (the GDX file name)
   echo
   echo "Converting the MPS and DEC file into a GDX file to be read by PIPS-IPM++"
   . /mps2gms2pips.sh $MPSFILE $DECFILE
   if [[ $? -ne 0 ]]; then
      echo "Error when processing MPS and DEC file. Exiting"
      exit $?
   fi

   # executing GMSCHK to break the GDX file into blocks
   GMSCHKCMD="$GMSCHK -T $NBLOCKS $INSTANCE"
   echo
   echo "Executing $GMSCHKCMD to split the instance into blocks"
   $GMSCHK -T $NBLOCKS $INSTANCE
   echo

   COMMAND=gmspips
   COMMANDARGS="$NBLOCKS $INSTANCE $COMMANDARGS"

   CLEANUP=1
fi

# executing the gmschk to separate the gdx file into multiple blocks
if [[ "$COMMAND" == "gmschk" ]]; then
   EXECCMD=$GMSCHK
elif [[ "$COMMAND" == "gmspips" ]]; then
   if [[ "$HSLLIB" != "" ]]; then
      export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${HSLLIB}
   fi

   if [[ $MPIPROCS -ge 1 ]]; then
      EXECCMD="mpirun -n ${MPIPROCS} ${GMSPIPS}"
   else
      EXECCMD=$GMSPIPS
   fi
elif [[ "$COMMAND" == "ctest" ]]; then
   cd ${PIPSDIR}
   EXECCMD="ctest"
else
   echo "$COMMAND is not a valid command."
   exit 1
fi

# executing the user supplied command
echo "executing: $EXECCMD $COMMANDARGS"
$EXECCMD $COMMANDARGS

# if the command is mpsgmspips, then a clean up of the intermediate files is performed
if [[ $CLEANUP -eq 1 ]]; then
   rm mps2jac_with_dec*
fi
