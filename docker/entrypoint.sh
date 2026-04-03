#!/bin/bash
set -e

PIPSDIR=/pips-ipmpp/build
CONTROLLERDIR=/controller

export GAMS_PATH=$(gamspy show base)

export PATH="$PATH:$GAMS_PATH"

show_help() {
cat << EOF
Usage: docker run -v /path/to/workdir:/workdir -w /workdir pips-ipm <command> [args]
   An interactive shell and command line interface for PIPS-IPM++. The Docker image provides the functionality
   to annotate, split and solve a linear programming instance using PIPS-IPM++.

   <command>   either "interactive" or "cli". Without any command the interactive shell will run by default.

   The help text for the cli or interactive shell is given by running

      "cli --help" or "interactive --help".

   For more information, please visit https://pips-ipmpp.gitlab.io/DOCKER.html.


   Key features
   ------------
   annotate
      creates an annotated GDX file that can be split and solved using PIPS-IPM++. Automatic annotation is
      performed using "pipstools". Instances can be supplied in MPS or GDX format. Annotation can be provided
      using the DEC format. If DEC file is provided, then MPS2GMS (from GAMS) is used to read and annotate the
      instance.

   split
      calls gmschk on the supplied annotated GDX file. The "--block" or "-b" parameter is used to set the number
      of blocks in the annotated GDX file. The "gmschk" parameters can be supplied to the "split" command.

   solve
      calls "gmspips" on the supplied instance. If the instance is specified as a filestem, the it is expected that
      each block is provided in individual GDX files (output from calling the "split" command). If the instance
      is supplied as a GDX file, then the unsplit instance will be solved. The number of blocks must be specified
      by the "--blocks" or "-b" parameter. The "gmspips" parameters can be supplied to the "solve" command.


   Using HSL linear solvers
   ------------------------
   When using HSL linear solvers, it is necessary to add the command similar to "-v /path/to/hsl/lib/:/workdir/lib" to
   the "docker run" call. The LIBPATH, which is /workdir/lib/, can be provided to the "cli solve" command with the
   "--hsl-lib" parameter.

   Additionally, an options file named "PIPSIPMpp.opt" must be in "/workdir" and have the following options set to
   enable MA57 as the linear solver:
      LINEAR_LEAF_SOLVER 2 int
      LINEAR_ROOT_SOLVER 2 int
      LINEAR_SUB_ROOT_SOLVER 2 int
EOF
}

OPTIND=1

if [ $# -eq 0 ]; then
   show_help
   exit 0
fi

while getopts h opt; do
   case $opt in
      h)
         show_help
         exit 0
         ;;
      *)
         show_help >&2
         exit 1
         ;;
   esac
done

shift "$((OPTIND-1))"   # Discard the options and sentinel --

COMMAND=$1

# If the first argument is 'interactive', launch the interactive shell
if [ "$COMMAND" = 'interactive' ]; then
    exec python ${CONTROLLERDIR}/interactive_controller.py

# If the first argument is 'cli', drop 'cli' and pass the rest to the controller
elif [ "$COMMAND" = 'cli' ]; then
    shift
    exec python ${CONTROLLERDIR}/controller.py "$@"

elif [ "$COMMAND" = 'ctest' ]; then
    cd ${PIPSDIR}
    exec ctest

elif [ "$COMMAND" = 'testcontroller' ]; then
    cd ${CONTROLLERDIR}
    pytest testing/

# commands to use gmschk and gmspips directly
elif [[ "$COMMAND" == 'gmschk' ]] || [[ "$COMMAND" == 'gmspips' ]]; then
    shift
    exec ${PIPSDIR}/${COMMAND} "$@"

# Otherwise, just run whatever command was passed (helpful for debugging, like /bin/bash)
else
    exec "$@"
fi
