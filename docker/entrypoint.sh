#!/bin/bash
set -e

PIPSDIR=/pips-ipmpp/build
CONTROLLERDIR=/controller

# If the first argument is 'interactive', launch the interactive shell
if [ "$1" = 'interactive' ]; then
    exec python ${CONTROLLERDIR}/interactive_controller.py

# If the first argument is 'cli', drop 'cli' and pass the rest to the controller
elif [ "$1" = 'cli' ]; then
    shift
    exec python ${CONTROLLERDIR}/controller.py "$@"

elif [ "$1" = 'ctest' ]
    cd ${PIPSDIR}
    exec ctest

elif [ "$1" = 'testcontroller' ]
    cd ${CONTROLLERDIR}
    pytest testing/

# Otherwise, just run whatever command was passed (helpful for debugging, like /bin/bash)
else
    exec "$@"
fi
