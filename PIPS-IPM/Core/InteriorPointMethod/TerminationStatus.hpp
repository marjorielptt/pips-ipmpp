/* OOQP                                                               *
 * Authors: E. Michael Gertz, Stephen J. Wright                       *
 * (C) 2001 University of Chicago. See Copyright Notification in OOQP */

#include <iostream>

#ifndef TERMINATIONSTATUS_H
#define TERMINATIONSTATUS_H

/// the termination status of a PIPS-IPM++ solve
enum class TerminationStatus {
   SUCCESSFUL_TERMINATION = 0, ///< the solver terminated successfully and an optimal solution is available
   NOT_FINISHED,               ///< the solver terminated without finished solving
   MAX_ITS_EXCEEDED,           ///< the iteration limit has been reached
   TIMELIMIT,                  ///< the time limit has been reached
   INFEASIBLE,                 ///< the solver terminated successfully and concluded that the problem is infeasible
   UNBOUNDED,                  ///< the solver terminated successfully and concluded that the problem is unbounded
   READ_ERROR,                 ///< there was an error setting up the problem
   UNKNOWN,                    ///< the termination status is unknown
   DID_NOT_RUN,                ///< the solver did not actually run
   STOPPED_AFTER_PRESOLVE      ///< the solver stopped after presolve (option STOP_AFTER_PRESOLVE was enabled)
};

/// write the termination status into an output stream
std::ostream& operator<<(std::ostream& os, TerminationStatus status);

#endif
