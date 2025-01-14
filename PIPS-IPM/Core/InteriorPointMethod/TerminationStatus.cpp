//
// Created by nils-christian on 09.06.21.
//
#include "TerminationStatus.hpp"

std::ostream& operator<<(std::ostream& os, TerminationStatus status) {
   switch (status) {
      case TerminationStatus::SUCCESSFUL_TERMINATION:
         os << "SUCCESSFUL TERMINATION";
         break;
      case TerminationStatus::NOT_FINISHED:
         os << "TERMINATION: NOT FINISHED YET";
         break;
      case TerminationStatus::ITERLIMIT:
         os << "TERMINATION: MAXIMUM ITERATIONS REACHED";
         break;
      case TerminationStatus::TIMELIMIT:
         os << "TERMINATION: TIMELIMT REACHED";
         break;
      case TerminationStatus::INFEASIBLE:
         os << "TERMINATION: PROBABLY INFEASIBLE";
         break;
      case TerminationStatus::STALLING:
         os << "TERMINATION: STALLING";
         break;
      case TerminationStatus::NUMERICAL:
         os << "TERMINATION: NUMERICAL";
         break;
      case TerminationStatus::UNKNOWN:
         os << "TERMINATION: STATUS UNKNOWN";
         break;
      case TerminationStatus::DID_NOT_RUN:
         os << "TERMINATION: DID NOT RUN";
         break;
   }
   return os;
}
