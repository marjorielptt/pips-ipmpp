#include "StochIndex.hpp"

std::ostream& operator<<(std::ostream& out, const SystemType& system) {
   return out << (system == SystemType::EQUALITY_SYSTEM ? "EQUALITY_SYSTEM" : "INEQUALITY_SYSTEM");
}
