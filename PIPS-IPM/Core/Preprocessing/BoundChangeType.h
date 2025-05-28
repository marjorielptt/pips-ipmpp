#pragma once

#include <iostream>

enum class BoundChangeType { UPPER = 0, LOWER = 1 };

inline std::ostream& operator<<(std::ostream& out, const BoundChangeType type) {
   out << (type == BoundChangeType::UPPER ? "upper" : "lower");
   return out;
}
