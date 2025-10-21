#pragma once

#include <chrono>

class LocalTimer {
public:
   using Clock = std::chrono::steady_clock;

   LocalTimer() : start_(Clock::now()) {}

   void reset() { start_ = Clock::now(); }

   double elapsed() const {
      using namespace std::chrono;
      return duration_cast<duration<double>>(Clock::now() - start_).count();
   }

private:
   Clock::time_point start_;
};