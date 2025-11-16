#pragma once

#include <functional>

#include "PIPSIPMppOptions.h"

class PipsParameterGuard {
public:
   PipsParameterGuard() = default;

   ~PipsParameterGuard() {
      for (auto& undo : undo_actions_) {
         undo();
      }
   }

   /* Disable copying */
   PipsParameterGuard(const PipsParameterGuard&) = delete;
   PipsParameterGuard& operator=(const PipsParameterGuard&) = delete;

   void set(const std::string& key, bool new_val) {
      bool old_val = pipsipmpp_options::get_bool_parameter(key);
      pipsipmpp_options::set_bool_parameter(key, new_val);
      undo_actions_.emplace_back([key, old_val]() { pipsipmpp_options::set_bool_parameter(key, old_val); });
   }

   void set(const std::string& key, int new_val) {
      int old_val = pipsipmpp_options::get_int_parameter(key);
      pipsipmpp_options::set_int_parameter(key, new_val);
      undo_actions_.emplace_back([key, old_val]() { pipsipmpp_options::set_int_parameter(key, old_val); });
   }

   void set(const std::string& key, double new_val) {
      double old_val = pipsipmpp_options::get_double_parameter(key);
      pipsipmpp_options::set_double_parameter(key, new_val);
      undo_actions_.emplace_back([key, old_val]() { pipsipmpp_options::set_double_parameter(key, old_val); });
   }

private:
   std::vector<std::function<void()>> undo_actions_;
};
