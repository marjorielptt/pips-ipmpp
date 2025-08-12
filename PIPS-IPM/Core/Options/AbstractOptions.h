/*
 * Options.h
 *
 *  Created on: 03.04.2020
 *      Author: bzfkempk
 */

#ifndef PIPS_IPM_CORE_ABSTRACT_OPTIONS_H_
#define PIPS_IPM_CORE_ABSTRACT_OPTIONS_H_

#include <string>
#include <unordered_map>
#include "Singleton.h"

/**
 * base class for options class.
 */

namespace abstract_options {
int get_int_parameter(const std::string& identifier);
double get_double_parameter(const std::string& identifier);
bool get_bool_parameter(const std::string& identifier);
const std::string& get_string_parameter(const std::string& identifier);

template <typename T>
class Option {
protected:
   std::string name;        ///< name of option
   std::string description; ///< description of option
   T defaultval;            ///< default value of option
   T currentval;            ///< current value of option
   bool valueset;           ///< has an option value be assigned

public:
   Option(const std::string& name_, const std::string& description_, const T& defaultval_)
       : name(name_), description(description_), defaultval(defaultval_), currentval(defaultval_), valueset(false) {}

   Option() = delete;

   const std::string& get_name() const { return name; }

   const std::string& get_description() const { return description; }

   const T& get_default() const { return defaultval; }

   const T& get_value() const { return currentval; }

   bool has_been_set() const { return valueset; }

   void reset() {
      currentval = defaultval;
      valueset = false;
   }

   void set_value(const T& val) {
      currentval = val;
      valueset = false;
   }

   void set_default(const T& val) {
      defaultval = val;
      reset();
   }
};

class AbstractOptions : public Singleton {
private:
   virtual void setDefaults() {};

protected:
   // not thread safe when modified..

   static std::unordered_map<std::string, Option<double>> double_options;
   static std::unordered_map<std::string, Option<int>> int_options;
   static std::unordered_map<std::string, Option<bool>> bool_options;
   static std::unordered_map<std::string, Option<std::string>> string_options;

   template <typename T>
   static void add_parameter(const std::string& identifier, const std::string& description, const T& defaultval);

   /// overwrite default value of parameter, resets current value to default
   template <typename T>
   static void set_parameter_default(const std::string& identifier, const T& newdefaultval);

   friend int get_int_parameter(const std::string& identifier);
   friend double get_double_parameter(const std::string& identifier);
   friend bool get_bool_parameter(const std::string& identifier);
   friend const std::string& get_string_parameter(const std::string& identifier);

   AbstractOptions();
   ~AbstractOptions() override = default;

   static AbstractOptions& get_instance() {
      static AbstractOptions opt;
      return opt;
   }

   static bool is_identifier_unique(const std::string& identifier);
   static bool identifier_exists(const std::string& identifier);
   static void load_options_from_file(const std::string& filename);

   static int get_int_param(const std::string& identifier);
   static double get_double_param(const std::string& identifier);
   static bool get_bool_param(const std::string& identifier);
   static const std::string& get_string_param(const std::string& identifier);

   static void set_int_param(const std::string& param, int value);
   static void set_bool_param(const std::string& param, bool value);
   static void set_double_param(const std::string& param, double value);
   static void set_string_param(const std::string& param, const std::string& value);
};

inline int get_int_parameter(const std::string& identifier) {
   return AbstractOptions::get_instance().get_int_param(identifier);
}

inline bool get_bool_parameter(const std::string& identifier) {
   return AbstractOptions::get_instance().get_bool_param(identifier);
}

inline double get_double_parameter(const std::string& identifier) {
   return AbstractOptions::get_instance().get_double_param(identifier);
}

inline const std::string& get_string_parameter(const std::string& identifier) {
   return AbstractOptions::get_instance().get_string_param(identifier);
}
} // namespace abstract_options

#endif /* PIPS_IPM_CORE_ABSTRACT_OPTIONS_H_ */
