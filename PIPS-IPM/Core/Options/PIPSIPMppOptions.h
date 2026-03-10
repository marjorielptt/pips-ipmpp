/*
 * PIPSIPMppOptions.h
 *
 * Defines options for PIPS-IPM++.
 *
 *  Created on: 03.04.2020
 *      Author: bzfkempk
 */

#ifndef PIPSIPMPPOPTIONS_H_
#define PIPSIPMPPOPTIONS_H_

#include <vector>
#include <string>
#include <unordered_map>
#include <ostream>
#include <limits>

enum SolverType { SOLVER_NONE = 0, SOLVER_MA27 = 1, SOLVER_MA57 = 2, SOLVER_PARDISO = 3, SOLVER_MKL_PARDISO = 4, SOLVER_MUMPS = 5 };

std::ostream& operator<<(std::ostream& os, SolverType solver);

namespace pipsipmpp_options {
bool is_solver_available(SolverType solver);

void set_options(const std::string& opt_file);
void set_option(const std::string& opt_setting);

/// updates some options settings according to other settings that may been set by user
/// should be called after options file has been read
void adjust_options();

/// reset all options to their default value
void reset();

void print_modified_options(std::ostream& out);
void print_options_docu(std::ostream& out);

typedef enum { integer, real, boolean, string } Type;

// when changing this enum, also change category_name in PIPSIPMppOptions.C
// output must be first, misc must be last
typedef enum {
   output = 0,
   presolve,
   postsolve,
   scaling,
   interior_point,
   regularization,
   schur_complement,
   outer_solve,
   inner_solve,
   linear_solver,
   linesearch,
   hierarchical,
   misc
} Category;

template <typename T>
class Option {
private:
   void init_minmax();                         ///< set minval and maxval to -/+inf or similar, if T is not a string
   void check_value_valid(const T& val) const; ///< check whether val is valid for option, throws runtime_exception if not
protected:
   std::string name;                                    ///< name of option
   std::string description;                             ///< description of option
   Category category;                                   ///< option category
   T defaultval;                                        ///< default value of option
   T currentval;                                        ///< current value of option
   bool valueset;                                       ///< has an option value be assigned
   T minval;                                            ///< minimal value of option, if not string-valued
   T maxval;                                            ///< maximal value of option, if not string-valued
   std::vector<std::pair<T, std::string>> possiblevals; ///< possible values for an enumerated option, with description

public:
   Option(const std::string& name_, const std::string& description_, Category category_, const T& defaultval_,
         const std::vector<std::pair<T, std::string>>& possiblevals_ = std::vector<std::pair<T, std::string>>())
       : name(name_), description(description_), category(category_), defaultval(defaultval_), currentval(defaultval_), valueset(false),
         possiblevals(possiblevals_) {
      init_minmax();
   }

   Option(const std::string& name_, const std::string& description_, Category category_, const T& defaultval_, const T& minval_, const T& maxval_)
       : name(name_), description(description_), category(category_), defaultval(defaultval_), currentval(defaultval_), valueset(false),
         minval(minval_), maxval(maxval_) {
      check_value_valid(defaultval);
   }

   Option() = delete;

   const std::string& get_name() const { return name; }

   const std::string& get_description() const { return description; }

   Category get_category() const { return category; }

   const std::vector<std::pair<T, std::string>>& get_possible_values() const { return possiblevals; }

   std::pair<T, T> get_allowed_range() const { return {minval, maxval}; }

   const T& get_default() const { return defaultval; }

   const T& get_value() const { return currentval; }

   bool has_been_set() const { return valueset; }

   void reset() {
      currentval = defaultval;
      valueset = false;
   }

   void set_value(const T& val) {
      check_value_valid(val);
      currentval = val;
      valueset = true;
   }

   void set_default(const T& val) {
      check_value_valid(val);
      defaultval = val;
      reset();
   }
};

class PIPSIPMppOptions {

protected:
   static std::unordered_map<std::string, Option<double>> double_options;
   static std::unordered_map<std::string, Option<int>> int_options;
   static std::unordered_map<std::string, Option<bool>> bool_options;
   static std::unordered_map<std::string, Option<std::string>> string_options;

   /// add parameter, possibly with list of possible values
   template <typename T>
   static void add_parameter(Category category, const std::string& identifier, const std::string& description, const T& defaultval,
         const std::vector<std::pair<T, std::string>>& possiblevals = std::vector<std::pair<T, std::string>>());

   /// add parameter, possibly with bounds on possible values; not available for string and bool
   template <typename T>
   static void add_parameter(Category category, const std::string& identifier, const std::string& description, const T& defaultval, const T& minval,
         const T& maxval = std::numeric_limits<T>::has_infinity ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max());

   /// overwrite default value of parameter, resets current value to default
   template <typename T>
   static void set_parameter_default(const std::string& identifier, const T& newdefaultval);

private:
   template <typename T>
   friend void set_parameter(const std::string& identifier, const T& value);
   template <typename T>
   friend const Option<T>& get_option(const std::string& identifier);
   friend void set_options(const std::string& opt_file);
   friend void set_option(const std::string& opt_setting);
   friend void adjust_options();
   friend void reset();
   friend void print_modified_options(std::ostream& out);
   friend void print_options_docu(std::ostream& out);

   PIPSIPMppOptions();
   ~PIPSIPMppOptions() = default;
   PIPSIPMppOptions(PIPSIPMppOptions const&) = delete;
   void operator=(PIPSIPMppOptions const&) = delete;

   void add_parameters();
   static void adjust_options();
   static void reset();

   static PIPSIPMppOptions& getInstance() {
      static PIPSIPMppOptions opt;
      return opt;
   }
   template <typename T>
   static Option<T>& get_param(const std::string& identifier);
   template <typename T>
   static void set_param(const std::string& identifier, const T& value);
   template <typename T>
   static void set_param_if_unset(const std::string& identifier, const T& value) {
      Option<T>& option = get_param<T>(identifier);
      if (!option.has_been_set() && option.get_value() != value)
         option.set_value(value);
   }

   static bool is_identifier_unique(const std::string& identifier);
   static bool identifier_exists(const std::string& identifier, Type& type);
   static void load_options_from_file(const std::string& filename);
   static void load_option_from_line(const std::string& line);
   static void print_modified_options(std::ostream& out);
   static void print_options_docu(std::ostream& out);
};

template <typename T>
inline void set_parameter(const std::string& identifier, const T& value) {
   PIPSIPMppOptions::getInstance().set_param(identifier, value);
}
inline void set_parameter(const std::string& identifier, const char* value) {
   set_parameter(identifier, std::string(value));
}
inline void set_int_parameter(const std::string& identifier, int value) {
   set_parameter(identifier, value);
}
inline void set_double_parameter(const std::string& identifier, double value) {
   set_parameter(identifier, value);
}
inline void set_bool_parameter(const std::string& identifier, bool value) {
   set_parameter(identifier, value);
}
inline void set_string_parameter(const std::string& identifier, const std::string& value) {
   set_parameter(identifier, value);
}

template <typename T>
inline const Option<T>& get_option(const std::string& identifier) {
   return PIPSIPMppOptions::getInstance().get_param<T>(identifier);
}
template <typename T>
inline const T& get_parameter(const std::string& identifier) {
   return get_option<T>(identifier).get_value();
}
inline int get_int_parameter(const std::string& identifier) {
   return get_option<int>(identifier).get_value();
}
inline double get_double_parameter(const std::string& identifier) {
   return get_option<double>(identifier).get_value();
}
inline bool get_bool_parameter(const std::string& identifier) {
   return get_option<bool>(identifier).get_value();
}
inline const std::string& get_string_parameter(const std::string& identifier) {
   return get_option<std::string>(identifier).get_value();
}
const std::string& get_string_parameter_value_description(const std::string& identifier);
SolverType get_solvertype_parameter(const std::string& identifier);
} // namespace pipsipmpp_options

#endif /* PIPSIPMPPOPTIONS_H_ */
