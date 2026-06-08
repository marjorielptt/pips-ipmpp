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

/// Linear subsystem solvers
enum SolverType { SOLVER_NONE = 0, SOLVER_MA27 = 1, SOLVER_MA57 = 2, SOLVER_PARDISO = 3, SOLVER_MKL_PARDISO = 4, SOLVER_MUMPS = 5 };

/// write linear subsystem solve enum into an output stream
std::ostream& operator<<(std::ostream& os, SolverType solver);

namespace pipsipmpp_options {

/// get whether the interface to a specified linear subsystem solver has been compiled
bool is_solver_available(SolverType solver);

/// read options from an options file
void set_options(const std::string& opt_file);

/// process a single option setting line (OPT=val)
void set_option(const std::string& opt_setting);

/// updates some options settings according to other settings that may have been set
/// should be called after options file has been read
void adjust_options();

/// reset all options to their default value
void reset();

/// write out all options not set to default
void print_modified_options(std::ostream& out);

/// write out all options that have been set
void print_options_docu(std::ostream& out);

/// option value type
typedef enum { integer, real, boolean, string } Type;

// when changing this enum, also change category_name in PIPSIPMppOptions.C
// output must be first, misc must be last
/// option categories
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

/// an option of template type T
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
   /// constructor for an enumerated option or a non-enumerated option without bounds
   Option(const std::string& name_, const std::string& description_, Category category_, const T& defaultval_,
         const std::vector<std::pair<T, std::string>>& possiblevals_ = std::vector<std::pair<T, std::string>>())
       : name(name_), description(description_), category(category_), defaultval(defaultval_), currentval(defaultval_), valueset(false),
         possiblevals(possiblevals_) {
      init_minmax();
   }

   /// constructor for a non-enumeration option with bounds
   Option(const std::string& name_, const std::string& description_, Category category_, const T& defaultval_, const T& minval_, const T& maxval_)
       : name(name_), description(description_), category(category_), defaultval(defaultval_), currentval(defaultval_), valueset(false),
         minval(minval_), maxval(maxval_) {
      check_value_valid(defaultval);
   }

   Option() = delete;

   /// get name
   const std::string& get_name() const { return name; }

   /// get description
   const std::string& get_description() const { return description; }

   /// get category
   Category get_category() const { return category; }

   /// get possible values of enumerated option; or empty vector if not enumerated
   const std::vector<std::pair<T, std::string>>& get_possible_values() const { return possiblevals; }

   /// get bounds on option value
   std::pair<T, T> get_allowed_range() const { return {minval, maxval}; }

   /// get default value
   const T& get_default() const { return defaultval; }

   /// get current value
   const T& get_value() const { return currentval; }

   /// whether the option has been set (set_value() called)
   bool has_been_set() const { return valueset; }

   /// reset to default value
   void reset() {
      currentval = defaultval;
      valueset = false;
   }

   /// set option value
   void set_value(const T& val) {
      check_value_valid(val);
      currentval = val;
      valueset = true;
   }

   /// set default value
   void set_default(const T& val) {
      check_value_valid(val);
      defaultval = val;
      reset();
   }
};

/// all PIPS-IPM++ options
class PIPSIPMppOptions {

protected:
   static std::unordered_map<std::string, Option<double>> double_options;      ///< double-valued options
   static std::unordered_map<std::string, Option<int>> int_options;            ///< integer-valued options
   static std::unordered_map<std::string, Option<bool>> bool_options;          ///< boolean-valued options
   static std::unordered_map<std::string, Option<std::string>> string_options; ///< string-valued options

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

/// set string-valued option
template <typename T>
inline void set_parameter(const std::string& identifier, const T& value) {
   PIPSIPMppOptions::getInstance().set_param(identifier, value);
}
/// set string-valued option
inline void set_parameter(const std::string& identifier, const char* value) {
   set_parameter(identifier, std::string(value));
}
/// set integer-valued option
inline void set_int_parameter(const std::string& identifier, int value) {
   set_parameter(identifier, value);
}
/// set double-valued option
inline void set_double_parameter(const std::string& identifier, double value) {
   set_parameter(identifier, value);
}
/// set bool-valued option
inline void set_bool_parameter(const std::string& identifier, bool value) {
   set_parameter(identifier, value);
}
/// set string-valued option
inline void set_string_parameter(const std::string& identifier, const std::string& value) {
   set_parameter(identifier, value);
}

/// get option object for option name
template <typename T>
inline const Option<T>& get_option(const std::string& identifier) {
   return PIPSIPMppOptions::getInstance().get_param<T>(identifier);
}
/// get value of option for option name
template <typename T>
inline const T& get_parameter(const std::string& identifier) {
   return get_option<T>(identifier).get_value();
}
/// get value of integer-valued option for option name
inline int get_int_parameter(const std::string& identifier) {
   return get_option<int>(identifier).get_value();
}
/// get value of double-valued option for option name
inline double get_double_parameter(const std::string& identifier) {
   return get_option<double>(identifier).get_value();
}
/// get value of boolean-valued option for option name
inline bool get_bool_parameter(const std::string& identifier) {
   return get_option<bool>(identifier).get_value();
}
/// get value of string-valued option for option name
inline const std::string& get_string_parameter(const std::string& identifier) {
   return get_option<std::string>(identifier).get_value();
}
/// get description for the value that an enumerated string-valued option has been set to
const std::string& get_string_parameter_value_description(const std::string& identifier);
/// get the linear subsystem solver enum value corresponding to the value that an option (given by its name) has been set to
SolverType get_solvertype_parameter(const std::string& identifier);

} // namespace pipsipmpp_options

#endif /* PIPSIPMPPOPTIONS_H_ */
