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

enum SolverType {
   SOLVER_NONE = 0, SOLVER_MA27 = 1, SOLVER_MA57 = 2, SOLVER_PARDISO = 3, SOLVER_MKL_PARDISO = 4, SOLVER_MUMPS = 5
};

enum SolverTypeDense {
   SOLVER_DENSE_SYM_INDEF = 0, SOLVER_DENSE_SYM_INDEF_SADDLE_POINT = 1, SOLVER_DENSE_SYM_PSD = 2
};

std::ostream& operator<<(std::ostream& os, SolverType solver);
std::ostream& operator<<(std::ostream& os, SolverTypeDense solver);


namespace pipsipmpp_options {
   bool is_solver_available(SolverType solver);
   SolverType get_solver_root();
   SolverType get_solver_sub_root();
   SolverType get_solver_leaf();
   SolverTypeDense get_solver_dense();

   void activate_hierarchial_approach();
   void adjust_solver_settings();

   void set_options(const std::string& opt_file);
   void set_int_parameter(const std::string& identifier, int value);
   void set_double_parameter(const std::string& identifier, double value);
   void set_bool_parameter(const std::string& identifier, bool value);
   void set_string_parameter(const std::string& identifier, const std::string& value);
   inline void set_parameter(const std::string& identifier, const int& value)
   {
      set_int_parameter(identifier, value);
   }
   inline void set_parameter(const std::string& identifier, const double& value)
   {
      set_double_parameter(identifier, value);
   }
   inline void set_parameter(const std::string& identifier, const bool& value)
   {
      set_bool_parameter(identifier, value);
   }
   inline void set_parameter(const std::string& identifier, const std::string& value)
   {
      set_string_parameter(identifier, value);
   }

   int get_int_parameter(const std::string& identifier);
   double get_double_parameter(const std::string& identifier);
   bool get_bool_parameter(const std::string& identifier);
   const std::string& get_string_parameter(const std::string& identifier);

   void print_modified_options(std::ostream& out);
   void print_options_docu(std::ostream& out);

   typedef enum {
      integer,
      real,
      boolean,
      string
   } Type;

   template <typename T>
   class Option {
   private:
      void init_minmax();                         ///< set minval and maxval to -/+inf or similar, if T is not a string
      void check_value_valid(const T& val) const; ///< check whether val is valid for option, throws runtime_exception if not
   protected:
      std::string name;        ///< name of option
      std::string description; ///< description of option
      T defaultval;            ///< default value of option
      T currentval;            ///< current value of option
      bool valueset;           ///< has an option value be assigned
      T minval;                ///< minimal value of option, if not string-valued
      T maxval;                ///< maximal value of option, if not string-valued
      std::vector<std::pair<T, std::string>> possiblevals; ///< possible values for an enumerated option, with description

   public:
      Option(const std::string& name_, const std::string& description_, const T& defaultval_,
            const std::vector<std::pair<T, std::string>>& possiblevals_ = std::vector<std::pair<T, std::string>>())
          : name(name_), description(description_), defaultval(defaultval_), currentval(defaultval_), valueset(false), possiblevals(possiblevals_) {
         init_minmax();
      }

      Option(const std::string& name_, const std::string& description_, const T& defaultval_, const T& minval_, const T& maxval_)
          : name(name_), description(description_), defaultval(defaultval_), currentval(defaultval_), valueset(false), minval(minval_),
            maxval(maxval_) {
         check_value_valid(defaultval);
      }

      Option() = delete;

      const std::string& get_name() const { return name; }

      const std::string& get_description() const { return description; }

      std::vector<std::pair<T, std::string>> get_possible_values() const { return possiblevals; }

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
      static void add_parameter(const std::string& identifier, const std::string& description, const T& defaultval,
            const std::vector<std::pair<T, std::string>>& possiblevals = std::vector<std::pair<T, std::string>>());

      /// add parameter, possibly with bounds on possible values; not available for string and bool
      template <typename T>
      static void add_parameter(const std::string& identifier, const std::string& description, const T& defaultval, const T& minval,
            const T& maxval = std::numeric_limits<T>::has_infinity ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max());

      /// overwrite default value of parameter, resets current value to default
      template <typename T>
      static void set_parameter_default(const std::string& identifier, const T& newdefaultval);

   private:
      friend void set_int_parameter(const std::string& identifier, int value);
      friend void set_double_parameter(const std::string& identifier, double value);
      friend void set_bool_parameter(const std::string& identifier, bool value);
      friend void set_string_parameter(const std::string& identifier, const std::string& value);
      friend void set_options(const std::string& opt_file);
      friend void activate_hierarchial_approach();
      friend int get_int_parameter(const std::string& identifier);
      friend double get_double_parameter(const std::string& identifier);
      friend bool get_bool_parameter(const std::string& identifier);
      friend const std::string& get_string_parameter(const std::string& identifier);
      friend void print_modified_options(std::ostream& out);
      friend void print_options_docu(std::ostream& out);

      static PIPSIPMppOptions& getInstance() {
         static PIPSIPMppOptions opt;
         return opt;
      }
      static int get_int_param(const std::string& identifier) ;
      static double get_double_param(const std::string& identifier) ;
      static bool get_bool_param(const std::string& identifier) ;
      static const std::string& get_string_param(const std::string& identifier);

      static void set_int_param(const std::string& param, int value);
      static void set_bool_param(const std::string& param, bool value);
      static void set_double_param(const std::string& param, double value);
      static void set_string_param(const std::string& param, const std::string& value);

      static void setHierarchical();
      void setDefaults();
      static void setPresolveDefaults();

      static bool is_identifier_unique(const std::string& identifier);
      static bool identifier_exists(const std::string& identifier, Type& type);
      static void load_options_from_file(const std::string& filename);
      static void print_modified_options(std::ostream& out);
      static void print_options_docu(std::ostream& out);

      PIPSIPMppOptions();
      ~PIPSIPMppOptions() = default;
      PIPSIPMppOptions(PIPSIPMppOptions const&) = delete;
      void operator=(PIPSIPMppOptions const&) = delete;
   };
}

#endif /* PIPSIPMPPOPTIONS_H_ */
