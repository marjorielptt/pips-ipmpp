/*
 * DistributedOptions.h
 *
 *  Created on: 03.04.2020
 *      Author: bzfkempk
 */

#ifndef PIPS_IPM_CORE_QPSTOCH_STOCHOPTIONS_H_
#define PIPS_IPM_CORE_QPSTOCH_STOCHOPTIONS_H_

#include <vector>
#include <string>
#include <unordered_map>
#include <ostream>

/**
 * The getInstanceMethod must be specified in this BaseClass.
 * Defines default options for StochPIPS.
 */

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

   class PIPSIPMppOptions {

   protected:
      static std::unordered_map<std::string, Option<double>> double_options;
      static std::unordered_map<std::string, Option<int>> int_options;
      static std::unordered_map<std::string, Option<bool>> bool_options;
      static std::unordered_map<std::string, Option<std::string>> string_options;

      template <typename T>
      static void add_parameter(const std::string& identifier, const std::string& description, const T& defaultval);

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
      static bool identifier_exists(const std::string& identifier);
      static void load_options_from_file(const std::string& filename);

      PIPSIPMppOptions();
      ~PIPSIPMppOptions() = default;
      PIPSIPMppOptions(PIPSIPMppOptions const&) = delete;
      void operator=(PIPSIPMppOptions const&) = delete;
   };
}

namespace options = pipsipmpp_options;
namespace abstract_options = pipsipmpp_options;

#endif /* PIPS_IPM_CORE_QPSTOCH_STOCHOPTIONS_H_ */
