#include "AbstractOptions.h"
#include "pipsdef.h"

#include <fstream>
#include <sstream>

namespace abstract_options {
std::unordered_map<std::string, Option<double>> AbstractOptions::double_options;
std::unordered_map<std::string, Option<int>> AbstractOptions::int_options;
std::unordered_map<std::string, Option<bool>> AbstractOptions::bool_options;
std::unordered_map<std::string, Option<std::string>> AbstractOptions::string_options;

AbstractOptions::AbstractOptions() {
}

template <>
void AbstractOptions::add_parameter(const std::string& identifier, const std::string& description, const int& defaultval) {
   int_options.try_emplace(identifier, identifier, description, defaultval);
}

template <>
void AbstractOptions::add_parameter(const std::string& identifier, const std::string& description, const double& defaultval) {
   double_options.try_emplace(identifier, identifier, description, defaultval);
}

template <>
void AbstractOptions::add_parameter(const std::string& identifier, const std::string& description, const bool& defaultval) {
   bool_options.try_emplace(identifier, identifier, description, defaultval);
}

template <>
void AbstractOptions::add_parameter(const std::string& identifier, const std::string& description, const std::string& defaultval) {
   string_options.try_emplace(identifier, identifier, description, defaultval);
}

template <>
void AbstractOptions::set_parameter_default(const std::string& identifier, const int& newdefaultval) {
   const auto it = int_options.find(identifier);
   if (it != int_options.end())
      it->second.set_default(newdefaultval);
   else
      throw std::runtime_error("Option does not exist.");
}

template <>
void AbstractOptions::set_parameter_default(const std::string& identifier, const double& newdefaultval) {
   const auto it = double_options.find(identifier);
   if (it != double_options.end())
      it->second.set_default(newdefaultval);
   else
      throw std::runtime_error("Option does not exist.");
}

template <>
void AbstractOptions::set_parameter_default(const std::string& identifier, const bool& newdefaultval) {
   const auto it = bool_options.find(identifier);
   if (it != bool_options.end())
      it->second.set_default(newdefaultval);
   else
      throw std::runtime_error("Option does not exist.");
}

template <>
void AbstractOptions::set_parameter_default(const std::string& identifier, const std::string& newdefaultval) {
   const auto it = string_options.find(identifier);
   if (it != string_options.end())
      it->second.set_default(newdefaultval);
   else
      throw std::runtime_error("Option does not exist.");
}

int AbstractOptions::get_int_param(const std::string& identifier) {
   const auto it = int_options.find(identifier);

   if (it != int_options.end())
      return it->second.get_value();
   else {
      // TODO throw exception ?
      std::cout << "No element \"" << identifier << "\" of type int in options - using 0 instead\n";
      return 0;
   }
}

double AbstractOptions::get_double_param(const std::string& identifier) {
   const auto it = double_options.find(identifier);

   if (it != double_options.end())
      return it->second.get_value();
   else {
      // TODO throw exception ?
      std::cout << "No element \"" << identifier << "\" of type double in options - using 0 instead\n";
      return 0.0;
   }
}

bool AbstractOptions::get_bool_param(const std::string& identifier) {
   const auto it = bool_options.find(identifier);

   if (it != bool_options.end())
      return it->second.get_value();
   else {
      // TODO throw exception ?
      std::cout << "No element \"" << identifier << "\" of type bool in options - using false instead\n";
      return false;
   }
}

const std::string& AbstractOptions::get_string_param(const std::string& identifier) {
   const auto it = string_options.find(identifier);

   if (it != string_options.end())
      return it->second.get_value();
   else {
      std::ostringstream oss;
      oss << "No element \"" << identifier << "\" of type string in options.";
      throw std::runtime_error(oss.str());
   }
}

void AbstractOptions::set_int_param(const std::string& param, int value) {
   const auto it = int_options.find(param);
   if (it != int_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_int_param called with unknown parameter name"); // TODO improve
}

void AbstractOptions::set_bool_param(const std::string& param, bool value) {
   const auto it = bool_options.find(param);
   if (it != bool_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_bool_param called with unknown parameter name"); // TODO improve
}

void AbstractOptions::set_double_param(const std::string& param, double value) {
   const auto it = double_options.find(param);
   if (it != double_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_double_param called with unknown parameter name"); // TODO improve
}

void AbstractOptions::set_string_param(const std::string& param, const std::string& value) {
   const auto it = string_options.find(param);
   if (it != string_options.end())
      it->second.set_value(value);
   else
      throw std::runtime_error("set_string_param called with unknown parameter name"); // TODO improve
}

bool isComment(std::string& line) {
   if (line.size() > 1 && line[0] == '#')
      return true;
   else if (line.size() > 2 && line[0] == '/' && line[1] == '/')
      return true;
   else
      return false;
}

void AbstractOptions::load_options_from_file(const std::string& filename) {
   std::ifstream params;
   params.open(filename.c_str(), std::ios::in);
   const int my_rank = PIPS_MPIgetRank(MPI_COMM_WORLD);

   if (!params.good()) {
      if (my_rank == 0) {
         std::cout << "Failed to open provided options file \"" << filename << "\"\n";
         std::cout << "Using default configuration\n";
      }
      return;
   }

   std::string line;
   while (std::getline(params, line)) {
      if (line.empty())
         continue;

      if (isComment(line))
         continue;

      std::istringstream iss(line);

      std::string identifier;
      std::string value;
      std::string type;
      if (!(iss >> identifier >> value >> type)) {
         /* some error while reading that line occured */
         if (my_rank == 0)
            std::cout << "Error while reading line \"" << line << "\" from options file - skipping that line\n";
         continue;
      }

      if (identifier.length() == 0 || identifier[0] == '#')
         continue;

      try {
         if (!identifier_exists(identifier)) {
            if (my_rank == 0)
               std::cout << "Warning - unknown identifier - skipping it: " << identifier << "\n";
         }
         else {
            if (my_rank == 0)
               std::cout << "Setting " << identifier << " = " << value << "\n";
            if (type == "int" || type == "integer") {
               set_int_param(identifier, std::stoi(value));
            }
            else if (type == "double") {
               set_double_param(identifier, std::stod(value));
            }
            else if (type == "bool" || type == "boolean") {
               if (value == "true" || value == "TRUE" || value == "True")
                  set_bool_param(identifier, true);
               else if (value == "false" || value == "FALSE" || value == "False")
                  set_bool_param(identifier, false);
               else if (my_rank == 0)
                  std::cout << "Unknown value \"" << value << "\" for bool parameter \"" << identifier << "\" in options file - skipping that line\n";
            }
            else if (type == "string") {
               set_string_param(identifier, value);
            }
            else {
               if (my_rank == 0)
                  std::cout << "Unknown type \"" << type << "\" in options file (supported: bool/boolean, double, int/integer)- skipping that line\n";
            }
         }
      } catch (std::exception& e) {
         if (my_rank == 0)
            std::cout << "Error while reading line \"" << line << "\" from options file - could not parse value of " << identifier << " " << value
                      << " - skipping that line\n";
      }
   }
}

bool AbstractOptions::identifier_exists(const std::string& identifier) {
   return int_options.find(identifier) != int_options.end() || bool_options.find(identifier) != bool_options.end() ||
          double_options.find(identifier) != double_options.end() || string_options.find(identifier) != string_options.end();
}

bool AbstractOptions::is_identifier_unique(const std::string& identifier) {
   int n_found = 0;

   if (int_options.find(identifier) != int_options.end())
      n_found++;
   if (bool_options.find(identifier) != bool_options.end())
      n_found++;
   if (double_options.find(identifier) != double_options.end())
      n_found++;
   if (string_options.find(identifier) != string_options.end())
      n_found++;

   return n_found <= 1;
}
} // namespace abstract_options
