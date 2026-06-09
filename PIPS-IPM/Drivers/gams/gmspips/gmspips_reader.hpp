/**
 * @file gmspips_reader.hpp
 * @brief Defines the gmspips_reader class, an interface to read GAMS-based stochastic optimization problems.
 * @author bzfkempk
 * @date 19.03.2021
 *
 * This file declares the `gmspips_reader` class, which provides an interface to
 * read stochastic problem data from GAMS Data Exchange (GDX) files and formulate
 * it for PIPS-IPM++. It uses a callback mechanism to feed the data into
 * the PIPS-IPM++ API. The reader is capable of handling problems where each scenario
 * is in a separate GDX file or all scenarios are combined in a single GDX file.
 */

#ifndef PIPS_IPM_DRIVERS_GAMS_GMSPIPSREADER_HPP_
#define PIPS_IPM_DRIVERS_GAMS_GMSPIPSREADER_HPP_

#include <string>
#include <cassert>

#include "../../pips_reader.h"
#include "gmspipsio.h"
#include "DistributedInputTree.h"

/**
 * @brief Implements a reader for GAMS-based stochastic optimization problems.
 *
 * This class extends `pips_reader` to provide an interface for loading
 * stochastic programming problems defined in GAMS GDX files into the
 * PIPS-IPM++ solver using a callback mechanism. It supports both single
 * GDX files containing all scenario data and multiple GDX files for
 * individual scenarios.
 */
class gmspips_reader : pips_reader {
public:
   /**
    * @brief Constructs a gmspips_reader.
    * @param path_to_problem The path to the GAMS problem definition (e.g., GDX file).
    * @param n_blocks The number of blocks/scenarios in the problem.
    */
   gmspips_reader(std::string path_to_problem, size_t n_blocks);

   /**
    * @brief Destructor for gmspips_reader.
    *        Frees allocated memory for block data and closes the log file.
    */
   ~gmspips_reader() override;

   /**
    * @brief Reads the GAMS problem and constructs a DistributedInputTree.
    *
    * This method sets up the callback functions that PIPS-IPM++ will use
    * to retrieve problem data from the GDX files on demand.
    * @return A unique pointer to the constructed DistributedInputTree.
    */
   std::unique_ptr<DistributedInputTree> read_problem() override;

   /**
    * @brief Writes the solution obtained from the PIPS-IPM++ solver to a GDX file.
    * @param solver_instance The PIPSIPMppInterface instance containing the solution.
    * @param file_name The base name for the output GDX solution file.
    */
   void write_solution(PIPSIPMppInterface& solver_instance, const std::string& file_name) const override;

   /**
    * @brief Retrieves the objective function coefficient from the GDX data.
    *
    * This is used to correctly scale the objective value when writing the solution.
    * @return The objective coefficient, or 1.0 if not available.
    */
   double gdxobjcoef() const;

   /**
    * @brief sets whether the solution should be written to a GDX file and/or printed to the terminal
    *
    * @param write flag to indicate if the solution should be written to a GDX file.
    * @param print flag to indicate if the solution should be printed to the terminal
    */
   void set_solution_output(bool write, bool print);

protected:
   /** @brief Vector of pointers to GMSPIPSBlockData_t, holding scenario-specific data. */
   std::vector<GMSPIPSBlockData_t*> blocks;
   /** @brief Flag indicating whether logging of reading operations is enabled. */
   bool log_reading{false};
   /** @brief Flag to indicate that the solution will be written to a file, either GDX or sol */
   bool write_sol_{false};
   /** @brief Flag to indicate that the solution will be printed to the terminal */
   bool print_sol_{false};
};

#endif /* PIPS_IPM_DRIVERS_GMSPIPS_GMSPIPSREADER_HPP_ */
