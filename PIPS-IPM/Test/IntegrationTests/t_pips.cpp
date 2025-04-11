/*
 * t_pips.cpp
 *
 *  Created on: 19.03.2021
 *      Author: bzfkempk
 */
#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "../Verbosity.hpp"

#include "PIPSIPMppSolver.hpp"
#include "PIPSIPMppInterface.hpp"
#include "gmspips_reader.hpp"
#include "PIPSIPMppOptions.h"
#include "utilities.hpp"

#include <memory>
#include <vector>
#include <tuple>
#include <string>

#ifndef __ROOT_DIR__
#define __ROOT_DIR__ "define_this_variable_for_the_tests_to_succeed"
#endif

// TODO : criterion should be mathematical and adaptive to scaling ..
const double solution_tol = 1e-4;

class ScenarioTests : public ::testing::TestWithParam<Instance> {
protected:
   const std::string root{__ROOT_DIR__};
   const int world_size{PIPS_MPIgetSize()};

   void SetUp() override {
      ASSERT_GE(world_size, 1);
   }

   void TearDown() override {
   }

public:

   ScenarioTests() { }

   void solveInstanceAndCheckResult(double expected_objective, const std::string& path, size_t n_blocks,
      PresolverType presolver_type, ScalerType scaler_type, InteriorPointMethodType primal_dual_type,
      std::vector<std::pair<std::string, bool>> bool_options = {},
      std::vector<std::pair<std::string, int>> int_options = {},
      std::vector<std::pair<std::string, double>> double_options = {});

   [[nodiscard]] std::tuple<TerminationStatus, double, int, std::string>
   solveInstance(const std::string& path_instance, size_t n_blocks, PresolverType presolver, ScalerType scaler,
      InteriorPointMethodType primal_dual_type, std::vector<std::pair<std::string, bool>> bool_options,
      std::vector<std::pair<std::string, int>> int_options,
      std::vector<std::pair<std::string, double>> double_options) const;
};

std::vector<Instance> getInstances() {
   const std::string root{__ROOT_DIR__};
   const std::string file_name{root + "/PIPS-IPM/Test/IntegrationTests/gamssmall_instance_data.txt"};
   return readInstancesFromFile(file_name);
}

std::tuple<TerminationStatus, double, int, std::string>
ScenarioTests::solveInstance(const std::string& path_instance, size_t n_blocks, PresolverType presolver,
   ScalerType scaler, InteriorPointMethodType primal_dual_type, std::vector<std::pair<std::string, bool>> bool_options,
   std::vector<std::pair<std::string, int>> int_options,
   std::vector<std::pair<std::string, double>> double_options) const {

   if (!verbose) {
      testing::internal::CaptureStdout();
   }

   gmspips_reader reader(path_instance, n_blocks);
   std::unique_ptr<DistributedInputTree> tree(reader.read_problem());

   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   /* Set all options. */
   for (const auto& bool_opt : bool_options)
      pipsipmpp_options::set_bool_parameter(bool_opt.first, bool_opt.second);
   for (const auto& int_opt : int_options)
      pipsipmpp_options::set_int_parameter(int_opt.first, int_opt.second);
   for (const auto& double_opt : double_options)
      pipsipmpp_options::set_double_parameter(double_opt.first, double_opt.second);

   double objective = std::numeric_limits<double>::infinity();
   int n_iterations = -1;

   PIPSIPMppInterface pipsIpm(tree.get(), primal_dual_type, MPI_COMM_WORLD, scaler, presolver);

   TerminationStatus result = TerminationStatus::DID_NOT_RUN;
   try {
      result = pipsIpm.run();
      objective = pipsIpm.getObjective();
      n_iterations = pipsIpm.n_iterations();
   }
   catch (...) {
      EXPECT_TRUE(false) << " PIPS threw while solving " << path_instance;
   }

   if (!verbose) {
      const std::string output = testing::internal::GetCapturedStdout();
      return {result, objective, n_iterations, output};
   } else {
      const std::string output = "";
      return {result, objective, n_iterations, output};
   }
};

void ScenarioTests::solveInstanceAndCheckResult(double expected_objective, const std::string& path, size_t n_blocks,
   PresolverType presolver_type, ScalerType scaler_type, InteriorPointMethodType primal_dual_type, std::vector<std::pair<std::string, bool>> bool_options,
   std::vector<std::pair<std::string, int>> int_options,
   std::vector<std::pair<std::string, double>> double_options) {

   ASSERT_GE(world_size, 1);

   if (static_cast<size_t>(world_size) >= n_blocks)
      GTEST_SKIP();

   const auto[result, objective_solve, n_iterations, output_solve] = solveInstance(path, n_blocks, presolver_type, scaler_type, primal_dual_type,
      bool_options, int_options, double_options);

   EXPECT_EQ(result, TerminationStatus::SUCCESSFUL_TERMINATION);
   EXPECT_NEAR(expected_objective, objective_solve, solution_tol) << " while solving " << path << "\nOutput_run: " << output_solve << "\n";
}

TEST_P(ScenarioTests, TestGamssmallPrimalDualStepScaleGeo) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::NONE, ScalerType::GEOMETRIC_MEAN, InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(ScenarioTests, TestGamssmallPrimalDualStepScaleGeoPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN, InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(ScenarioTests, TestGamssmallPrimalDualStep) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::NONE, ScalerType::NONE, InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(ScenarioTests, TestGamssmallPrimalDualStepPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::NONE, InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(ScenarioTests, TestGamssmallNoSettings) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::NONE, ScalerType::NONE, InteriorPointMethodType::PRIMAL);
};

TEST_P(ScenarioTests, TestGamssmallPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::NONE, InteriorPointMethodType::PRIMAL);
};

TEST_P(ScenarioTests, TestGamssmallPresolveResetBounds) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::NONE, InteriorPointMethodType::PRIMAL, {{"PRESOLVE_RESET_IMPLIED_BOUNDS", true}});
};

TEST_P(ScenarioTests, TestGamssmallScaleGeoPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);

   solveInstanceAndCheckResult(result, root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN, InteriorPointMethodType::PRIMAL);
};

auto CustomTestName = [](const ::testing::TestParamInfo<Instance>& info) {
   // Sanitize the name (no special characters, spaces, etc.)
   std::string name = info.param.name;
   std::replace(name.begin(), name.end(), '/', '_'); // Replace slashes, etc.
   std::replace(name.begin(), name.end(), '-', '_'); // Replace slashes, etc.
   return name;
};

INSTANTIATE_TEST_SUITE_P(InstantiateTestsWithAllGamssmallInstances, ScenarioTests, ::testing::ValuesIn(getInstances()), CustomTestName);
