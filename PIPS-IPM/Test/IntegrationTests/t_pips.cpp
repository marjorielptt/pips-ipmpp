/*
 * t_pips.cpp
 *
 *  Created on: 19.03.2021
 *      Author: bzfkempk
 */
#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "../Verbosity.hpp"

#include "PIPSIPMppOptions.h"
#include "PIPSIPMppSolver.hpp"
#include "PIPSIPMppInterface.hpp"
#include "gmspips_reader.hpp"
#include "utilities.hpp"

#include <memory>
#include <vector>
#include <tuple>
#include <string>

#ifndef __ROOT_DIR__
#define __ROOT_DIR__ "define_this_variable_for_the_tests_to_succeed"
#endif

// TODO : criterion should be mathematical and adaptive to scaling ..
// TODO : as we are using regularization and regularization in PIPS currently changes the problem, the tolerance is very lose ..
const double solution_tol = 1e-3;

/* Test base class implementing main functionality. */
class ScenarioTestsBase : public ::testing::TestWithParam<Instance> {
protected:
   const std::string root{__ROOT_DIR__};
   const int world_size{PIPS_MPIgetSize()};

   void SetUp() override { ASSERT_GE(world_size, 1); }

   void TearDown() override {}

public:
   ScenarioTestsBase() = default;

   void solveInstanceAndCheckResult(double expected_objective, TerminationStatus expected_status, const std::string& path, size_t n_blocks,
         PresolverType presolver_type, ScalerType scaler_type, InteriorPointMethodType primal_dual_type);

   [[nodiscard]] std::tuple<TerminationStatus, double, int, std::string> solveInstance(const std::string& path_instance, size_t n_blocks,
         PresolverType presolver, ScalerType scaler, InteriorPointMethodType primal_dual_type) const;
};

/* For all instances. */
class AllGamssmallInstancesTests : public ScenarioTestsBase {};

/* For hierarchical instances only. */
class HierarchicalGamssmallInstancesTests : public ScenarioTestsBase {};

std::vector<Instance> getInstances() {
   const std::string root{__ROOT_DIR__};
   const std::string file_name{root + "/PIPS-IPM/Test/IntegrationTests/gamssmall_instance_data.txt"};
   return readInstancesFromFile(file_name);
}

std::vector<Instance> getHierarchicalInstances() {
   const auto all_instances = getInstances();

   std::vector<Instance> hierarchical_instances;

   // Filter only the 5 instances you want for hierarchical tests
   for (const auto& instance : all_instances) {
      /* Skip the instance if it is not made for hierarchical testing. */
      if (instance.name.find("test_hier_") != std::string::npos)
         hierarchical_instances.push_back(instance);
   }
   return hierarchical_instances;
}

std::tuple<TerminationStatus, double, int, std::string> ScenarioTestsBase::solveInstance(
      const std::string& path_instance, size_t n_blocks, PresolverType presolver, ScalerType scaler, InteriorPointMethodType primal_dual_type) const {

   if (!verbose) {
      testing::internal::CaptureStdout();
   }

   gmspips_reader reader(path_instance, n_blocks);
   std::unique_ptr<DistributedInputTree> tree(reader.read_problem());

   double objective = std::numeric_limits<double>::infinity();
   int n_iterations = -1;

   /* Call reset to get all PIPS output. */
   PIPSIPMppInterface::reset_print();
   PIPSIPMppInterface pipsIpm(tree.get(), primal_dual_type, MPI_COMM_WORLD, scaler, presolver);

   TerminationStatus result = TerminationStatus::DID_NOT_RUN;
   try {
      result = pipsIpm.run();
      objective = pipsIpm.getObjective();
      n_iterations = pipsIpm.n_iterations();
   } catch (...) {
      EXPECT_TRUE(false) << " PIPS threw while solving " << path_instance;
   }

   if (!verbose) {
      const std::string output = testing::internal::GetCapturedStdout();
      return {result, objective, n_iterations, output};
   }
   else {
      const std::string output = "";
      return {result, objective, n_iterations, output};
   }
};

void ScenarioTestsBase::solveInstanceAndCheckResult(double expected_objective, TerminationStatus expected_status, const std::string& path,
      size_t n_blocks, PresolverType presolver_type, ScalerType scaler_type, InteriorPointMethodType primal_dual_type) {

   ASSERT_GE(world_size, 1);

   if (static_cast<size_t>(world_size) >= n_blocks)
      GTEST_SKIP();

   const auto [result, objective_solve, n_iterations, output_solve] = solveInstance(path, n_blocks, presolver_type, scaler_type, primal_dual_type);

   EXPECT_EQ(result, expected_status);
   if (expected_status == TerminationStatus::SUCCESSFUL_TERMINATION) {
      EXPECT_NEAR(expected_objective, objective_solve, solution_tol) << " while solving " << path << "\nOutput_run: " << output_solve << "\n";
   }
}

TEST_P(AllGamssmallInstancesTests, TestGamssmallPrimalDualStepScaleGeo) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::NONE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallPrimalDualStepScaleGeoPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallPrimalDualStep) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::NONE, ScalerType::NONE,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallPrimalDualStepPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::NONE,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallNoSettings) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(
         result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::NONE, ScalerType::NONE, InteriorPointMethodType::PRIMAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::NONE,
         InteriorPointMethodType::PRIMAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolve) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL);
};

/* We test the following SC setups.
 *
 * Using MA57:
 *  - automatic SC (e.g. dense or sparse) + SC_ELIMINATE_C0=false;
 *  - automatic SC + SC_ELIMINATE_C0=true;                                            // these are the default settings, so this is tested above!
 *  - sparse SC (SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS=true) + SC_ELIMINATE_C0=true;
 *  - sparse SC + SC_ELIMINATE_C0=false;
 *  - hierarchical: SC_ELIMINATE_C0 and do not eliminate.
 *
 * Using PARDISO (if available):
 *  - automatic SC + PARDISO
 *  - distributed SC (preconditioning turned off) + SC_ELIMINATE_C0=false (only for >= 2 procs)
 *  - distributed SC (preconditioning turned off) + SC_ELIMINATE_C0=true (only for >= 2 procs)
 *
 */
TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolveDontEliminateC0) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);
   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", false);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolveSparseSC) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", true);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);
   pipsipmpp_options::set_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolveSparseSCDontEliminateC0) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", false);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);
   pipsipmpp_options::set_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(HierarchicalGamssmallInstancesTests, TestGamssmallScaleGeoPresolveSparseSCHierarchical) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::activate_hierarchial_approach();

   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", true);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);
   pipsipmpp_options::set_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(HierarchicalGamssmallInstancesTests, TestGamssmallScaleGeoPresolveSparseSCDontEliminateC0Hierarchical) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::activate_hierarchial_approach();

   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", false);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);
   pipsipmpp_options::set_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(HierarchicalGamssmallInstancesTests, TestGamssmallScaleGeoPresolveHierarchical) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::activate_hierarchial_approach();

   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", true);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(HierarchicalGamssmallInstancesTests, TestGamssmallScaleGeoPresolveDontEliminateC0Hierarchical) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::activate_hierarchial_approach();

   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", false);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

#ifdef WITH_PARDISO
TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolvePardiso) {
   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", true);
   pipsipmpp_options::set_int_parameter("LINEAR_ROOT_SOLVER", 3);
   pipsipmpp_options::set_int_parameter("LINEAR_SUB_ROOT_SOLVER", 3);
   pipsipmpp_options::set_int_parameter("LINEAR_LEAF_SOLVER", 3);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolvePardisoDistPrecon) {
   if (world_size == 1)
      return;

   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_int_parameter("LINEAR_ROOT_SOLVER", 3);
   pipsipmpp_options::set_int_parameter("LINEAR_SUB_ROOT_SOLVER", 3);
   pipsipmpp_options::set_int_parameter("LINEAR_LEAF_SOLVER", 3);

   pipsipmpp_options::set_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", true);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", false);
   pipsipmpp_options::set_bool_parameter("PRECONDITION_DISTRIBUTED", true);
   pipsipmpp_options::set_bool_parameter("PRECONDITION_DISTRIBUTED_FAKE", true);

   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", true);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};

TEST_P(AllGamssmallInstancesTests, TestGamssmallScaleGeoPresolvePardisoDistPreconDontEliminateC0) {
   if (world_size == 1)
      return;

   const std::string& problem_paths(GetParam().name);
   const size_t n_blocks(GetParam().n_blocks);
   const double result(GetParam().result);
   const int status(GetParam().status);

   pipsipmpp_options::set_defaults();
   pipsipmpp_options::set_int_parameter("LINEAR_ROOT_SOLVER", 3);
   pipsipmpp_options::set_int_parameter("LINEAR_SUB_ROOT_SOLVER", 3);
   pipsipmpp_options::set_int_parameter("LINEAR_LEAF_SOLVER", 3);

   pipsipmpp_options::set_bool_parameter("SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS", true);
   pipsipmpp_options::set_bool_parameter("REGULARIZATION", false);
   pipsipmpp_options::set_bool_parameter("PRECONDITION_DISTRIBUTED", true);
   pipsipmpp_options::set_bool_parameter("PRECONDITION_DISTRIBUTED_FAKE", true);

   pipsipmpp_options::set_bool_parameter("SC_ELIMINATE_C0", false);

   solveInstanceAndCheckResult(result, TerminationStatus(status), root + problem_paths, n_blocks, PresolverType::PRESOLVE, ScalerType::GEOMETRIC_MEAN,
         InteriorPointMethodType::PRIMAL_DUAL);
};
#endif

auto CustomTestName = [](const ::testing::TestParamInfo<Instance>& info) {
   // Sanitize the name (no special characters, spaces, etc.)
   std::string name = info.param.name;
   std::replace(name.begin(), name.end(), '/', '_'); // Replace slashes.
   std::replace(name.begin(), name.end(), '-', '_'); // Replace dashes.
   return name;
};

INSTANTIATE_TEST_SUITE_P(InstantiateTestsWithAllGamssmallInstances, AllGamssmallInstancesTests, ::testing::ValuesIn(getInstances()), CustomTestName);

/* Instantiate the hierarchical tests separately. */
INSTANTIATE_TEST_SUITE_P(InstantiateTestsWithHierarchicalGamssmallInstances, HierarchicalGamssmallInstancesTests,
      ::testing::ValuesIn(getHierarchicalInstances()), CustomTestName);
