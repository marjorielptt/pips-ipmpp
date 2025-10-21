/*
 * t_gmspips_reader.cpp
 *
 *  Created on: 19.03.2021
 *      Author: bzfkempk
 */

#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "gmspips_reader.hpp"
#include "DistributedFactory.hpp"
#include <cstdlib>
#include <tuple>
#include <memory>

#ifndef __ROOT_DIR__
#define __ROOT_DIR__ "define_this_variable_for_the_tests_to_succeed"
#endif

class GmspipsReaderTest : public ::testing::TestWithParam<std::tuple<const std::string, size_t>> {
public:
   // TODO ... this is hardcoded and needs to change...
   const static std::string root;
   const static std::string examples_path;

   GmspipsReaderTest() { }

   ~GmspipsReaderTest() override = default;
};

const std::string GmspipsReaderTest::root = __ROOT_DIR__;
const std::string GmspipsReaderTest::examples_path = root + "/PIPS-IPM/Test/Instances/GAMSsmall/";

TEST_P(GmspipsReaderTest, TestReadGamsSmallProblems) {
   const std::string& problem_paths(std::get<0>(GetParam()));
   const size_t& n_blocks_per_problem(std::get<1>(GetParam()));

   gmspips_reader reader(problem_paths, n_blocks_per_problem);

   std::unique_ptr<DistributedInputTree> tree(reader.read_problem());
   ASSERT_TRUE(tree);
   DistributedFactory factory(tree.get(), MPI_COMM_WORLD);
};

INSTANTIATE_TEST_SUITE_P
(TestReadGamsSmallProblems, GmspipsReaderTest,
      ::testing::Values(
            std::make_tuple(GmspipsReaderTest::examples_path + "test_1/test_1", 3),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_2/test_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_bound_tightening/test_bound_tightening", 3 ),

            std::make_tuple(GmspipsReaderTest::examples_path + "test_duplicate_row/test_duplicate_row", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_redundant_row/test_redundant_row", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_hier_2blocks_2by2/test_hier_2blocks_2by2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_hier_4blocks_2by2/test_hier_4blocks_2by2", 5 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_hier_4blocks_2by3/test_hier_4blocks_2by3", 5 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_hier_8blocks_2by3/test_hier_8blocks_2by3", 9 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_nearly_parallel_eq_ineq_all_with_singletons/test_nearly_parallel_eq_ineq_all_with_singletons", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_nearly_parallel_eq_ineq/test_nearly_parallel_eq_ineq", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_nearly_parallel_eq_no_singletons/test_nearly_parallel_eq_no_singletons", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_nearly_parallel_ineq/test_nearly_parallel_ineq", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_rows_1/test_parallel_rows_1", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_rows_2/test_parallel_rows_2", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_rows_eq_ineq_1/test_parallel_rows_eq_ineq_1", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_rows_eq_ineq_2/test_parallel_rows_eq_ineq_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_rows_eq/test_parallel_rows_eq", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_rows_ineq/test_parallel_rows_ineq", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_cols_eq_1/test_singleton_cols_eq_1", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_cols_eq_2/test_singleton_cols_eq_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_cols_eq_3/test_singleton_cols_eq_3", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_cols_eq_4/test_singleton_cols_eq_4", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_link_col_eq/test_singleton_link_col_eq", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_nonlink_col_eq_1/test_singleton_nonlink_col_eq_1", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_nonlink_col_eq_2/test_singleton_nonlink_col_eq_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_nonlink_cols_eq_1/test_singleton_nonlink_cols_eq_1", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_nonlink_cols_eq_2/test_singleton_nonlink_cols_eq_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_cols_1/test_singleton_ineq_cols_1", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_cols_2/test_singleton_ineq_cols_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_cols_3/test_singleton_ineq_cols_3", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_cols_4/test_singleton_ineq_cols_4", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_cols_5/test_singleton_ineq_cols_5", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_link_col/test_singleton_ineq_link_col", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_link_root_col/test_singleton_ineq_link_root_col", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_ineq_nonlink_col/test_singleton_ineq_nonlink_col", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_row_1/test_singleton_row_1", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_row_2/test_singleton_row_2", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_row_3/test_singleton_row_3", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_singleton_row_4/test_singleton_row_4", 3 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_cols_eq_1/test_parallel_cols_eq_1", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_cols_eq_2/test_parallel_cols_eq_2", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_cols_eq_3/test_parallel_cols_eq_3", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_cols_eq_4/test_parallel_cols_eq_4", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_cols_eq_5/test_parallel_cols_eq_5", 4 ),
            std::make_tuple(GmspipsReaderTest::examples_path + "test_parallel_cols_eq_6/test_parallel_cols_eq_6", 4 )
            ));
