add_library(PIPSIPMCInterface SHARED
    PIPSIPMCInterface.cpp
)

target_include_directories(PIPSIPMCInterface
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../
        ${CMAKE_CURRENT_SOURCE_DIR}/../../Problems
        ${CMAKE_CURRENT_SOURCE_DIR}/../../Options
        ${CMAKE_CURRENT_SOURCE_DIR}/../../Utilities
        ${CMAKE_CURRENT_SOURCE_DIR}/../../Readers/Distributed
        ${CMAKE_CURRENT_SOURCE_DIR}/../../InteriorPointMethod
        ${CMAKE_BINARY_DIR}/PIPS-IPM/Core
)

target_link_libraries(PIPSIPMCInterface
    PUBLIC
        pips-ipmpp
        MPI::MPI_CXX
)

add_executable(test_c_interface
    test_c_interface.c
)

target_link_libraries(test_c_interface
    PRIVATE
        PIPSIPMCInterface
        MPI::MPI_C
)
