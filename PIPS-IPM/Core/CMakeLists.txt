include(GNUInstallDirs)

add_library(pips-ipmpp STATIC
        Base/Observer.C

        Globalization/Filter.cpp
        Globalization/FilterLineSearch.cpp
        Globalization/FilterStrategy.cpp

        Interface/PIPSIPMppInterface.cpp

        Options/PIPSIPMppOptions.C

        Problems/DistributedFactory.cpp
        Problems/DistributedProblem.cpp
        Problems/Problem.cpp
        Problems/StochResourcesMonitor.cpp

        Readers/Distributed/DistributedInputTree.C
        Readers/Distributed/DistributedTree.C
        Readers/Distributed/DistributedTreeCallbacks.C

        Utilities/custom_mpi_types.cpp
        Utilities/pipschecks.C
        Utilities/hash.C
        Utilities/sort.cpp
        Utilities/LibraryLoader.cpp
        )

target_include_directories(pips-ipmpp
    PRIVATE
        Base
        Globalization
        Interface
        Options
        Problems
        Readers
        Utilities
    PUBLIC
        Readers/Distributed
    )

add_subdirectory(InteriorPointMethod)
add_subdirectory(KKTFormulation)
add_subdirectory(LinearAlgebra)

add_subdirectory(LinearSolvers)

MESSAGE(STATUS "Solver libraries: ${lin_solvers_list}")
foreach(linear_solver ${lin_solvers_list})
    target_link_libraries(pips-ipmpp PRIVATE ${linear_solver})
endforeach(linear_solver)
# in case MA27 or MA57 are not linked in, they may be loaded at runtime, which requires -ldl
target_link_libraries(pips-ipmpp PRIVATE ${CMAKE_DL_LIBS})

add_subdirectory(Preprocessing)

target_link_libraries(pips-ipmpp
        PRIVATE ${MATH_LIBS} OpenMP::OpenMP_CXX
)

configure_file(Interface/PIPSIPMppVersion.h.in PIPSIPMppVersion.h @ONLY)
target_include_directories(pips-ipmpp PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# install C++ API header files
install(
    FILES
        Interface/PIPSIPMppInterface.hpp
        InteriorPointMethod/TerminationStatus.hpp
        Options/PIPSIPMppOptions.h
        Readers/Distributed/DistributedInputTree.h
        Readers/Distributed/DistributedTree.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

# install the library
install(TARGETS pips-ipmpp
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
add_subdirectory(Interface/C)
