### possibly add other readers - on the pyomo branch there is the pyomo dir here as well ! don't remove this file :P
set(includes_for_interface
        ../Core/Preprocessing
        ../Core/Interface
        ../Core/InteriorPointMethod
        ../Core/Utilities
        ../Core/Base
        ../Core/Options
        )

add_subdirectory(CallbackExample)
add_subdirectory(gams/gmspips)

############## pipsipmPyomo ##############
add_executable(pipsipmPyomo pipsipmPyomo.cpp pyomopipsIO.cpp)

target_include_directories(pipsipmPyomo PRIVATE ${includes_for_interface})

target_compile_options(pipsipmPyomo
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wsuggest-override>"
        )

target_link_libraries(pipsipmPyomo
        PRIVATE pips-ipmpp
        PRIVATE OpenMP::OpenMP_CXX
        PRIVATE MPI::MPI_CXX
        )