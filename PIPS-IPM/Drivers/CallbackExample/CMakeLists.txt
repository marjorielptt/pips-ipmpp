############## callbackExample ##############
add_executable(pipsipmCallbackExample callbackExample.cpp)

list(TRANSFORM includes_for_interface REPLACE "^" "../../" OUTPUT_VARIABLE includes_for_callback_example)

target_include_directories(pipsipmCallbackExample PRIVATE ${includes_for_callback_example})
target_link_libraries(pipsipmCallbackExample
        PRIVATE pips-ipmpp
        PRIVATE OpenMP::OpenMP_CXX
        PRIVATE MPI::MPI_CXX
        )
