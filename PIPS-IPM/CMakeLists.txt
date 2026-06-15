set(EXECUTABLE_OUTPUT_PATH "${PROJECT_BINARY_DIR}")

add_subdirectory(Core)
add_subdirectory(Drivers)

add_library(PIPSIPMCInterface SHARED
    Core/Interface/C/PIPSIPMCInterface.cpp
)
target_link_libraries(PIPSIPMCInterface
    PIPSIPMpp
)
