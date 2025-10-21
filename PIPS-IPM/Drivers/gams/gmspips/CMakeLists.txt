
set(GDXDIR ../../../../ThirdPartyLibs/gdx)

add_library(gdx
    # P3 runtime library
    ${GDXDIR}/src/rtl/dtoaLoc.h
    ${GDXDIR}/src/rtl/dtoaLoc.c
    ${GDXDIR}/src/rtl/p3io.h
    ${GDXDIR}/src/rtl/p3io.cpp
    ${GDXDIR}/src/rtl/p3utils.h
    ${GDXDIR}/src/rtl/p3utils.cpp
    ${GDXDIR}/src/rtl/sysutils_p3.h
    ${GDXDIR}/src/rtl/sysutils_p3.cpp
    ${GDXDIR}/src/rtl/p3platform.h
    ${GDXDIR}/src/rtl/p3platform.cpp
    ${GDXDIR}/src/rtl/math_p3.h
    ${GDXDIR}/src/rtl/math_p3.cpp

    # gdlib essential units
    ${GDXDIR}/src/gdlib/gmsstrm.cpp
    ${GDXDIR}/src/gdlib/gmsstrm.h
    ${GDXDIR}/src/gdlib/utils.h
    ${GDXDIR}/src/gdlib/utils.cpp
    ${GDXDIR}/src/gdlib/strutilx.h
    ${GDXDIR}/src/gdlib/strutilx.cpp

    # GDX specific units
    ${GDXDIR}/src/gxfile.h
    ${GDXDIR}/src/gxfile.cpp
    ${GDXDIR}/src/gdx.h
)

# Set Intel compiler flags for this library only. This allows std::is_nan checks to not be optimized for the gdx lib.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Intel" OR
   CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set(STRUTILX_SRC "${GDXDIR}/src/gdlib/strutilx.cpp")
    set(GXFILE_SRC   "${GDXDIR}/src/gxfile.cpp")

    set_source_files_properties(
        ${STRUTILX_SRC} ${GXFILE_SRC}
        PROPERTIES COMPILE_FLAGS "-fp-model precise")
endif()

target_include_directories(gdx PRIVATE ${GDXDIR}/src ${GDXDIR}/generated)

target_link_libraries(gdx PRIVATE ZLIB::ZLIB)

add_library(gmspipsio gmspipsio.C)

target_link_libraries(gmspipsio PRIVATE gdx)

target_include_directories(gmspipsio PUBLIC ${GDXDIR}/src ${GDXDIR}/generated .)

########### gmpipsreader ###########
add_library(gmspips_read_write gmspips_reader.cpp)

target_include_directories(gmspips_read_write
        PRIVATE ../../../Core/Readers/Distributed
        PRIVATE ../../../Core/Utilities)

target_link_libraries(gmspips_read_write
        PRIVATE gmspipsio
        PRIVATE pips-ipmpp
        PRIVATE MPI::MPI_CXX
        )

############## gmschk ##############
add_executable(gmschk
        gmspipschk.cpp
        )

target_link_libraries(gmschk
        PRIVATE gmspipsio
        PRIVATE OpenMP::OpenMP_CXX
        )

############## gmspips ##############
add_executable(gmspips gmspips.cpp)

target_include_directories(gmspips PRIVATE ${includes_for_interface})
target_compile_options(gmspips
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wsuggest-override>"
        )

#target_compile_definitions(gmspips
#        PRIVATE GMS_LOG
#        )

target_link_libraries(gmspips
        PRIVATE pips-ipmpp
        PRIVATE gmspips_read_write
        PRIVATE OpenMP::OpenMP_CXX
        PRIVATE MPI::MPI_CXX
        )
