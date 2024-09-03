
set(GAMSDIR ..)
set(GDXDIR ../../../../ThirdPartyLibs/gdx)

if (BUILD_GDX_SOURCE)
    add_library(statgdx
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

    target_include_directories(statgdx
            PRIVATE ${GDXDIR}/src ${GDXDIR}/generated
            )
    target_link_libraries(statgdx
            PRIVATE ZLIB::ZLIB
            )

    add_library(gmspipsio gmspipsio.C)

    target_link_libraries(gmspipsio
            PRIVATE statgdx
            )
    target_compile_definitions(gmspipsio
            PRIVATE GDXSOURCE
            )
    target_include_directories(gmspipsio
            PUBLIC ${GDXDIR}/src ${GDXDIR}/generated
            )
else (BUILD_GDX_SOURCE)
    add_library(gmspipsio
            gmspipsio.C
            ${GAMSDIR}/apifiles/C/api/gmomcc.c
            ${GAMSDIR}/apifiles/C/api/gevmcc.c
            ${GAMSDIR}/apifiles/C/api/gdxcc.c
            )
    # GDX not threadsafe, but then without dependency on pthread
    target_compile_definitions(gmspipsio
            PRIVATE GC_NO_MUTEX
            )
    target_include_directories(gmspipsio
            PUBLIC ${GAMSDIR}/apifiles/C/api/
            )
    target_link_libraries(gmspipsio
            PRIVATE ${DL_LIBRARY}
            )
endif (BUILD_GDX_SOURCE)

target_include_directories(gmspipsio
        PUBLIC .
        )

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
