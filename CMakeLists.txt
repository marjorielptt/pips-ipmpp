if (POLICY CMP0048)
   cmake_policy(SET CMP0048 NEW)
endif (POLICY CMP0048)

cmake_minimum_required(VERSION 3.10.2)

project(PIPSIPMpp VERSION 0.0 LANGUAGES CXX C)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}/cmake/Modules")

find_package(MPI REQUIRED)
message(STATUS "MPI_C_COMPILER=${MPI_C_COMPILER}")
message(STATUS "MPI_C_WORKS=${MPI_C_WORKS}")
message(STATUS "MPI_C_LIBRARIES=${MPI_C_LIBRARIES}")
message(STATUS "MPI_C_INCLUDE_DIRS=${MPI_C_INCLUDE_DIRS}")
message(STATUS "MPI_C_LINK_FLAGS=${MPI_C_LINK_FLAGS}")
message(STATUS "MPI_CXX_COMPILER=${MPI_CXX_COMPILER}")
message(STATUS "MPI_CXX_WORKS=${MPI_CXX_WORKS}")
message(STATUS "MPI_CXX_LIBRARIES=${MPI_CXX_LIBRARIES}")
message(STATUS "MPI_CXX_INCLUDE_DIRS=${MPI_CXX_INCLUDE_DIRS}")
message(STATUS "MPI_CXX_LINK_FLAGS=${MPI_CXX_LINK_FLAGS}")
message(STATUS "MPIEXEC=${MPIEXEC}")
message(STATUS "MPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}")

include_directories(SYSTEM ${MPI_CXX_INCLUDE_DIRS})

# WATCH OUT : these iwll be added to all executables - also the GAMS part - this might or might not lead to many warnings
# add gmspips/pips specific WARNINGS via target_compile_options in PIPS-IPM/CMakeLists.txt

### TODO : introduce Wextra/pedantic -Wconversion -Wno-zero-as-null-pointer-const maybe
#add_compile_options( -Wall -Wno-long-long -Wnon-virtual-dtor -Woverloaded-virtual )
set(c_flags -Wall -g -Wno-long-long -fPIC)
set(cxx_flags -Wall -g -Wno-long-long -Wnon-virtual-dtor -Wno-zero-as-null-pointer-constant -Woverloaded-virtual -fPIC)

# Detect Intel vs GCC/Clang for OpenMP flag
# TODO use find_package(OpenMP)
if(CMAKE_CXX_COMPILER_ID STREQUAL "Intel" OR
   CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(STATUS "Using Intel compiler — adding -qopenmp")
    list(APPEND cxx_flags -qopenmp)
else()
    message(STATUS "Using GCC/Clang — adding -fopenmp")
    list(APPEND cxx_flags -fopenmp)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_BUILD_TYPE)
  message("CMake build type is ${CMAKE_BUILD_TYPE}")
else()
  message("CMAKE_BUILD_TYPE not set - using DEBUG as default!")
  set( CMAKE_BUILD_TYPE "Debug" )
endif(CMAKE_BUILD_TYPE)

# For MPI stacktraces.
string(TOUPPER "${CMAKE_BUILD_TYPE}" BUILD_TYPE_UPPER)
if(BUILD_TYPE_UPPER STREQUAL "DEBUG" OR BUILD_TYPE_UPPER STREQUAL "RELWITHDEBINFO")
    # -rdynamic is a LINKER flag, not compile flag
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -rdynamic")

    # Keep -fno-omit-frame-pointer as compile flag
    list(APPEND cxx_flags -fno-omit-frame-pointer)

    message(STATUS "Adding -rdynamic to linker for stack traces in ${CMAKE_BUILD_TYPE} build")
endif()

add_compile_options(
  "$<$<COMPILE_LANGUAGE:C>:${c_flags}>"
  "$<$<COMPILE_LANGUAGE:CXX>:${cxx_flags}>"
)

# Also print linker flags
message(STATUS "CXX Flags: ${cxx_flags}")
message(STATUS "EXE Linker Flags: ${CMAKE_EXE_LINKER_FLAGS}")

#with dumping matrices 1st stage (and global soon)
if(DUMP)
  add_definitions(-DDUMP)
endif()

#with testing of (selected) executables
option(WITH_MAKETEST "Enable 'make test'" OFF)
message(STATUS "WITH_MAKETEST=${WITH_MAKETEST}")

option(WITH_MKL_PARDISO "Building with MKL PARDISO (if available) instead of Schenk PARDISO" OFF)
message(STATUS "WITH_MKL_PARDISO=${WITH_MKL_PARDISO}")

option(WITH_TIMING "Build with timing recording and reporting for PIPS-IPM" OFF)
message(STATUS "WITH_TIMING=${WITH_TIMING}")

option(WITH_VERBOSE "Build with extra verbosity level" OFF)
message(STATUS "WITH_VERBOSE=${WITH_VERBOSE}")

option(WITH_MEMORY_SANITIZER "Build with sanatizer flag - useful for finding memory leaks - slower!" OFF)
message(STATUS "WTIH_MEMORY_SANITIZER=${WITH_MEMORY_SANITIZER}")

if(WITH_MEMORY_SANITIZER)
   set(SANITIZER_C_CXX_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g)
   link_libraries(-fsanitize=address,undefined)

   add_compile_options(
           "$<$<COMPILE_LANGUAGE:C>:${SANITIZER_C_CXX_FLAGS}>"
           "$<$<COMPILE_LANGUAGE:CXX>:${SANITIZER_C_CXX_FLAGS}>"
   )

   MESSAGE(STATUS "Using the google sanitizer lsan")
   MESSAGE(STATUS "Make sure the following environment variable is set accordingly (via export): LSAN_OPTIONS=suppressions=/PATHTOPIPS/lsan_suppression.txt:symbolize=1:fast_unwind_on_malloc=0")
   MESSAGE(STATUS "replace PATHTOPIPS with your individual path to pips")
endif(WITH_MEMORY_SANITIZER)

if(WITH_TIMING)
	add_definitions(-DTIMING -DNLPTIMING)
endif(WITH_TIMING)

if(WITH_VERBOSE)
	add_definitions(-DVERBOSE)
endif(WITH_VERBOSE)

if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
   #set(CMAKE_CXX_COMPILER "mpicxx")
   #set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC")
else(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
   message( FATAL_ERROR "Operating system not supported")
endif(${CMAKE_SYSTEM_NAME} MATCHES "Linux")

# Require a Fortran compiler. MA57 is built with this.
# TODO we actually only need to know which Fortran runtime libs to link, if the MA57 lib does not link them yet
# TODO with autotools, there is a macro to find these libs, what does cmake provide?
enable_language(Fortran)

# Detect which compiler is being used
# TODO: probably it suffices to only require Fortran when MA27/MA57 is present?
if(CMAKE_Fortran_COMPILER_ID STREQUAL "IntelLLVM" OR CMAKE_Fortran_COMPILER_ID STREQUAL "Intel")
    message(STATUS "Using Intel Fortran (ifx), linking with ifcore")
    set(FORTRAN_LIBRARY "-lifcore")
elseif(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    message(STATUS "Using GNU Fortran (gfortran), linking with gfortran")
    set(FORTRAN_LIBRARY "-lgfortran")
else()
    message(WARNING "Unknown Fortran compiler, may need to set the runtime manually")
    set(FORTRAN_LIBRARY "")
endif()

find_package(ZLIB REQUIRED)

find_package(OpenMP)
if(NOT OpenMP_FOUND)
   message(FATAL_ERROR "Configuration aborted due to missing OpenMP libraries!")
endif(NOT OpenMP_FOUND)
message(STATUS "OpenMP ... found")

if(MATH_LIBS)
	message(STATUS "Using user-defined MATH_LIBS=${MATH_LIBS}")
elseif(IS_DIRECTORY $ENV{EBROOTGCC})
    message(STATUS "Using GNU Compiler MKL")
    #try mkl_avx2 /512
    set(MATH_LIBS "-Wl,--start-group -Wl,--no-as-needed -L$ENV{MKLROOT}/lib/intel64 -lmkl_intel_lp64 -lmkl_lapack95_lp64 -lmkl_sequential -lmkl_core -lgfortran -lpthread -lm -ldl -Wl,--end-group -std=c++11")
    ## mkl advisor                                               -L${MKLROOT}/lib/intel64 -Wl,--no-as-needed -lmkl_intel_ilp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl

    ####set(MATH_LIBS "-Wl,--start-group -Wl,--no-as-needed -L$ENV{MKLROOT}/lib/intel64 -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -lmkl_avx -lmkl_def -lgomp -lgfortran -lpthread -lm -ldl -Wl,--end-group")
    message(STATUS "Using MKLROOT:$ENV{MKLROOT} MATH_LIBS=${MATH_LIBS}")
elseif(IS_DIRECTORY $ENV{EBROOTICCIFORT})
    message(STATUS "Using Intel Compiler MKL")
    #try mkl_avx2 / 512
    set(MATH_LIBS "-Wl,--start-group -L$ENV{MKLROOT}/lib/intel64 -lmkl_intel_lp64 -lmkl_lapack95_lp64 -lmkl_sequential -lmkl_core -liomp5 -lgfortran -lpthread -lm -ldl -Wl,--end-group -std=c++11")
    ###set(MATH_LIBS "-Wl,--start-group -Wl,--no-as-needed -L$ENV{MKLROOT}/lib/intel64 -lmkl_intel_lp64 -lmkl_lapack95_lp64 -lmkl_sequential -lmkl_core -liomp5 -lgfortran -fopenmp -lpthread -lm -Wl,--end-group -std=c++11")
    ###set(MATH_LIBS "-Wl,--start-group  -L$ENV{MKLROOT}/lib/intel64 -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -lmkl_avx -lmkl_def -liomp5 -lpthread -lgfortran -lm -ldl -Wl,--end-group")
    message(STATUS "Using MKLROOT:$ENV{MKLROOT} MATH_LIBS=${MATH_LIBS}")
elseif(IS_DIRECTORY $ENV{MKLROOT})
   set( MATH_LIBS  "-Wl,--start-group $ENV{MKLROOT}/lib/intel64/libmkl_intel_lp64.a $ENV{MKLROOT}/lib/intel64/libmkl_gnu_thread.a $ENV{MKLROOT}/lib/intel64/libmkl_core.a -Wl,--end-group -lgomp -lpthread -lm -ldl -m64" )
   # set(MATH_LIBS "-Wl,--start-group  -L$ENV{MKLROOT}/lib/intel64 -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -Wl,--end-group -lgomp -lgfortran -lm -ldl")
   message(STATUS "Using MKLROOT:$ENV{MKLROOT} MATH_LIBS=${MATH_LIBS}")
else(MATH_LIBS)
    message(STATUS "Searching system path for MATH_LIBS")
    enable_language(Fortran)
    message(STATUS "FC = ${FC}")
    message(STATUS "Fortran compiler name is ${CMAKE_Fortran_COMPILER}")
    message(STATUS "Fortran compiler ID is ${CMAKE_Fortran_COMPILER_ID}")
    find_package(LAPACK REQUIRED)
    message(STATUS " LAPACK_LIBRARIES:  ${LAPACK_LIBRARIES}")
    message(STATUS " CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES:  ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES}")
    set(MATH_LIBS ${LAPACK_LIBRARIES} -ldl -l${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES} ${OpenMP_CXX_FLAGS})
    message(STATUS " MATH_LIBS:  ${MATH_LIBS}")
    find_package(BLAS REQUIRED)
endif(MATH_LIBS)


########################################
# ThirdPartyLibs
########################################
set(SHARED_DIR ${CMAKE_CURRENT_SOURCE_DIR}/ThirdPartyLibs)

set(SOLVERS_FOUND "")

########################################
# MA27
########################################

message(STATUS "Looking for MA27")

if(MA27_LIBRARY)
    # if user specified a library, then use it
    set(HAVE_MA27 TRUE)
    set(SOLVERS_FOUND "${SOLVERS_FOUND} MA27")
    message(STATUS "MA27_LIBRARY = ${MA27_LIBRARY}")

else(MA27_LIBRARY)
    # look for MA27 source in user-given MA27_DIR or under ThirdPartyLibs/MA27/
    if(DEFINED ENV{MA27_DIR})
        set(MA27_DIR "$ENV{MA27_DIR}")
    else(DEFINED ENV{MA27_DIR})
        set(MA27_DIR ${SHARED_DIR}/MA27)
    endif(DEFINED ENV{MA27_DIR})

    # check for MA27 source file to be compiled into PIPS-IPM++
    file(GLOB_RECURSE ma27src ${MA27_DIR}/ma27d.f)
    if(ma27src)
        set(HAVE_MA27 TRUE)
        message(STATUS "Found MA27 source files in ${MA27_DIR}")
    else()
        set(HAVE_MA27 FALSE)
        message(STATUS "Did not find MA27")
    endif()

endif(MA27_LIBRARY)

########################################
# MC30 (used with MA27)
########################################

if(HAVE_MA27)
    message(STATUS "Looking for MC30")

    if(MC30_LIBRARY)
        # if user specified a library, then use it
        set(HAVE_MC30 TRUE)
        message(STATUS "MC30_LIBRARY = ${MC30_LIBRARY}")

    else(MC30_LIBRARY)
        # look for MC30 source in user-given MC30_DIR or under ThirdPartyLibs/MC30/
        if(DEFINED ENV{MC30_DIR})
            set(MC30_DIR "$ENV{MC30_DIR}")
        else(DEFINED ENV{MC30_DIR})
            set(MC30_DIR ${SHARED_DIR}/MC30)
        endif(DEFINED ENV{MC30_DIR})

        # check for MC30 source file to be compiled into PIPS-IPM++
        file(GLOB_RECURSE mc30src ${MC30_DIR}/mc30d.f)
        if(mc30src)
            set(HAVE_MC30 TRUE)
            message(STATUS "Found MC30 source files in ${MC30_DIR}")
        else()
            set(HAVE_MC30 FALSE)
            message(STATUS "Did not find MC30")
        endif()
    endif(MC30_LIBRARY)
endif(HAVE_MA27)

########################################
# MA57
########################################
message(STATUS "Looking for MA57")

if(MA57_LIBRARY)
    # if user specified a library, then use it
    set(HAVE_MA57 TRUE)
    set(SOLVERS_FOUND "${SOLVERS_FOUND} MA57")
    message(STATUS "MA57_LIBRARY = ${MA57_LIBRARY}")

else(MA57_LIBRARY)
    # look for MA57 source in user-given MA57_DIR or under ThirdPartyLibs/MA57/
    if(DEFINED ENV{MA57_DIR})
        set(MA57_DIR "$ENV{MA57_DIR}")
    else(DEFINED ENV{MA57_DIR})
        set(MA57_DIR ${SHARED_DIR}/MA57)
    endif(DEFINED ENV{MA57_DIR})

    # check for MA57 source files to be compiled into PIPS-IPM++
    file(GLOB_RECURSE ma57src ${MA57_DIR}/ma57d.f ${MA57_DIR}/ddeps.f)
    if(ma57src)
        set(HAVE_MA57 TRUE)
        message(STATUS "Found MA57 source files in ${MA57_DIR}")
    else()
        set(HAVE_MA57 FALSE)
        message(STATUS "Did not find MA57")
    endif()

    # if MA57 source exists, then check for METIS dependency
    if(HAVE_MA57)
        find_library(METIS_LIBRARY metis)
        if(METIS_LIBRARY)
            find_path(METIS_INCLUDE_DIR metis.h)
            if(METIS_INCLUDE_DIR)
                message(STATUS "Found METIS lib ${METIS_LIBRARY} and metis.h in ${METIS_INCLUDE_DIR}")
                set(HAVE_METIS TRUE)
            else(METIS_INCLUDE_DIR)
                message(STATUS "No METIS header file found. MA57 will not use METIS.")
                set(HAVE_METIS FALSE)
            endif(METIS_INCLUDE_DIR)
        else(METIS_LIBRARY)
            message(STATUS "No METIS library found. MA57 will not use METIS.")
            set(HAVE_METIS FALSE)
        endif(METIS_LIBRARY)
    endif(HAVE_MA57)
endif(MA57_LIBRARY)

########################################
# MUMPS
########################################

message(STATUS "Looking for MUMPS")
if(DEFINED ENV{MUMPS_DIR})
   set(MUMPS_DIR "$ENV{MUMPS_DIR}")
else(DEFINED ENV{MUMPS_DIR})
   set(MUMPS_DIR ${SHARED_DIR}/MUMPS)
endif(DEFINED ENV{MUMPS_DIR})

find_library(MUMPS_D_LIBRARY dmumps PATHS ${MUMPS_DIR}/lib)

find_path(MUMPS_INCLUDE_DIR NAME dmumps_c.h HINTS ${MUMPS_DIR}/include)

if( MUMPS_D_LIBRARY AND MUMPS_INCLUDE_DIR )
   set(HAVE_MUMPS TRUE)
   set(SOLVERS_FOUND "${SOLVERS_FOUND} MUMPS")
   message(STATUS "MUMPS_D_LIBRARY = ${MUMPS_D_LIBRARY}")
   message(STATUS "MUMPS_INCLUDE_DIR = ${MUMPS_INCLUDE_DIR}")
else( MUMPS_D_LIBRARY AND MUMPS_INCLUDE_DIR )
   set(HAVE_MUMPS FALSE)
   message(STATUS "Did not find MUMPS library or headers")
endif( MUMPS_D_LIBRARY AND MUMPS_INCLUDE_DIR )

########################################
# MKL_PARDISO Solver
########################################
if( WITH_MKL_PARDISO )
   message(STATUS "Looking for MKL_PARDISO")

   if( IS_DIRECTORY $ENV{MKLROOT} )
      find_library(MKL_INTEL_LP64_LIBRARY NAME libmkl_intel_lp64.a HINTS $ENV{MKLROOT}/lib/intel64)
      find_library(MKL_CORE_LIBRARY NAME libmkl_core.a HINTS $ENV{MKLROOT}/lib/intel64)
      find_library(MKL_SEQUENTIAL_LIBRARY NAME libmkl_sequential.a HINTS $ENV{MKLROOT}/lib/intel64)
      find_path(MKL_INCLUDE_DIR $ENV{MKLROOT}/include)

      if( !MKL_INTEL_LP64_LIBRARY OR !MKL_CORE_LIBRARY OR !MKL_SEQUENTIAL_LIBRARY OR !MKL_INCLUDE_DIR )
         message(STATUS "Did not find MKL_PARDISO" )
         set( HAVE_MKL_PARDISO FALSE )
      else( !MKL_INTEL_LP64_LIBRARY OR !MKL_CORE_LIBRARY OR !MKL_SEQUENTIAL_LIBRARY OR !MKL_INCLUDE_DIR )
         set( HAVE_MKL_PARDISO TRUE )
         set(SOLVERS_FOUND "${SOLVERS_FOUND} MKL_PARDISO")
         set(MKL_PARDISO_LIBS "-Wl,--start-group ${MKL_INTEL_LP64_LIBRARY} ${MKL_CORE_LIBRARY} ${MKL_SEQUENTIAL_LIBRARY} -Wl,--end-group -lgfortran -lpthread -lm")
         message(STATUS "MKL_INTEL_LP64_LIBRARY = ${MKL_INTEL_LP64_LIBRARY}")
         message(STATUS "MKL_CORE_LIBRARY = ${MKL_CORE_LIBRARY}")
         message(STATUS "MKL_SEQUENTIAL_LIBRARY = ${MKL_SEQUENTIAL_LIBRARY}")
         message(STATUS "MKL_INCLUDE_DIR = ${MKL_INCLUDE_DIR}")
      endif( !MKL_INTEL_LP64_LIBRARY OR !MKL_CORE_LIBRARY OR !MKL_SEQUENTIAL_LIBRARY OR !MKL_INCLUDE_DIR )
   else( IS_DIRECTORY $ENV{MKLROOT} )
      message( STATUS "Did not find MKL_PARDISO")
      set( HAVE_MKL_PARDISO FALSE )
   endif( IS_DIRECTORY $ENV{MKLROOT} )
else( WITH_MKL_PARDISO )
   message( STATUS "NOT looking for MKL_PARDISO")
   set( HAVE_MKL_PARDISO FALSE )
endif( WITH_MKL_PARDISO )

########################################
# Schenk PARDISO
########################################
if( NOT WITH_MKL_PARDISO )
   message(STATUS "Looking for Schenk PARDISO")

   if(DEFINED ENV{PARDISO_DIR})
      set(PARDISO_DIR "$ENV{PARDISO_DIR}")
   else(DEFINED ENV{PARDISO_DIR})
      set(PARDISO_DIR ${SHARED_DIR}/PARDISO/src)
   endif(DEFINED ENV{PARDISO_DIR})

   find_library(PARDISO_LIBRARY NAME libpardiso.so HINTS ${PARDISO_DIR})

   if( PARDISO_LIBRARY )
      set(HAVE_PARDISO TRUE)
      set(SOLVERS_FOUND "${SOLVERS_FOUND} SCHENK_PARDISO")
      message( STATUS "PARDISO_LIBRARY = ${PARDISO_LIBRARY}")
   else( PARDISO_LIBRARY )
      set(HAVE_PARDISO FALSE)
      message(STATUS "Did not find Schenk PARDSIO")
   endif( PARDISO_LIBRARY )
else( NOT WITH_MKL_PARDISO )
   message(STATUS "NOT looking for Schenk PARDISO")
   set(HAVE_PARDISO FALSE)
endif( NOT WITH_MKL_PARDISO )


########################################
# print solvers found or abort if none
########################################
if( !HAVE_MA27 AND !HAVE_MA57 AND !HAVE_MUMPS AND !HAVE_MKL_PARDISO AND !HAVE_PARDISO )
   message( FATAL_ERROR "Did not find any of the supported linear solvers - cannot build PIPSIPMpp..")
else( !HAVE_MA27 AND !HAVE_MA57 AND !HAVE_MUMPS AND !HAVE_MKL_PARDISO AND !HAVE_PARDISO )
   message( STATUS "Found the following solvers: ${SOLVERS_FOUND}")
endif( !HAVE_MA27 AND !HAVE_MA57 AND !HAVE_MUMPS AND !HAVE_MKL_PARDISO AND !HAVE_PARDISO )

if( HAVE_MA27 )
   add_definitions( -DWITH_MA27 )
endif( HAVE_MA27 )

if( HAVE_MA57 )
   add_definitions( -DWITH_MA57 )
endif( HAVE_MA57 )

if( HAVE_MUMPS )
   add_definitions( -DWITH_MUMPS )
endif( HAVE_MUMPS )

if( HAVE_MKL_PARDISO )
   add_definitions( -DWITH_MKL_PARDISO )
endif( HAVE_MKL_PARDISO )

if( HAVE_PARDISO )
   add_definitions( -DWITH_PARDISO )
endif( HAVE_PARDISO )
###############################################################################
###############################################################################

add_subdirectory(PIPS-IPM)

##########################################################
# CMake Tests
##########################################################
if(WITH_MAKETEST)
   enable_testing()

   include(GoogleTest)
   add_subdirectory(PIPS-IPM/Test/)

   #add_test(NAME PIPS-IPM-linkingConsTest COMMAND sh ${PROJECT_SOURCE_DIR}/PIPS-IPM/Test/pipsipmLinkConsTest.sh $<TARGET_FILE:pipsipmCallbackExample> )
endif(WITH_MAKETEST)


get_directory_property( DirDefs DIRECTORY ${CMAKE_SOURCE_DIR} COMPILE_DEFINITIONS )

foreach( d ${DirDefs} )
    message( STATUS "Found Define: " ${d} )
endforeach()

message(STATUS "CMAKE_CXX_COMPILER: ${CMAKE_CXX_COMPILER}")
message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
message(STATUS "CMAKE_CXX_STANDARD_LIBRIES: ${CMAKE_CXX_STANDARD_LIBRARIES}")
message(STATUS "CMAKE_LIBRARY_PATH: ${CMAKE_LIBRARY_PATH}")
message(STATUS "CMAKE_EXE_LINKER_FLAGS: ${CMAKE_EXE_LINKER_FLAGS}")
get_property(inc_dirs DIRECTORY PROPERTY INCLUDE_DIRECTORIES)
message(STATUS "${inc_dirs}")
get_property(link_dirs DIRECTORY PROPERTY LINK_DIRECTORIES)
message(STATUS "${link_dirs}")
