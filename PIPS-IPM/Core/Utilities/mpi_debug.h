#pragma once

#include <mpi.h>
#include <iostream>
#include <cstdlib>
#include <sstream>
#include <iomanip>

#ifdef __linux__
#include <execinfo.h>
#include <cxxabi.h>
#include <dlfcn.h>
#endif

class MPIErrorHandler {
public:
    static void init() {
        MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    }

    static void check(int result, const char* expr, const char* file, int line) {
        if (result != MPI_SUCCESS) {
            print_error(result, expr, file, line);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

private:
    static void print_error(int result, const char* expr, const char* file, int line) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        char error[MPI_MAX_ERROR_STRING];
        int len;
        MPI_Error_string(result, error, &len);

        std::cerr << std::endl;
        std::cerr << "==========================================" << std::endl;
        std::cerr << "MPI ERROR on Rank " << rank << std::endl;
        std::cerr << "==========================================" << std::endl;
        std::cerr << "File:    " << file << ":" << line << std::endl;
        std::cerr << "Call:    " << expr << std::endl;
        std::cerr << "Error:   " << error << std::endl;
        std::cerr << std::endl;

        print_clean_stack_trace();

        std::cerr << "==========================================" << std::endl;
    }

    static void print_clean_stack_trace() {
        #ifdef __linux__
        std::cerr << "Stack Trace:" << std::endl;

        const int max_frames = 50;
        void* frames[max_frames];

        int frame_count = backtrace(frames, max_frames);
        if (frame_count <= 0) {
            std::cerr << "  (no stack trace available)" << std::endl;
            return;
        }

        char** symbols = backtrace_symbols(frames, frame_count);
        if (!symbols) {
            std::cerr << "  (could not get symbols)" << std::endl;
            return;
        }

        // Print frames with cleaner formatting
        for (int i = 2; i < frame_count && i < 25; i++) {
            std::string symbol = symbols[i];

            // Extract just the function name if possible
            size_t start = symbol.find('(');
            size_t end = symbol.find('+');

            if (start != std::string::npos && end != std::string::npos && start < end) {
                std::string mangled = symbol.substr(start + 1, end - start - 1);

                int status = 0;
                char* demangled = abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &status);

                if (status == 0 && demangled) {
                    // Clean output: just function name
                    std::cerr << "  " << std::setw(2) << (i-2) << ": " << demangled << std::endl;
                    free(demangled);
                } else {
                    // Show mangled name without the offset
                    std::cerr << "  " << std::setw(2) << (i-2) << ": " << mangled << std::endl;
                }
            } else {
                // Raw symbol if parsing fails
                std::cerr << "  " << std::setw(2) << (i-2) << ": " << symbol << std::endl;
            }
        }

        free(symbols);
        #else
        std::cerr << "  (stack trace only available on Linux)" << std::endl;
        #endif
    }
};

// Macros
#ifndef NDEBUG
    #define MPI_CALL(expr) MPIErrorHandler::check((expr), #expr, __FILE__, __LINE__)
#else
    #define MPI_CALL(expr) (expr)
#endif

#define MPI_SAFE(expr) MPIErrorHandler::check((expr), #expr, __FILE__, __LINE__)