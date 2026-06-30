# C interface for the PIPS-IPM++ solver

By using this extension, you will be able to call the [PIPS-IPM++ solver](https://gitlab.com/marjorielptt/pips-ipmpp) from your C code.
 
## Relationship to pipstools

This wrapper uses the **callback-based interface** which means that the user provides the block structure directly in memory. This is different from the pipstools pipeline which detects block structure automatically from MPS files.

## Prerequisites
 
- Install MPI (OpenMPI or MPICH)
- Request a supported linear solver license (MA57, MA27, MA30 or Panua-Pardiso) as explained in the [PIPS-IPM++ documentation](https://pips-ipmpp.gitlab.io/COMPILE.html)

## Compiling
 
```bash
# Clone the repository
git clone https://gitlab.com/marjorielptt/pips-ipmpp.git
cd pips-ipmpp

# Create and enter the build directory
mkdir build
cd build

# Configure
cmake .. -DCMAKE_BUILD_TYPE=Release

# Compile the C interface shared library
make PIPSIPMCInterface
```
 
The compiled library is located at:
```
build/PIPS-IPM/Core/Interface/C/libPIPSIPMCInterface.so
```

All the available functions and PipsStatus return codes are summarized in [PIPSIPMCInterface.h](https://gitlab.com/marjorielptt/pips-ipmpp/-/blob/main/PIPS-IPM/Core/Interface/C/PIPSIPMCInterface.h?ref_type=heads).

#### A callbacks file example : test_c_interface.c
 
 To be sure that you installed the library correctly, please run the following test file. 

[test_c_interface.c](https://gitlab.com/marjorielptt/pips-ipmpp/-/blob/main/PIPS-IPM/Core/Interface/C/test_c_interface.c?ref_type=heads) is a C mirror of the C++ file [callbackExample.cpp](https://gitlab.com/marjorielptt/pips-ipmpp/-/blob/main/PIPS-IPM/Drivers/CallbackExample/callbackExample.cpp?ref_type=heads) using the C interface of PIPS-IPM++.

##### Compile the test

```bash
cd build
make test_c_interface
```

##### Run the test
```bash
mpirun -n 2 ./test_c_interface
```

## Usage

### Typical callbacks file

Here is a typical C file using the interface:

```c
#include "PIPSIPMCInterface.h"
#include 

/* 1. Define your user data */
typedef struct { int nBlocks; } MyData;

/* 2. Define your callbacks */
int cb_n(void* data, int id, int* val) {
    *val = 2; /* number of variables per block */
    return 0;
}
/* ... other callbacks ... */

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    MyData data = { 2 };

    /* 3. Fill the callbacks struct */
    PipsNodeCallbacks root_cb = {
        .n         = cb_n,
        /* ... other callbacks ... */
        .user_data = &data
    };
    PipsNodeCallbacks block_cb = root_cb;

    /* 4. Set options */
    pips_set_bool_option("PRESOLVE", 0);
    pips_set_string_option("SCALER", "geometricmean");

    /* 5. Create tree and solver */
    void* tree   = pips_tree_create(2, &root_cb, &block_cb);
    void* solver = pips_solver_create(tree, NULL);

    /* 6. Solve */
    pips_solve(solver);

    /* 7. Get results */
    double obj = pips_get_objective(solver);
    printf("Objective: %g\n", obj);

    /* 8. Cleanup */
    pips_solver_destroy(solver);
    pips_tree_destroy(tree);

    MPI_Finalize();
    return 0;
}
```

#### Compile your file

```bash
mpicc your_file.c \
    -I/path/to/pips-ipmpp/PIPS-IPM/Core/Interface/C \
    -L/path/to/build/PIPS-IPM/Core/Interface/C \
    -lPIPSIPMCInterface \
    -Wl,-rpath,/path/to/build/PIPS-IPM/Core/Interface/C \
    -o your_program
```

#### Run your file

```
mpirun -n nb_processes ./your_program
```

## Additional interfaces
Here is a list of PIPS-IPM++ other interfaces based on this C interface :
- Julia : [pipsipmpp.jl](https://gitlab.com/marjorielptt/pipsipmpp.jl.git)
- Python : not published yet
- Rust : not published yet

## Contribution

This interface is a contribution to the
[PEREGRINE Hackathon 2026](https://www.zib.de/other/PIPS-Hackathon/).

**Author:** Marjorie Lapointe  
**Language:** C/C++  
**Last version:** June 2026
