# C interface

C interface for the solver PIPS-IPM++

## Language wrappers around the C interface
- Julia: [PIPSIPMpp.jl](https://gitlab.com/votre-compte/PIPSIPMpp.jl)
- Rust ?

## Run the C interface callbacks test
## test_pips_c_api.c
 
Julia mirror of `callbackExample.cpp` using the PIPS-IPM++ C API.
Defines the same bordered block-diagonal LP and expects objective = 14.0.
 
## Prerequisites
 
- PIPS-IPM++ compiled with Panua-Pardiso
- MPI installed (OpenMPI or MPICH)
- Panua license at `$HOME/panua.lic`
## Compile
 
```bash
cd /path/to/pips-ipmpp/build
cmake ..
make test_c_interface
```
 
The binary is at:
```
build/PIPS-IPM/Core/Interface/C/test_c_interface
```
 
## Run
```bash
mpirun -n 4 ./test_c_interface
```

## Note on options
 
`callbackExample.cpp` sets `PRESOLVE=0` and `SCALER=geometricmean` before
solving. To reproduce the exact same solver output, add a `PIPSIPMpp.opt`
file in the build directory:
 
```
PRESOLVE 0
SCALER geometricmean
```