# What is PIPS-IPM++?

PIPS-IPM++ is a (MPI + OpenMP) parallel interior-point method for doubly bordered block diagonal Linear Programs (QPs with linear constraints are currently not supported - we could do that if wished for). For more information on the current algorithm implemented in PIPS and on how to use it, see [here](https://opus4.kobv.de/opus4-zib/files/7432/ip4energy.pdf). There exist two general purpose interfaces to PIPS-IPM++, one via [GAMS](https://www.gams.com/) (thus a GAMS license is required) and one established with the [METIS-project](https://www.fz-juelich.de/ias/jsc/EN/Research/Projects/_projects/metis.html) (on branch PyomoToPIPS). We encourage and support writing additional interfaces, too.

PIPS-IPM++ is a (highly modified) derivative of the [PIPS](https://github.com/Argonne-National-Laboratory/PIPS) solver originally developed at Argonne National Laboratory. You can find our most recent publications [here](https://www.sciencedirect.com/science/article/abs/pii/S0377221721005944) and [here](https://www.springerprofessional.de/en/first-experiments-with-structure-aware-presolving-for-a-parallel/18413092).

# How to cite PIPS-IPM++?
To cite PIPS-IPM++, please use [this article](https://www.sciencedirect.com/science/article/abs/pii/S0377221721005944). Its bibtex entry is:

   ```
@article{rehfeldt2021massively,
    title={A massively parallel interior-point solver for LPs with generalized arrowhead structure, and applications to energy system models},
    author={Rehfeldt, Daniel and Hobbie, Hannes and Sch{\"o}nheit, David and Koch, Thorsten and M{\"o}st, Dominik and Gleixner, Ambros},
    journal={European Journal of Operational Research},
    year={2021},
    publisher={Elsevier}
}
   ```

# INSTALLATION Instructions

Note that at this point we only support installation on Linux systems.

## General installation instructions
1. Install the packages **wget**, **cmake** and **mpich2**.
You can get them via the following command (xxxx stands for the name of the package):
In Linux (Ubuntu):\
   ```
   (sudo) apt install xxxx
   ```
   Note that PIPS-IPM++ (and its third-party libraries) heavily rely on a proper installation of **lapack** and **blas**. The correct libraries can be provided to PIPS' cmake in 3 ways (priority as follows):
 * The user can pass the variable MATH_LIBS to cmake passing all necessary linker information for custom defined lapack and blas to be used.
 * The user can define the environment variable MKLROOT to make PIPS use the Intel MKL libraries (suitable for Intel processing units). This environment variable can and should be set correctly by one of the scripts provided by Intel with each of its installations of MKL (for more information we recommend checking out the Intel MKL installation instructions).
 * The user must not pass/define anything and cmake will try to automatically find blas and lapack on the system (if installed).
Either way, the cmake output shows the finally chosen lapack/blas routines.

 2. Check out the current PIPS-IPM++ "master" **pipsipm** (or **PyomoToPIPS** to use the Pyomo-Interface):
   ```
   git checkout linking-zib-pardiso-hierarchical
   ```
    It is vital that you check out the corresponding branch first since some of the installation scripts further down might have been modified in between branches. If you have run a script before checking out linking-zib-pardiso-hierarchical and get errors from cmake later on, please delete the content of said folders and rerun the correct scripts. In addition it might help to delete the file CMakeCache.txt in you build folder (further down).


3. Go to the following folders and run the script wgetXXX.sh: **ThirdPartyLibs/METIS**.\
    For an example, use the command ```sh wgetMETIS.sh``` in the folder ThirdPartyLibs/METIS.

**NOTE:** At least one of the solvers MA27, MA57 or PARDISO must be available in order to proceed! So you must got through at least step 4 or 5!
Even though this step is theoretically optional, we **highly recommend** using PARDISO for proper performance of PIPS-IPM++. Currently MA27 and MA57 are not well integrated and tested (creating the folder will become deprecated in the future).

4. **OPTIONAL:** Obtain a **PARDISO** (best >= 7.2) license and download PARDISO from [here](http://www.pardiso-project.org/).

    Copy the correct PARDISO library (the one compiled with GNU - this step might depend on your system and which version of gclib is used there - check out [this stack overflow answer](https://stackoverflow.com/questions/57155333/undefined-reference-to-log2fglibc-2-27-undefined-reference-to-logfglibc-2-2/61729571#61729571) for more info) as **libpardiso.so** into the folder ThirdPartyLibs/PARDISO/src.
   ```
   cp pardiso_lib_name <pips_root>/ThirdPartyLibs/PARDISO/src
   ```
    Either copy the license (in a file named pardiso.lic) into your home directory or alternatively into the directory from which pips will be run, or (recommended) set the environment variable PARDISO_LIC_PATH to the folder where the pardiso.lic file can be found (see also the [pardiso user guide](https://pardiso-project.org/manual/manual.pdf)).

5. **OPTIONAL:** Download **MA27** and/or **MA57** from HSL, put the .tar.gz in the correct folder ThirdPartyLibs/MAXX and run the respective install scripts (see ThirdPartyLibs/MA27/README.txt and ThirdPartyLibs/MA57/README.txt for more details.)

6. We should now be able to **compile PIPS-IPM++**. Assuming we are trying to install PIPS-IPM++ in the folder <pips_root>/build, where
   <pips_root> is the root installation folder, use the following commands to configure and install PIPS:
    ```
    cd <pips_root>
    mkdir build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=RELEASE
    make
    ```
    Alternatively:
    ```
    -DCMAKE_BUILD_TYPE=DEBUG
    ```
    Note: the ```cmake ..``` command should display a list of all solvers you installed. If your solver is not printed there, it cannot be found and you might want to reconcile with steps 4 or 5.


7. Now the build directory should contain an executable called **pipsipmCallbackExample**. Run this to run PIPS for the first time and check whether everything is working.

## Running PIPS-IPM++

The actual PIPS-IPM++ executable is **gmspips** (or **pipsipmPyomo**). Consult the [best practice guide](https://gitlab.com/beam-me/bpg) Chapter 4.3 in order to learn on how to annotate models in GAMS and how to split them into multiple files so that PIPS-IPM++ can handle them.

1.  We assume that you already have a split model in SOMEFOLDER named model0.gdx, model1.gdx, ..., modelN.gdx where N is the number of blocks in your problem.
    A typical call to PIPS-IPM++ running on **n processes** to solve the model looks like:
    ```
    mpirun -np n PIPSMAINPATH/build/gmspips N+1 SOMEFOLDER/model
    ```
    Note that the actual MPI command **mpirun** might differ depending on your system and MPI installation (it could be **srun** etc.). You can also run PIPS sequentially (leaving out the ```mpirun -np n``` part) but that would somehow defeat its purpose.
    \
    When running **pipsipmPyomo** nothing really changes, except:

 * currently, the files have to be named Block0.txt, Block1.txt, ..., BlockN.txt
 * instead of **N+1** the value **N** (so the actual amount of blocks must be specified)

    A typical call to **pipsipmPyomo** thus has the form:
    ```
    mpirun -np n PIPSMAINPATH/build/gmspips N SOMEFOLDER/Block stepLp
    ```
2. The **PIPSIPMpp.opt** file is PIPS-IPM++ option file.
    Upon starting, PIPS-IPM++ will look for a file called PIPSIPMpp.opt in the current working directory (the directory where it is run from) and read in its options. Each line has the following structure:
    ```
    PARAMETERNAME VALUE
    ```
    where ```PARAMETERNAME``` is the name of the parameter to set and ```VALUE``` the value to set it to.

    The interested user can find numerous parameters and short descriptions below, but expert knowledge of PIPS-IPM++ is currently required here and if in doubt, one should contact the developers (until a concise guide is available).

    We recommend setting the following options:
    ```
    SCALER geometricmean
    IP_METHOD primal-dual
    ```
    These enable geometric mean scaling and the use of primal and dual step lengths in the interior-point method.

    Parameters can also be set on the command line by using argument `--PARAMETERNAME=VALUE`.

3. The **number of threads** used by each MPI process in PIPS-IPM++ can be controlled by setting the environment variable ```OMP_NUM_THREADS```. PIPS-IPM++ will complain if this variable is not set. Best performance (from our point of view) can currently be achieved by setting:
    ```
    export OMP_NUM_THREADS=2
    ```
    but a value of 1 is also fine and generally performance will depend on your instances.

### Available Options

| Name | Default | Range | Type | Description |
| :--- | ------: | ----: | ---- | :---------- |
| ALLREDUCE_SCHUR_COMPLEMENT | false | | boolean | whether the Schur-Complement should be allreduced to all processes instead of only a single one |
| FILTER_VERBOSE | false | | boolean | whether to be verbose in Filter strategy |
| FRIEDLANDER_ORBAN_REGULARIZATION_DUAL_MIN | 1e-10 | &ge; 0 | real | minimal FriedlanderOrban regularization for dual part |
| FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Y | 1 | &ge; 0 | real | initial FriedlanderOrban regularization for dual equalities part |
| FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_DUAL_Z | 1 | &ge; 0 | real | initial FriedlanderOrban regularization for dual inequalities part |
| FRIEDLANDER_ORBAN_REGULARIZATION_INITIAL_PRIMAL | 1 | &ge; 0 | real | initial FriedlanderOrban regularization for primal part |
| FRIEDLANDER_ORBAN_REGULARIZATION_PRIMAL_MIN | 1e-10 | &ge; 0 | real | minimal FriedlanderOrban regularization for primal part |
| GONDZIO_MAX_CORRECTORS | 3 | &ge; 0 | int | limit on number of computed Gondzio correctors |
| GONDZIO_STOCH_ADAPTIVE_LINESEARCH | true | | boolean | whether adaptive linesearch should be applied in the GondzioStoch solvers |
| GONDZIO_STOCH_ADDITIONAL_CORRECTORS_MAX | 1 | &ge; 0 | int | maximal number of additional corrector steps to apply (in addition to the still existing gondzio corrector limit) |
| GONDZIO_STOCH_ADDITIONAL_CORRECTORS_SMALL_VARS | true | | boolean | whether to apply additional corrector steps for small complementarity pairs |
| GONDZIO_STOCH_FIRST_ITER_SMALL_CORRECTORS | 10 | &ge; 0 | int | first iteration at which to look for small corrector steps |
| GONDZIO_STOCH_FREQUENCY_PUSH_CONVERGED_VARS | 4 | &ge; 0 | int | frequency by which converged variables should be pushed away from their bounds |
| GONDZIO_STOCH_MAX_ALPHA_SMALL_CORRECTORS | 0.95 | &ge; 0 | real | maximal alpha for the IPM to try and apply small corrector steps |
| GONDZIO_STOCH_MU_LIMIT_PUSH_CONVERGED_VARS | 0.001 | &ge; 0 | real | from which value of mu on should converged variables be pushed away from their bounds |
| GONDZIO_STOCH_N_LINESEARCH | 10 | &ge; 0 | int | number of linesearch points if GONDZIO adaptive linesearch is enabled |
| GONDZIO_STOCH_PUSH_CONVERGED_VARS_FROM_BOUND | false | | boolean | whether to push relatively early converged variables away from their bounds artificially |
| GONDZIO_STOCH_USE_DYNAMIC_CORRECTOR_SCHEDULE | false | | boolean | whether to schedule the amount of Gondzio correctors dynamically; invalidates the max correctors setting |
| HIERARCHICAL | false | | boolean | whether to use the hierarchical approach |
| HIERARCHICAL_APPLY_SPLIT | true | | boolean | whether to apply splits in the hierarchical approach |
| HIERARCHICAL_APPROACH_N_LAYERS | 2 | &ge; 1 | int | number of layers in hierarchical approach; 1: only dense border, 2: dense border + 1 additional layer, ... |
| HIERARCHICAL_FORCE_N_SUBROOTS | -1 | &ge; -1 | int | force a number of subroots for the hierarchical approach instead of the automatic detection; do not use |
| HIERARCHICAL_MOVE_A0_TO_DENSE_LAYER | false | | boolean | whether to move matrix A0 to the dense layer in the hierarchical approach |
| HIERARCHICAL_PRINT_HIER_DATA | false | | boolean | whether to print hierarchical approach problem data |
| HIERARCHICAL_TESTING | false | | boolean | whether to activate some debugging of the hierarchical approach |
| INNER_SC_SOLVE | none | none, iterref, bicgstab | string | controls the type of error absorption/correction at the inner level when solving with the dense Schur complement; currently must be left at none (#51); none: no error correction; iterref: iterative refinement; bicgstab: BiCGStab |
| IPM_MAX_ITER | 300 | &ge; 0 | int | iteration limit for interior point method |
| IPM_PRINT_LINEAR_SYSTEM_DIAGONAL_STATISTICS | false | | boolean | whether to print statistics on diagonal of linear system |
| IPM_TIMELIMIT | -1 | &ge; -1 | real | time limit in seconds for interior point method, or -1 for no limit |
| IPOPT_REGULARIZATION_MAX_PRIMAL | 1e+40 | &ge; 1 | real | maximal Ipopt regularization |
| IPOPT_REGULARIZATION_MIN_PRIMAL | 1e-20 | &ge; 0 | real | minimal Ipopt regularization |
| IP_ACCURACY_REDUCED | false | | boolean | whether to use reduced termination tolerance (mu and residual) for interior point method |
| IP_METHOD | primal | primal, primal-dual | string | interior point method to use; primal: primal method; primal-dual: primal-dual method |
| IP_PRINT_TIMESTAMP | true | | boolean | whether to print timestamp when reporting interior point status |
| IP_STEPLENGTH_CONSERVATIVE | false | | boolean | whether to use a more conservative steplength heuristic (smaller steplength_factor and gamma_f) |
| LINEARSOLVER_LEAF_VERBOSE | 0 | &ge; 0 | int | log verbosity level for linear solver for leaf system |
| LINEARSOLVER_ROOT_VERBOSE | 0 | &ge; 0 | int | log verbosity level for linear solver for root system |
| LINEAR_DENSE_SOLVER | indefinite | indefinite, saddle, psd | string | solver for dense linear systems; indefinite: solver for symmetric indefinite systems; saddle: specialized LDL^T solver for saddle point systems; psd: solver for symmetric positive-definite systems |
| LINEAR_LEAF_SOLVER | ma57 | ma57, ma27 | string | solver for linear systems in leafs; ma57: HSL MA57; ma27: HSL MA27 |
| LINEAR_ROOT_SOLVER | ma57 | ma57, ma27 | string | solver for linear system in root; ma57: HSL MA57; ma27: HSL MA27 |
| LINEAR_SUB_ROOT_SOLVER | ma57 | ma57, ma27 | string | solver for linear system in sub-root; ma57: HSL MA57; ma27: HSL MA27 |
| OUTER_BICG_DYNAMIC_TOL | true | | boolean | whether to choose BiCGStab tolerance dynamically (according to iteration number) |
| OUTER_BICG_EPSILON | 1e-15 | &ge; 0 | real | minimal convergence tolerance for BiCGStab |
| OUTER_BICG_MAX_ITER | 75 | &ge; 0 | int | limit on BiCGStab iterations |
| OUTER_BICG_MAX_NORMR_DIVERGENCES | 4 | &ge; 0 | int | number of consecutive BiCGStab iterations without improvement in residual norm; BiCGStab stops with DIVERGED status if this is reached |
| OUTER_BICG_MAX_STAGNATIONS | 4 | &ge; 0 | int | number of consecutive BiCGStab iterations with tiny step length (determined by OUTER_BICG_EPSILON); BiCGStab stops with STAGNATION status if this is reached |
| OUTER_BICG_PRINT_STATISTICS | false | | boolean | whether to print BiCGStab statistics (system and residual norms) |
| OUTER_BICG_TOL | 1e-10 | &ge; 0 | real | BiCGStab tolerance if OUTER_BICG_DYNAMIC_TOL is disabled |
| OUTER_SOLVE | bicgstab | none, iterref, bicgstab | string | controls the type of error absorption at the outer level of the linear system; none: no error absorption (OOQP works just fine); iterref: iterative refinement (used when error absorption is also done at a lower level, for example in the solve with the dense Schur complement); bicgstab: BiCGStab with the factorization as preconditioner |
| OUTER_SOLVE_REFINE_ORIGINAL_SYSTEM | false | | boolean | whether to compute residuals for the original instead of the regularized system for refinement at the outer level |
| PARDISO_FOR_GLOBAL_SC | true | | boolean | whether to use PARDISO to exploit the linking structure of the global Schur-Complement |
| PARDISO_NITERATIVE_REFINS | -1 | &ge; -1 | int | number of iterative refinements (PARDISO iparm[7]); -1 for automatic choice (currently 8) |
| PARDISO_NITERATIVE_REFINS_ROOT | -1 | &ge; -1 | int | number of iterative refinements for root system (PARDISO iparm[7]); -1 for automatic choice (currently 8) |
| PARDISO_PIVOT_PERTURBATION | -1 | &ge; -1 | int | exponent x for pivot perturbation 10^{-x} * &#124;A&#124;_inf (PARDISO iparm[9]); -1 for automatic choice (currently 8) |
| PARDISO_PIVOT_PERTURBATION_ROOT | -1 | &ge; -1 | int | exponent x for pivot perturbation 10^{-x} * &#124;A&#124;_inf for root system (PARDISO iparm[9]); -1 for automatic choice (currently 8) |
| PARDISO_PRECONDITION_SPARSE | false | | boolean | whether to use sparse Preconditioner in Pardiso indefinite solver |
| PARDISO_SPARSE_RHS_LEAF | false | | boolean | whether to pass RHS in sparse form to PARDISO for leaf solves |
| PARDISO_SYMB_INTERVAL | -1 | &ge; -1 | int | trigger PARDISO symbolic analysis any so many iterations; -1 for automatic choice (currently 8) |
| POSTSOLVE | true | | boolean | whether to apply postsolve |
| POSTSOLVE_PRINT_RESIDS | true | | boolean | whether to print the residuals before and after unscaling and before and after postsolve |
| POSTSOLVE_TOLERANCE | 0.0001 | &ge; 0 | real | tolerance used for checking residuals after postsolve |
| PRECONDITION_SPARSIFY | false | | boolean | whether to use distributed sparsification Preconditioner |
| PRECONDITION_SPARSIFY_FAKE | false | | boolean | whether to run distributed Schur complement computation but also deactivate the distributed preconditioner (for debugging only) |
| PRESOLVE | true | | boolean | whether to apply presolve |
| PRESOLVE_ABORTFRAC | 0.0005 | [0, 1] | real | required row/column reductions as a fraction of rows/columns to start another presolving round |
| PRESOLVE_AGGREGATION | true | | boolean | whether to enable the aggregation presolver |
| PRESOLVE_BOUND_STRENGTHENING | true | | boolean | whether to enable the bound strengthening presolver |
| PRESOLVE_BOUND_STR_MAX_ITER | 2 | &ge; 0 | int | maximal number of bound strengthening rounds per presolve round |
| PRESOLVE_BOUND_STR_MAX_PARTIAL_ACTIVITY | 1.79769e+308 | &ge; 0 | real | maximal partial activity to be divided to derive a bound |
| PRESOLVE_BOUND_STR_NUMERIC_LIMIT_BOUNDS | 1e+12 | &ge; 1 | real | maximum absolute value of newly found bound in block matrix to be accepted by bounds strengthening presolver |
| PRESOLVE_BOUND_STR_NUMERIC_LIMIT_ENTRY | 1e-07 | &ge; 0 | real | minimal entry to divide by in order to derive a bound |
| PRESOLVE_COLUMN_FIXATION | true | | boolean | whether to enable the column fixation presolver |
| PRESOLVE_COLUMN_FIXATION_MAX_FIXING_IMPACT | 1e-12 | &ge; 0 | real | maximal impact column fixing can have on the problem (currently ub-lb) |
| PRESOLVE_DUAL_TIGHTENING | true | | boolean | whether to enable the dual bound tightening presolver |
| PRESOLVE_INFINITY | &#8734; |  | real | value for infinity in presolvers |
| PRESOLVE_LINEAR_DEPENDENCIES | true | | boolean | whether to enable the linear dependencies presolver |
| PRESOLVE_MAX_BOUND_ACCEPTED | 1e+10 | &ge; 1 | real | maximal absolute value of newly found bound to be propagated on the row by bounds strengthening presolver |
| PRESOLVE_MAX_ROUNDS | 50 | &ge; 0 | int | maximal number of rounds to apply all presolvers |
| PRESOLVE_MODEL_CLEANUP_MATRIX_ENTRY_IMPACT_FEASDIST | 0.01 | &ge; 0 | real | maximal fraction between absolute value of matrix entry, multiplied by corresponding variables domain width and number of nonzeros in row, and feastol to remove the matrix entry due to having a low impact |
| PRESOLVE_MODEL_CLEANUP_MAX_MATRIX_ENTRY_IMPACT | 0.001 | &ge; 0 | real | maximal absolute value of a matrix entry that is removed from the problem due to having low impact |
| PRESOLVE_MODEL_CLEANUP_MIN_MATRIX_ENTRY | 1e-10 | &ge; 0 | real | maximal absolute value of a matrix entry that is removed from the problem |
| PRESOLVE_PARALLEL_COLUMNS | true | | boolean | whether to enable the parallel columns presolver |
| PRESOLVE_PARALLEL_COLUMNS_TOL_COMPARE_ENTRIES | 1e-08 | &ge; 0 | real | tolerance for considering entries in two different columns to be equal |
| PRESOLVE_PARALLEL_ROWS | true | | boolean | whether to enable the parallel rows presolver |
| PRESOLVE_PARALLEL_ROWS_TOL_COMPARE_ENTRIES | 1e-08 | &ge; 0 | real | tolerance for considering entries in two different rows to be equal |
| PRESOLVE_PERMUTATION | true | | boolean | whether to enable the permutation presolver |
| PRESOLVE_PRINT_PROBLEM | false | | boolean | whether to write the problem to stdout before and after presolve |
| PRESOLVE_RESET_FREE_VARIABLES | false | | boolean | whether to reset free variables' bounds after presolve (given the row implying these bounds was not removed) |
| PRESOLVE_SINGLETON_COLUMNS | true | | boolean | whether to enable the singleton columns presolver |
| PRESOLVE_SINGLETON_COLUMNS_MAX_ROUNDS | 2 | &ge; 0 | int | maximum removal rounds in the singleton column presolver |
| PRESOLVE_SINGLETON_ROWS | true | | boolean | whether to enable the singleton rows presolver |
| PRESOLVE_SINGLETON_ROWS_MAX_ROUNDS | 2 | &ge; 0 | int | maximum removal rounds in the singleton row presolver |
| PRESOLVE_TRACK_COL | false | | boolean | whether to track a column through presolve |
| PRESOLVE_TRACK_COL_INDEX | -1 |  | int | the index of the column to track |
| PRESOLVE_TRACK_COL_NODE | -1 |  | int | the node of the column to track |
| PRESOLVE_TRACK_ROW | false | | boolean | whether to track a row through presolve |
| PRESOLVE_TRACK_ROW_INDEX | -1 |  | int | the index of the row to track |
| PRESOLVE_TRACK_ROW_LINKING | false | | boolean | whether the row to track is in the linking part |
| PRESOLVE_TRACK_ROW_NODE | -1 |  | int | the node of the row to track |
| PRESOLVE_TRACK_ROW_SYSTEM | equalities | equalities, inequalities | string | the system of the row; equalities: equalities; inequalities: inequalities |
| PRESOLVE_TRANSFROM_INEQUALITIES_INTO_EQUALITIES | false | | boolean | whether to transform inequalities into equalities at the end of presolve |
| PRESOLVE_VERBOSITY | 1 | &ge; 0 | int | verbosity of log output of presolve |
| PRINT_TREESIZES_ON_READ | false | | boolean | whether to print matrix sizes when initializing problem |
| REGULARIZATION | false | | boolean | whether to apply regularization to the linear system |
| REGULARIZATION_STRATEGY | friedlander | ipopt, friedlander | string | regularization strategy; ipopt: Ipopt's strategy; friedlander: strategy of Friedlander and Orban |
| REGULARIZATION_VERBOSE | false | | boolean | whether to enable verbose output of regularization |
| SCALER | none | none, equilibrium, geometricmean, geometricequ, curtisreid | string | type of scaler to use; none: No scaling; equilibrium: Equilibrium scaling; geometricmean: Geometric Mean scaling; geometricequ: Geometric Mean and Equlibrium scaling; curtisreid: Curtis Reid scaling |
| SCALER_OUTPUT | true | | boolean | whether scaler should print ratios after scaling |
| SCHUR_COMPLEMENT_FORCE_SPARSE_COMPUTATIONS | false | | boolean | whether to force sparse computations for Schur-Complement |
| SC_BLOCKSIZE_HIERARCHICAL | 20 | &ge; 0 | int | columns to solve for at once when computing the hierarchical Schur-Complements |
| SC_BLOCKWISE_BLOCKSIZE_MAX | 20 | &ge; 0 | int | maximal blocksize in blockwise Schur-Complement |
| SC_COMPUTE_BLOCKWISE | false | | boolean | whether to use block-wise Schur-Complement computation |
| SC_ELIMINATE_C0 | false | | boolean | whether to eliminate C from the Schur complement |
| SC_HIERARCHICAL_COMPUTE_BLOCKWISE | true | | boolean | whether all columns should be computed at once when computing the hierarchical Schur-Complements |
| SILENT | false | | boolean | whether to suppress some output in DistributedTreeCallbacks |
| STOP_AFTER_PRESOLVE | false | | boolean | whether to abort PIPS after presolve |
| WRITE_ORIGINAL_PROBLEM_TO_LP | ""  | string | name of file to which to write original problem in LP format (requires one MPI process) |
| WRITE_PRESOLVED_PROBLEM_TO_LP | ""  | string | name of file to which to write presolved problem in LP format (requires one MPI process and presolve enabled) |
| XYZS_SOLVE_PRINT_RESISDUAL | false | | boolean | whether to print residuals in XYZS solve |

### Profiling and timing for HPC
PIPS-IPM++ + PARDISO offers best-in-class HPC performance. PIPS-IPM++ has built-in parallel performance profiling (mostly in the form of detailed timing and extended convergence reporting). To enable this feature, build PIPS with the -DWITH_TIMING option. For example, a typical build command would be:
```{r, engine='bash', withtiming}
cmake -DCMAKE_TOOLCHAIN_FILE=../Toolchain.cmake -DWITH_TIMING=ON ..
```
This is an expert option and requires in-depth knowledge of the PIPS-IPM++ algorithm. It is in refactoring currently.

# DOCKER IMAGE

A Docker image for PIPS-IPM++ is available in the container registry `registry.gitlab.com/pips-ipmpp/pips-ipmpp`. The
image is based on debian:stable and has a build of PIPS-IPM++ in the directory `/pips-ipmpp`. The build uses MUMPS as
the linear system solver.

To use the PIPS-IPM++ Docker container, you should create a working directory `/path/to/workdir` and place the annotated
GDX file in this directory. If specific options are required, create a file called "PIPSIPMpp.opt" with the
options specified and place this in `/path/to/workdir`. PIPS-IPM++ is executed in two steps: first `gmschk` is called to
split the annotated GDX file into a set of GDX files, one for each block in the matrix. Second, `gmspips` is executed to
solve the instance using PIPS-IPM++.

As a example, consider the instance `annot_6blocks.gdx`, which is an annotated instance with 6 blocks. PIPS-IPM++ is
executed to solve this instance by calling:
```
docker run -v /path/to/workdir:/workdir -w /workdir -it pips-ipmpp gmschk 7 annot_6blocks.gdx
docker run -v /path/to/workdir:/workdir -w /workdir -it pips-ipmpp gmspips 7 annot_6blocks.gdx
```

It is possible to use a HSL solver, such as MA27 or MA57, as the linear system solver in PIPS-IPM++. This requires the
user to have a library containing the HSL solver of choice, which must be named `libcoinhsl.so`. Then the HSL solver is
used in PIPS-IPM++ by adding the following to "PIPSIPMpp.opt"
```
LINEAR_LEAF_SOLVER 2 int
LINEAR_ROOT_SOLVER 2 int
LINEAR_SUB_ROOT_SOLVER 2 int
```
and changing the `gmspips` call to
```
docker run -v /path/to/workdir:/workdir -v /path/to/hsl/lib:/workdir/lib -w /workdir -it pips-ipmpp -l /workdir/lib gmspips 7 annot_6blocks.gdx
```

# CONTRIBUTIONS
(in alphabetical order)

## PIPS-IPM++
Developed by:
  * Nils-Christian Kempke - Zuse-Institut Berlin/Technische Universität Berlin
  * Daniel Rehfeldt - Zuse-Institut Berlin/Technische Universität Berlin
  * Charlie Vanaret - Technische Universität Berlin

Contributions from:
  * Svenja Uslu

We thank for their work on interfaces/testing/bug reoprting and general support
  * Thomas Breuer (FZ Juelich)
  * Michael Bussieck (GAMS)
  * Henrik Büsing (FZ Juelich)
  * Frederik Fiand (GAMS)
  * Theresa Groß (FZ Juelich)
  * Maximilian Hoffmann (FZ Juelich)
  * Manuel Wetzel (DLR)

## PIPS-IPM
 [PIPS-IPM](https://github.com/Argonne-National-Laboratory/PIPS) originally developed by:
  * Cosmin G. Petra - Lawrence Livermore National Laboratory

Contributions from:
  * Miles Lubin - while at Argonne National Laboratory

# LICENSE

PIPS-IPM++ is derivative work of PIPS-IPM. While the original code retains its old licensing, all PIPS-IPM++ additions are distributed under the [LPGLv3](https://www.gnu.org/licenses/lgpl-3.0.en.html).

See LICENSE file.

PIPS-IPM is derivative work of OOQP (http://pages.cs.wisc.edu/~swright/ooqp/) by E. Michael Gertz and Stephen Wright.

Currently PIPS is not public / open souce, but this is about to change.

# ACKNOWLEDGMENTS

PIPS-IPM++ has been developed under the financial support of:
- BEAM-ME (BMWi project, ID: 03ET4023A-F)
- UNSEEN (BMWi project, ID: 03EI1004-C)
- Gauss Centre for Supercomputing e.V. (www.gauss-centre.eu) and the John von Neumann Institute for Computing (NIC) on the GCS Supercomputer JUWELS at Jülich Supercomputing Centre (JSC)
- Research Campus MODAL (BMBF grant numbers 05M14ZAM, 05M20ZBM)
- PEREGRINE (BMWK project, ID: 03EI1082A-B)

PIPS has been developed under the financial support of:
- Department of Energy, Office of Advanced Scientific Computing Research
- Department of Energy, Early Career Program
- Department of Energy, Office of Electricity Delivery and Energy Reliability
