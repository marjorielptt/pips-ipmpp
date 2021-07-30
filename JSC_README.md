# PIPS-IPM installation on JUWELS and JURECA

* set up your ```.bashrc``` by adding
    ```
    export PROJECT=/p/project/chbu25
    module update
    ```
  for you ***next login*** the two commands will be executed and your environment will be all set - in order to update the currently running session one can call
    ```
    source ~/.bashrc
    ```
* clone the GitLab repository and 
  ```
  git checkout jsc
  ```
* Copy PARDISO (there is also a version 7.* but that one can currently not be downloaded..)
  ```
  cp <path_to_pardiso>/libpardiso600-GNU720-X86-64.so <PIPS_ROOT>/ThirdPartyLibs/PARDISO/src/libpardiso.so
  ```
* There is one install script for all supported compiler - MPI combinations ```install_pips_JSC.sh``` located in ```<PIPS_ROOT>/build```

    * The corresponding software modules are automatically loaded within these scripts
    * for compiling with GNU Compiler and ParaStationMPI (gps) run
      ```
      ./install_pips_JSC.sh gps
      ```
    * for compiling with Intel and ParaStationMPI (ips) run
      ```
      ./install_pips_JSC.sh ips
      ```
    * more combinations will follow...
        * for Intel Compiler and IntelMPI (ii):