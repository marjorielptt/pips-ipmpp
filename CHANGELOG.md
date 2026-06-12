# CHANGELOG

## 0.2.0

- added documentation to C++ API, callable library example, and GAMS interface (gmspips)

- new option HSLLIB to specify path and name of library with MA27/MA57 codes
- support use of a MA57 library that does not link to METIS

- gmspips: added possibility to write solution file (.sol is written if no dict gdx is available), option printsol changed to writesol
- gmspips: added possibility to print solution to log (option printsol)
- gmschk/gmspips: variable and constraint names are now written into the .map file (gmschk) and read from the .map file (gmspips when no dict gdx is available)
- gmschk: if set element text in GDX input is empty, then use the UEL name for variable/equation names
- added printing solution in callable library example

- changes to C++ API headers to allow using them independently of PIPS-IPM++ source tree
- renamed PIPSIPMppInterface::getFirstStageObjective() to PIPSIPMppInterface::getRootObjective()
- renamed PIPSIPMppInterface::getFirstStagePrimalColSolution() to PIPSIPMppInterface::getRootPrimalColSolution()
- renamed PIPSIPMppInterface::getSecondStagePrimalColSolution() to PIPSIPMppInterface::getBlockPrimalColSolution()

- setup an install build target to install PIPS-IPM++ library, C++ API headers, and GAMS drivers (gmspips, gmschk)
- allow building on macOS
- fixed use of OpenMP dependency in cmake
- fixed missing compilation of gdx's system_p3.cpp
- build PIC library by default, since it seems required also for static builds on some systems
- add linking to dynamic loading library (-ldl), which was missing for some setups

- MPI can now be used within Docker container (--allow-run-as-root added)
- .lp(.gz) files can now be used with Python controller
- Python controller now calls writesol by default
- fixed Python controller handling of input filenames with dots in namestem
- The CLI and interactive shell in the Docker container allows calling `split` on annotated GDX files without
  specifying the number of blocks.

## 0.1.0

- first release
