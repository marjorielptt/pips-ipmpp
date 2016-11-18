#PIPS-IPM installation on JURECA and JUROPA3:

* for Intel:
    * module load Intel IntelMPI Boost imkl CMake
    * git checkout intel

* for GNU:
    * module load GCC ParaStationMPI Boost OpenBLAS CMake
    * git checkout gnu

* for Intel and GNU:
    * cd ThirdPartyLibs/HSL : ./installHSL.sh 2>&1 | tee installHSL.out
    * cd ThirdPartyLibs/ASL : ./wgetASL.sh 2>&1 | tee wgetASL.out
    * cd ThirdPartyLibs/CBC : ./wgetCBC.sh 2>&1 | tee wgetCBC.out
    * cd ThirdPartyLibs/ConicBundle : ./install_bugfix.sh 2>&1 | tee install_bugfix.out
    * cd ThirdPartyLibs/METIS : ./wgetMETIS.sh 2>&1 | tee wgetMETIS.out
    * cd build : ./install_pips.sh