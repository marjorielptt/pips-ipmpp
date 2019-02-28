#PIPS-IPM installation on JUWELS and JURECA:

* git checkout gnu_pardiso
* cp <path_to>/libpardiso600-GNU720-X86-64.so ThirdPartyLibs/PARDISO/src/libpardiso.so
    * for GNU Compiler and ParaStationMPI:
        * cd ThirdPartyLibs/HSL : ./installHSL_gps.sh 2>&1 | tee installHSL_gps.out
    	* cd ThirdPartyLibs/CBC : ./wgetCBC_gps.sh 2>&1 | tee wgetCBC_gps.out
	* cd ThirdPartyLibs/METIS : ./wgetMETIS_gps.sh 2>&1 | tee wgetMETIS_gps.out
	* cd build : ./install_pips_gps.sh
    
    * for Intel Compiler and ParaStationMPI:
        * cd ThirdPartyLibs/HSL : ./installHSL_ips.sh 2>&1 | tee installHSL_ips.out
    	* cd ThirdPartyLibs/CBC : ./wgetCBC_ips.sh 2>&1 | tee wgetCBC_ips.out
	* cd ThirdPartyLibs/METIS : ./wgetMETIS_ips.sh 2>&1 | tee wgetMETIS_ips.out
	* cd build : ./install_pips_ips.sh
    
    * for Intel Compiler and IntelMPI:
        * cd ThirdPartyLibs/HSL : ./installHSL_ii.sh 2>&1 | tee installHSL_ii.out
    	* cd ThirdPartyLibs/CBC : ./wgetCBC_ii.sh 2>&1 | tee wgetCBC_ii.out
	* cd ThirdPartyLibs/METIS : ./wgetMETIS_ii.sh 2>&1 | tee wgetMETIS_ii.out
	* cd build : ./install_pips_ii.sh
    

    * do not need to be installed:
        * cd ThirdPartyLibs/ASL : ./wgetASL.sh 2>&1 | tee wgetASL.out
    	* cd ThirdPartyLibs/ConicBundle : ./install_bugfix.sh 2>&1 | tee install_bugfix.out