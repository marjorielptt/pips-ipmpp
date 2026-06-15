// Cycle de vie
void* Pips_create(int num_blocks);
void  Pips_destroy(void* solver);

// Chargement du problème
int   Pips_readMps(void* solver, const char* filename);
void  Pips_setNumBlocks(void* solver, int blocks);

// Résolution
int   Pips_solve(void* solver);

// Résultats
double Pips_getObjectiveValue(void* solver);
int    Pips_getSolution(void* solver, double* col_value);
int    Pips_getModelStatus(void* solver);

// Options
int    Pips_setIntOption(void* solver, const char* option, int value);
int    Pips_setDoubleOption(void* solver, const char* option, double value);