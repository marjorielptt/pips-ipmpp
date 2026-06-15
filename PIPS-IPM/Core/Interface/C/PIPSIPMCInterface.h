// pips_c_api.h
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void* Pips_create(int num_blocks);
void  Pips_destroy(void* solver);
int   Pips_readMps(void* solver, const char* filename);
int   Pips_solve(void* solver);
double Pips_getObjectiveValue(void* solver);

#ifdef __cplusplus
}
#endif