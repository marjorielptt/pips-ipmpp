/** Defines PIPSdebugMessage if PIPS_DEBUG is defined. This file should ONLY be included in .cpp files to guarantee the macro works as expected */
#pragma once

#ifdef PIPS_DEBUG
#define PIPSdebugMessage(...)                                                                                                                        \
   do {                                                                                                                                              \
      printf("[%s:%d] rank %d debug: ", __FILE__, __LINE__, PIPS_MPIgetRank());                                                                      \
      printf(__VA_ARGS__);                                                                                                                           \
      printf("\n");                                                                                                                                  \
      fflush(stdout);                                                                                                                                \
   } while (0)
#else
#define PIPSdebugMessage(...)                                                                                                                        \
   do {                                                                                                                                              \
   } while (0)
#endif
