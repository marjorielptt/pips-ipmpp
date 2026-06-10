#include <stdio.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <math.h>

#include "gmspipsio.h"
#include "gclgms.h"
#include "gdxcwrap.h"
#ifdef READBLOCKSQUEEZED
#include "gmomcc.h"
#include "gevmcc.h"
#endif

#if defined(__cplusplus)
extern "C" {
#endif

//#define DEBUG(msg)   printf("%s\n", msg);
#define DEBUG(msg)

#define GDXSAVECALLX(gxf,f) {                                                  \
                                int rc;                                        \
                                rc=f;                                          \
                                if (!rc)                                       \
                                {                                              \
                                  char s[GMS_SSSIZE];                          \
                                  gdxErrorStr(gxf, gdxGetLastError(gxf), s); \
                                  printf("*** Fatal GDX error (" __FILE__ " line: %d): %s\n",__LINE__,s);      \
                                  exit(1);                                     \
                                }                                              \
                            }

#define OFFSET 1

#define PRINTV1(n,v) \
if ( printLevel > 1 ) { int i; printf("%s:\n",#v);for (i=0; i<blk->n; i++) printf("  %3d: %15.3f\n", i, blk->v[i]); }
#define PRINTV4(n,i1,v1,i2,v2)                                                 \
if ( printLevel > 1 ) { int i; char s1[64], s2[64];                            \
  printf("%s,%s:\n",#v1,#v2);                                                  \
  for (i=0; i<blk->n; i++)                                                     \
  {                                                                            \
     snprintf(s1, sizeof(s1), "%15.3f", blk->v1[i]);                           \
     snprintf(s2, sizeof(s2), "%15.3f", blk->v2[i]);                           \
     printf("  %3d: %15s %15s\n", i, blk->i1[i]?s1:"-", blk->i2[i]?s2:"-");    \
  }                                                                            \
}
#define PRINTMAT(mat,n)                                                        \
if ( printLevel > 1) { int i,j;                                                \
  printf("%s:\n",#mat);                                                        \
  for (i=0; i<blk->n; i++)                                                     \
     for (j=blk->rm##mat[i]; j<blk->rm##mat[i+1]; j++)                         \
        printf("  %3d %3d: %15.3f\n", i, blk->ci##mat[j], blk->val##mat[j]);   \
}

static bool GMSPIPSisZero(double value, double eps) {
   return std::fabs(value) < eps;
}

/**
 * @brief Prints the contents of a GMSPIPSBlockData_t structure for debugging.
 *
 * This function prints the contents of a GMSPIPSBlockData_t structure to stdout or a scratch file.
 * It is primarily used for debugging and inspecting the block-wise representation
 * of a stochastic programming problem.
 *
 * @param scrFilename If NULL, write ASCII output to stdout. Otherwise, the name of the scratch file.
 * @param blk Pointer to the GMSPIPSBlockData_t structure containing block data.
 * @param printLevel Verbosity level for printing (currently only level > 1 triggers some detailed prints).
 * @return 0 on success.
 */
int writeBlock(const char* scrFilename,  /** < scratch file name. If NULL write ASCII to stdout */
               GMSPIPSBlockData_t* blk,  /** < block structure to write */
               int printLevel)
{
   if (NULL==scrFilename)
   {
      printf("numBlocks: %5d\n", blk->numBlocks);
      printf("blockID:   %5d\n", blk->blockID);
      printf("n0:        %5d\n", blk->n0);
      printf("ni:        %5d\n", blk->ni);
      PRINTV1(ni,c);
      PRINTV4(ni,ixlow,xlow,ixupp,xupp);
      printf("mA:        %5d\n", blk->mA);
      if ( blk->mA )
      {
         PRINTV1(mA,b);
         PRINTMAT(A, mA);
         if (blk->blockID)
         {
            PRINTMAT(B, mA);
         }
      }
      printf("mC:        %5d\n", blk->mC);
      if ( blk->mC )
      {
         PRINTV4(mC,iclow,clow,icupp,cupp);
         PRINTMAT(C, mC);
         if (blk->blockID)
         {
            PRINTMAT(D, mC);
         }
      }
      printf("mBL:       %5d\n", blk->mBL);
      if ( blk->mBL )
      {
         PRINTV1(mBL,bL);
         PRINTMAT(BL, mBL);
      }
      printf("mDL:       %5d\n", blk->mDL);
      if ( blk->mDL )
      {
         PRINTV4(mDL,idlow,dlow,idupp,dupp);
         PRINTMAT(DL, mDL);
      }
   }

   return 0;
}

/**
 * @brief Writes the PIPS-IPM++ solution to a GDX file.
 *
 * This function takes the solution data from PIPS-IPM++ (variable levels, marginals, etc.)
 * and writes it back to a GDX file that GAMS can read. It uses a dictionary GDX file and a map file
 * to correctly map PIPS-IPM++'s internal indices to the original GAMS model's UELs.
 *
 * @param gdxFileStem The base name for the GDX files (e.g., "model" for "model_dict.gdx").
 * @param numcol Number of columns (variables) in the PIPS-IPM++ problem.
 * @param numErow Number of equality equations in the PIPS-IPM++ problem.
 * @param numIrow Number of inequality equations in the PIPS-IPM++ problem.
 * @param objval The optimal objective function value from PIPS-IPM++.
 * @param gdxobjcoef The objective coefficient from the GDX file, used to scale the objective value and marginals back.
 * @param varl Array of variable levels (primal solution) from PIPS-IPM++ (can be NULL).
 * @param varm Array of variable marginals (dual solution) from PIPS-IPM++ (can be NULL).
 * @param equEl Array of equality equation levels from PIPS-IPM++ (can be NULL).
 * @param equIl Array of inequality equation levels from PIPS-IPM++ (can be NULL).
 * @param equEm Array of equality equation marginals from PIPS-IPM++ (can be NULL).
 * @param equIm Array of inequality equation marginals from PIPS-IPM++ (can be NULL).
 * @param writesol Flag to indicate whether the solution should be written to a file.
 * @param printtostdout Flag to indicate if solution should be printed to stdout.
 * @param eps The epsilon value to use for identifying zero values.
 * @return 0 on success, non-zero on failure.
 */
int writeSolution(const char* gdxFileStem, /** < GDX file stem */
      const int numcol,                    /** < length of varl/varmlo/up array */
      const int numErow,                   /** < length of equEm array */
      const int numIrow,                   /** < length of equIl/equIm array */
      const double objval,                 /** < objective value */
      const double gdxobjcoef,             /** < objcoef in GDX file (PIPS-IPM++ objective function was divided by this value) */
      double* varl,                        /** < variable level (can be NULL) */
      double* varm,                        /** < variable marginals (can be NULL) */
      double* equEl,                       /** < equation =e= level (can be NULL) */
      double* equIl,                       /** < equation =lg= level (can be NULL) */
      double* equEm,                       /** < equation =e= marginals */
      double* equIm,                       /** < equation =lg= marginals */
      int writesol,                        /** < flag to indicate whether the solution should be written to a file */
      int printtostdout,                   /** < flag to print to stdout (1) or not (0) */
      double eps)                          /** < epsilon to check for 0 values */
{
   FILE* fmap = NULL;
   char line[GMS_SSSIZE];
   int* p2gvmap = NULL;
   int* p2gemap=NULL;
   int* p2isE=NULL;
   char** varnames = NULL;
   char** rownames = NULL;
   int hasmapfile = 0;
   char fileName[GMS_SSSIZE];
   int i, j, rc, p2gN = 0, p2gM = 0, objvar = 0, objrow = 0, hasnames = 0, gdxN, gdxM;
   gdxHandle_t fDCT=NULL;
   gdxHandle_t fSOL=NULL;
   char msg[GMS_SSSIZE];
   double* gvarl=NULL;
   double* gvarm=NULL;
   double* gequl=NULL;
   double* gequm=NULL;
   gdxValues_t   vals, wvals;
   gdxUelIndex_t keyInt;
   char symName[GMS_SSSIZE], symText[GMS_SSSIZE];
   int numrow, dimFirst, nrRecs, numUels, symDim, symType, userInfo, symCnt, symStart=3;
   int colsSeen=0, rowsSeen=0;
   int ret_code = 0;
   int gdx_success = 0;

   /* when splitting the GDX and reading the blocks, the objective variable is kept if it is observed in multiple rows.
    * In this case, the objective function in PIPS-IPM++ becomes the objective variable. As a result, no rows or
    * variables are removed to create the objective in PIPS-IPM++. If the objective variable is kept, then we don't need
    * special handling when printing the solution or writing the GDX file.
    */
   bool objVarKept = false;

   numrow = numErow + numIrow;

   /* Attempt to open and read the mapping file first */
   strcpy(fileName, gdxFileStem);
   fmap = fopen(strcat(fileName, ".map"), "r");
   if (fmap) {
      hasmapfile = 1;

      /* Read header information from the map file. */
      if (fgets(line, sizeof(line), fmap) != NULL) {
         sscanf(line, "%d%d%d%d%d", &p2gN, &p2gM, &objvar, &objrow, &hasnames);
      }
      else {
         printf("error reading map file header\n");
      }

      /* the objrow will be -1 if the objective variable is kept */
      objVarKept = (objrow == -1);

      /* Allocate memory for variable mapping if variable levels or marginals are provided. */
      if (varl || varm) {
         assert(p2gN == numcol);
         p2gvmap = (int*)malloc(numcol * sizeof(int));
         assert(p2gvmap);
      }
      /* Allocate memory for equation mapping if equation levels or marginals are provided. */
      if (equEl || equEm || equIl || equIm) {
         assert(p2gM == numrow);
         p2gemap = (int*)malloc(numrow * sizeof(int));
         assert(p2gemap);
         p2isE = (int*)malloc(numrow * sizeof(int));
         assert(p2isE);
      }

      /* Read variable mappings from the map file. */
      if (hasnames)
         varnames = (char**)calloc(numcol, sizeof(char*));

      for (j = 0; j < numcol; j++) {
         int col;

         if (fscanf(fmap, "%d", &col) != 1) {
            printf("bad column section in map file\n");
            fclose(fmap);
            ret_code = -1;
            hasmapfile = hasnames = 0;
            goto gdx_failed;
         }

         if (p2gvmap)
            p2gvmap[j] = col;

         if (hasnames) {
            varnames[j] = (char*)calloc(GMS_SSSIZE, sizeof(char));
            if (fscanf(fmap, "%s", varnames[j]) != 1) {
               printf("error reading variable name %d in map file\n", j);
               fclose(fmap);
               ret_code = -1;
               hasmapfile = hasnames = 0;
               goto gdx_failed;
            }
         }
      }

      /* Read equation mappings and types from the map file. */
      /* allocate memory to store variable names from the map file */
      if (hasnames)
         rownames = (char**)calloc(numrow, sizeof(char*));

      for (i = 0; i < numrow; i++) {
         int row, isE;
         if (fscanf(fmap, "%d %d", &row, &isE) != 2) {
            printf("bad row section in map file\n");
            fclose(fmap);
            ret_code = -1;
            hasmapfile = hasnames = 0;
            goto gdx_failed;
         }

         if (p2gemap) {
            p2gemap[i] = row;
            p2isE[i] = isE;
         }

         if (hasnames) {
            rownames[i] = (char*)calloc(GMS_SSSIZE, sizeof(char));
            if (fscanf(fmap, "%s", rownames[i]) != 1) {
               printf("error reading row name %d in map file\n", j);
               fclose(fmap);
               ret_code = -1;
               hasmapfile = hasnames = 0;
               goto gdx_failed;
            }
         }
      }
      fclose(fmap);
   }

   /* Print solution to Stdout */
   if (printtostdout) {
      if (!hasmapfile) {
         printf("Warning: .map file not found. Printing with raw PIPS-IPM++ indices (0-based).\n");
      }

      printf("\n--- Primal Solution (Variables) ---\n");
      if (varl) {
         if (!objVarKept) {
            if (hasnames)
               printf("  objvar    ");
            else if (hasmapfile)
               printf("  o%-9d", objvar);
            else
               printf("  o0        ");
            printf(" %25.15g\n", objval * gdxobjcoef);
         }

         for (int k = 0; k < numcol; ++k) {
            if (!GMSPIPSisZero(varl[k], eps)) {
               if (hasnames)
                  printf("  %-10s", varnames[k]);
               else {
                  int idx = hasmapfile ? p2gvmap[k] : k;
                  printf("  x%-9d", idx);
               }
               printf(" %25.15g\n", varl[k]);
            }
         }
      }

      printf("\n--- Dual Solution (Variable Bounds) ---\n");
      if (varm) {
         for (int k = 0; k < numcol; ++k) {
            if (!GMSPIPSisZero(varm[k], eps)) {
               if (hasnames)
                  printf("  %-10s", varnames[k]);
               else {
                  int idx = hasmapfile ? p2gvmap[k] : k;
                  printf("  x%-9d", idx);
               }
               printf(" %25.15g\n", varm[k]);
            }
         }
      }

      printf("\n--- Constraint Levels ---\n");
      {
         int mE = 0, mI = 0;

         for (i = 0; i < numrow; i++) {
            int idx = hasmapfile ? p2gemap[i] : i;
            bool iseq = hasmapfile ? p2isE[i] : (i < numErow);

            assert(!iseq || mE < numErow);
            assert(iseq || mI < numIrow);

            double value = 0.0;
            if (iseq) {
               if (equEl)
                  value = equEl[mE++];
            }
            else {
               if (equIl)
                  value = equIl[mI++];
            }

            if (!GMSPIPSisZero(value, eps)) {
               if (hasnames)
                  printf("  %-10s", rownames[i]);
               else
                  printf("  %s%-9d", iseq ? "e" : "i", idx);
               printf(" %25.15g\n", value);
            }
         }
      }

      printf("\n--- Dual Solution ---\n");
      if (!objVarKept) {
         if (hasnames)
            printf("  objrow    ");
         else if (hasmapfile)
            printf("  o%-9d", objrow);
         else
            printf("  o0        ");
         printf(" %25.15g\n", 1.0 / gdxobjcoef);
      }

      {
         int mE = 0, mI = 0;

         for (i = 0; i < numrow; i++) {
            int idx = hasmapfile ? p2gemap[i] : i;
            bool iseq = hasmapfile ? p2isE[i] : (i < numErow);

            assert(!iseq || mE < numErow);
            assert(iseq || mI < numIrow);

            double value = 0.0;
            if (iseq) {
               if (equEm)
                  value = equEm[mE++];
            }
            else {
               if (equIm)
                  value = equIm[mI++];
            }

            if (!GMSPIPSisZero(value, eps)) {
               if (hasnames)
                  printf("  %-10s", rownames[i]);
               else
                  printf("  %s%-9d", iseq ? "e" : "i", idx);
               printf(" %25.15g\n", value);
            }
         }
      }
   }

   /* we only continue if we want to write to GDX */
   if (!writesol) {
      goto cleanup;
   }

   /* 3. Pre-flight checks before attempting GDX write */
   if (!hasmapfile) {
      printf("The .map file doesn't exist.\n");
      ret_code = -2;
      goto gdx_failed; // Map missing: intercept and write ASCII file
   }

   /* Create a GDX object for the dictionary file. */
   rc = gdxCreate (&fDCT, msg, sizeof(msg));
   if ( !rc )
   {
      printf("Could not create gdx object (dct): %s\n", msg);
      ret_code = -3;
      goto gdx_failed;
   }

   /* Open the dictionary GDX file for reading. */
   strcpy(fileName,gdxFileStem);
   gdxOpenRead(fDCT, strcat(fileName,"_dict.gdx"), &rc);
   if (rc)
   {
      printf("Could not open GDX file for %s (errNr=%d).\n", fileName, rc);
      ret_code = -3;
      goto gdx_failed;
   }

   /* Get system information and read model dimensions from the dictionary. */
   GDXSAVECALLX(fDCT, gdxSystemInfo(fDCT, &symCnt, &numUels));

   GDXSAVECALLX(fDCT,gdxDataReadRawStart(fDCT, 1, &nrRecs));
   if (3!=nrRecs)
   {
      printf("expect 3 record in dictionary symbol 1, have %d.\n", nrRecs);
      ret_code = -3;
      goto gdx_failed;
   }
   GDXSAVECALLX(fDCT,gdxDataReadRaw(fDCT, keyInt, vals, &dimFirst)); // ttblk
   GDXSAVECALLX(fDCT,gdxDataReadRaw(fDCT, keyInt, vals, &dimFirst)); // mincolcnt
   if (varl || varm)
   {
      /* Verify that the number of variables in the dictionary matches the PIPS-IPM++ output. */
      if ( numcol+1!=(int) vals[0] )
      {
         printf("dictionary has %d variables PIPS only provides %d. Wrong dictionary file?\n", (int) vals[0], numcol+1);
         ret_code = -3;
         goto gdx_failed;
      }
   }
   gdxN = (int) vals[0];

   GDXSAVECALLX(fDCT,gdxDataReadRaw(fDCT, keyInt, vals, &dimFirst)); // minrowcnt
   if (equEl || equEm || equIl || equIm)
   {
      /* Verify that the number of equations in the dictionary matches the PIPS-IPM++ output. */
      if ( numErow+numIrow+1!=(int) vals[0] )
      {
         printf("dictionary has %d equations PIPS only provides %d. Wrong dictionary file?\n", (int) vals[0], numrow+1);
         ret_code = -3;
         goto gdx_failed;
      }
   }
   gdxM = (int) vals[0];
   GDXSAVECALLX(fDCT,gdxDataReadDone(fDCT));

   /* Create a GDX object for the solution file and open it for writing. */
   rc = gdxCreate (&fSOL, msg, sizeof(msg));
   if ( !rc )
   {
      printf("Could not create gdx object (sol): %s\n", msg);
      ret_code = -3;
      goto gdx_failed;
   }
   strcpy(fileName,gdxFileStem);
   gdxOpenWrite (fSOL, strcat(fileName,"_sol.gdx"), "GMSPIPS", &rc);
   if (rc)
   {
      printf("Could not open GDX file %s for writing (errNr=%d).\n", fileName, rc);
      ret_code = -3;
      goto gdx_failed;
   }

   /* Transform PIPS-IPM++ variable levels and marginals to GAMS format. */
   if (varl)
   {
      gvarl = (double *) malloc(gdxN*sizeof(double));
      assert(gvarl);
      gvarl[objvar] = objval * gdxobjcoef;
      for (j=0; j<numcol; j++)
         gvarl[p2gvmap[j]] = varl[j];
   }
   if (varm)
   {
      gvarm = (double *) malloc(gdxN*sizeof(double));
      assert(gvarm);
      gvarm[objvar] = 0.0;
      for (j=0; j<numcol; j++)
   	     gvarm[p2gvmap[j]] = varm[j];
   }
   /* Transform PIPS-IPM++ equation levels and marginals to GAMS format. */
   {
      int mE=0, mI=0;
      gequl = (double *) malloc(gdxM*sizeof(double));
      assert(gequl);

      /* the objective row could be -1 if the row was not removed when creating the objective */
      if (!objVarKept)
         gequl[objrow] = 0.0;

      for (i = 0; i < numrow; i++) {
         double value = 0.0;
         if (p2isE[i]) {
            if (equEl)
               value = equEl[mE++];
         }
         else {
            if (equIl)
               value = equIl[mI++];
         }

         gequl[p2gemap[i]] = value;
      }
   }
   if (equEm && equIm)
   {
      int mE=0, mI=0;
      gequm = (double *) malloc(gdxM*sizeof(double));
      assert(gequm);

      /* the objective row could be -1 if the row was not removed when creating the objective */
      if (!objVarKept)
         gequm[objrow] = 1.0 / gdxobjcoef;

      for (i = 0; i < numrow; i++) {
         double value = 0.0;
         if (p2isE[i]) {
            if (equEm)
               value = equEm[mE++];
         }
         else {
            if (equIm)
               value = equIm[mI++];
         }

         gequm[p2gemap[i]] = value;
      }
   }

   /* Initialize values to write to some useful defaults */
   wvals[GMS_VAL_LEVEL] = 0.0;
   wvals[GMS_VAL_MARGINAL] = 0.0;
   wvals[GMS_VAL_LOWER] = GMS_SV_MINF;
   wvals[GMS_VAL_UPPER] = GMS_SV_PINF;
   wvals[GMS_VAL_SCALE] = 1.0;

   /* Iterate through symbols in the dictionary GDX file and write corresponding solution data. */
   if ( (equEl && equIl) || (equEm && equIm) )
   {
      /* Process equation symbols. */
      for(; symStart<=symCnt; symStart++ )
      {
         if (rowsSeen==gdxM)
            break;
         GDXSAVECALLX(fDCT,gdxSymbolInfo(fDCT, symStart, symName, &symDim, &symType));
         GDXSAVECALLX(fDCT,gdxSymbolInfoX(fDCT, symStart, &nrRecs, &userInfo, symText));
         GDXSAVECALLX(fDCT,gdxDataReadRawStart(fDCT, symStart, &nrRecs));
         GDXSAVECALLX(fSOL,gdxDataWriteRawStart(fSOL, symName, symText, symDim, dt_equ, GMS_EQUEOFFSET+GMS_EQUTYPE_E));
         while ( gdxDataReadRaw(fDCT, keyInt, vals, &dimFirst) )
         {
            if (gequl) wvals[GMS_VAL_LEVEL] = gequl[rowsSeen];
            if (gequm) wvals[GMS_VAL_MARGINAL] = gequm[rowsSeen];
            rowsSeen++;
            GDXSAVECALLX(fSOL,gdxDataWriteRaw (fSOL, keyInt, wvals));
         }
         GDXSAVECALLX(fDCT,gdxDataReadDone(fDCT));
         GDXSAVECALLX(fSOL,gdxDataWriteDone(fSOL));
      }
   }
   else /* fast forward to variable symbols */
   {
      /* If no equation data, fast-forward through equation symbols. */
      for(; symStart<=symCnt; symStart++ )
      {
         if (rowsSeen==gdxM)
            break;
         GDXSAVECALLX(fDCT,gdxSymbolInfo(fDCT, symStart, symName, &symDim, &symType));
         GDXSAVECALLX(fDCT,gdxSymbolInfoX(fDCT, symStart, &nrRecs, &userInfo, symText));
         rowsSeen += nrRecs;
      }
   }
   assert(rowsSeen == gdxM);

   if (varl || varm)
   {
      /* Process variable symbols. */
      for(; symStart<=symCnt; symStart++ )
      {
         GDXSAVECALLX(fDCT,gdxSymbolInfo(fDCT, symStart, symName, &symDim, &symType));
         GDXSAVECALLX(fDCT,gdxSymbolInfoX(fDCT, symStart, &nrRecs, &userInfo, symText));
         GDXSAVECALLX(fDCT,gdxDataReadRawStart(fDCT, symStart, &nrRecs));
         GDXSAVECALLX(fSOL,gdxDataWriteRawStart(fSOL, symName, symText, symDim, dt_var, 0));
         while ( gdxDataReadRaw(fDCT, keyInt, vals, &dimFirst) )
         {
            if (gvarl) wvals[GMS_VAL_LEVEL] = gvarl[colsSeen];
            if (gvarm) wvals[GMS_VAL_MARGINAL] = gvarm[colsSeen];
            colsSeen++;
            GDXSAVECALLX(fSOL,gdxDataWriteRaw (fSOL, keyInt, wvals));
         }
         GDXSAVECALLX(fDCT,gdxDataReadDone(fDCT));
         GDXSAVECALLX(fSOL,gdxDataWriteDone(fSOL));
      }
   }
   assert(colsSeen == gdxN);

   /* Register all UELs from the dictionary file into the solution file. */
   GDXSAVECALLX(fSOL,gdxUELRegisterRawStart(fSOL));
   for (i=1; i<=numUels; i++)
   {
      char uel[GMS_SSSIZE];
      int map;
      GDXSAVECALLX(fDCT,gdxUMUelGet (fDCT,i,uel,&map));
      GDXSAVECALLX(fSOL,gdxUELRegisterRaw(fSOL,uel));
   }
   GDXSAVECALLX(fSOL,gdxUELRegisterDone(fSOL));

   /* Mark GDX writing as successfully completed */
   gdx_success = 1;

gdx_failed:
   if (!gdx_success && writesol) {
      printf("Not able to write the solution to GDX. Writing a .sol file.\n");

      FILE* fsol = NULL;
      char solname[GMS_SSSIZE];
      strcpy(solname, gdxFileStem);
      strcat(solname, ".sol");
      fsol = fopen(solname, "w");

      if (fsol) {
         int total_vars = numcol + (!objVarKept ? 1 : 0);
         int total_rows = numrow + (!objVarKept ? 1 : 0);
         fprintf(fsol, "%d %d\n", total_vars, total_rows);

         /* Write Variables */
         if (!objVarKept) {
            if (hasnames)
               fprintf(fsol, "objvar    ");
            else if (hasmapfile)
               fprintf(fsol, "o%-9d", objvar);
            else
               fprintf(fsol, "o0        ");
            fprintf(fsol, " %25.15g %25.15g\n", objval * gdxobjcoef, 0.0);
         }

         for (int k = 0; k < numcol; ++k) {
            double vlevel = varl ? varl[k] : 0.0;
            double vmarginal = varm ? varm[k] : 0.0;

            if (hasnames) {
               fprintf(fsol, "%-10s", varnames[k]);
            }
            else {
               int idx = hasmapfile ? p2gvmap[k] : k;
               fprintf(fsol, "x%-9d", idx);
            }
            fprintf(fsol, " %25.15g %25.15g\n", vlevel, vmarginal);
         }

         /* Write Constraints Interleaved */
         if (!objVarKept && gdxobjcoef != 0.0) {
            if (hasnames)
               fprintf(fsol, "objrow    ");
            else if (hasmapfile)
               fprintf(fsol, "o%-9d", objrow);
            else
               fprintf(fsol, "o0        ");
            fprintf(fsol, " %25.15g %25.15g\n", 0.0, 1.0 / gdxobjcoef);
         }
         int mE = 0, mI = 0;
         for (i = 0; i < numrow; i++) {
            bool iseq = hasmapfile ? p2isE[i] : (i < numErow);
            int idx = hasmapfile ? p2gemap[i] : (iseq ? mE : mI);

            assert(!iseq || mE < numErow);
            assert(iseq || mI < numIrow);

            double clevel = 0.0;
            double cdual = 0.0;

            if (iseq) {
               if (equEl)
                  clevel = equEl[mE];
               if (equEm)
                  cdual = equEm[mE];
            }
            else {
               if (equIl)
                  clevel = equIl[mI];
               if (equIm)
                  cdual = equIm[mI];
            }

            if (hasnames) {
               fprintf(fsol, "%-10s", rownames[i]);
            }
            else {
               fprintf(fsol, "%s%-9d", iseq ? "e" : "i", idx);
            }
            fprintf(fsol, " %25.15g %25.15g\n", clevel, cdual);

            if (iseq)
               mE++;
            else
               mI++;
         }

         fclose(fsol);
         printf("Solution written to %s\n", solname);
      }
      else {
         printf("Could not open solution file %s for writing.\n", solname);
      }
   }

cleanup:
   if (fDCT) {
      gdxClose(fDCT);
      gdxFree(&fDCT);
   }
   if (fSOL) {
      gdxClose(fSOL);
      gdxFree(&fSOL);
   }

   free(p2gvmap);
   free(p2gemap);
   free(p2isE);

   free(gvarl);
   free(gvarm);
   free(gequl);
   free(gequm);

   if (hasnames) {
      for (int i = numrow - 1; i >= 0; i--) {
         free(rownames[i]);
      }
      free(rownames);
      for (int i = numcol - 1; i >= 0; i--) {
         free(varnames[i]);
      }
      free(varnames);
   }

   return ret_code;
}

/**
 * @brief Frees all dynamically allocated memory within a GMSPIPSBlockData_t structure.
 *
 * This function iterates through the various data members of a GMSPIPSBlockData_t structure
 * (variable-related arrays, matrix data, etc.) and calls `free()` on them if they are not NULL,
 * preventing memory leaks.
 *
 * @param blk Pointer to the GMSPIPSBlockData_t structure to be freed.
 */
void freeBlock(GMSPIPSBlockData_t* blk)
{
   if ( NULL==blk)
      return;

   if ( blk->ni )
   {
      free(blk->c);
      free(blk->xlow);
      free(blk->xupp);
      free(blk->ixlow);
      free(blk->ixupp);
      free(blk->ixtyp);
   }
   if (blk->mA)
   {
      free(blk->b);
      free(blk->rmA);
      if (blk->nnzA)
      {
         free(blk->ciA);
         free(blk->valA);
      }
      if ( blk->blockID != 0 )
      {
         free(blk->rmB);
         if (blk->nnzB)
         {
            free(blk->ciB);
            free(blk->valB);
         }
      }
   }
   if (blk->mC)
   {
      free(blk->clow);
      free(blk->cupp);
      free(blk->iclow);
      free(blk->icupp);
      free(blk->rmC);
      if (blk->nnzC)
      {
         free(blk->ciC);
         free(blk->valC);
      }
      if ( blk->blockID != 0 )
      {
         free(blk->rmD);
         if (blk->nnzD)
         {
            free(blk->ciD);
            free(blk->valD);
         }
      }
   }
   if (blk->mBL)
   {
      free(blk->bL);
      free(blk->rmBL);
      if (blk->nnzBL)
      {
         free(blk->ciBL);
         free(blk->valBL);
      }
   }
   if (blk->mDL)
   {
      free(blk->dlow);
      free(blk->dupp);
      free(blk->idlow);
      free(blk->idupp);
      free(blk->rmDL);
      if (blk->nnzDL)
      {
         free(blk->ciDL);
         free(blk->valDL);
      }
   }
}

#define PRINTANDEXIT(...) { printf (__VA_ARGS__); return 1; }
#define MATALLOC(mat)                                                  \
if ( blk->nnz##mat )                                                   \
{                                                                      \
   blk->ci##mat = (int32_t *) malloc(blk->nnz##mat * sizeof(int32_t)); \
   blk->val##mat = (double *) malloc(blk->nnz##mat * sizeof(double));  \
}

#ifdef READBLOCKSQUEEZED
/**
 * @brief Permutes column (variable) indices based on their GAMS model stage.
 *
 * This function categorizes variables into a 'first stage' (stage0) and a 'current stage' (stageI)
 * and populates a permutation array accordingly. This is a key step in structuring the problem
 * for a block-decomposition solver.
 *
 * @param gmo GAMS Model Object handle.
 * @param strict If true, an error is reported for variables not belonging to stageI or stage0.
 * @param n Total number of variables in the GAMS model.
 * @param stageI The stage identifier for variables belonging to the current block.
 * @param stage0 The stage identifier for variables belonging to the first stage (common to all blocks).
 * @param n0 Pointer to store the count of first-stage variables.
 * @param ni Pointer to store the count of current-stage variables.
 * @param perm Output array to store the permuted original indices of variables.
 * @return 0 on success, non-zero on failure.
 */
int doColumnPermutation(
      const gmoHandle_t gmo, const int strict, const int n, const int stageI, const int stage0, int32_t* n0, int32_t* ni, int perm[]) {
   int j,rc;
   char colname[GMS_SSSIZE];

   double* stages = (double *) malloc(n*sizeof(double));
   rc = gmoGetVarScale(gmo,stages);
   if ( rc )
      PRINTANDEXIT("Problems accessing variable stages");

   for ( j=0; j<n; j++ )
   {
      if ( stageI == stages[j] )
      {
         (*ni)++;
      }
      else if ( stage0 == stages[j] )
      {
         (*n0)++;
      }
      else if ( strict )
         PRINTANDEXIT("Unmatched stage %d of column %s while reading stage %d", (int) stages[j], gmoGetVarNameOne(gmo,j,colname), stageI);
   }
   *ni = *n0;
   *n0 = 0;
   for ( j=0; j<n; j++ )
   {
      if ( stageI == stages[j] )
      {
         perm[(*ni)++] = j;
      }
      else if ( stage0 == stages[j] )
      {
         perm[(*n0)++] = j;
      }
   }

   return 0;
}

/**
 * @brief Permutes row (equation) indices based on their GAMS model stage and type.
 *
 * This function categorizes equations into current-stage equality, current-stage inequality,
 * linking equality, and linking inequality constraints, and populates a permutation array.
 * This is a key step in structuring the problem for a block-decomposition solver.
 *
 * @param gmo GAMS Model Object handle.
 * @param strict If true, an error is reported for equations not belonging to stageI or stageN.
 * @param m Total number of equations in the GAMS model.
 * @param stageI The stage identifier for equations belonging to the current block.
 * @param stageN The stage identifier for linking equations (typically numBlocks+OFFSET).
 * @param meq Pointer to store the count of current-stage equality constraints.
 * @param mleq Pointer to store the count of current-stage inequality constraints.
 * @param mLeq Pointer to store the count of linking equality constraints.
 * @param mLleq Pointer to store the count of linking inequality constraints.
 * @param perm Output array to store the permuted original indices of equations.
 * @return 0 on success, non-zero on failure.
 */
int doRowPermutation(const gmoHandle_t gmo, const int strict, const int m, const int stageI, const int stageN, int32_t* meq, int32_t* mleq,
      int32_t* mLeq, int32_t* mLleq, int perm[]) {
   int i,rc;
   char rowname[GMS_SSSIZE];

   double* stages = (double *) malloc(m*sizeof(double));
   int* eTypes = (int *) malloc(m*sizeof(int));
   rc = gmoGetEquScale(gmo,stages);
   if ( rc )
      PRINTANDEXIT("Problems accessing equation stages");
   rc = gmoGetEquType(gmo, eTypes);
   if ( rc )
      PRINTANDEXIT("Problems accessing equation types");

   for ( i=0; i<m; i++ )
   {
      if ( gmoequ_N == eTypes[i] )
         continue;
      if ( eTypes[i] > gmoequ_N )
         PRINTANDEXIT("Unknown row type %d in row %s", eTypes[i], gmoGetEquNameOne(gmo,i,rowname));

      if ( stageI == stages[i] )
      {
         if ( gmoequ_E == eTypes[i] )
            (*meq)++;
         else
            (*mleq)++;
      }
      else if ( stageN == stages[i] )
      {
         if ( gmoequ_E == eTypes[i] )
            (*mLeq)++;
         else
            (*mLleq)++;
      }
      else if ( strict )
         PRINTANDEXIT("Unmatched stage %d of row %s while reading stage %d of %d stages", (int) stages[i], gmoGetEquNameOne(gmo,i,rowname), stageI, stageN);
   }
   *mLleq = *meq + *mleq + *mLeq;
   *mLeq = *meq + *mleq;
   *mleq = *meq;
   *meq = 0;

   for ( i=0; i<m; i++ )
   {
      if ( gmoequ_N == eTypes[i] )
         continue;
      if ( stageI == stages[i] )
      {
         if ( gmoequ_E == eTypes[i] )
            perm[(*meq)++] = i;
         else
            perm[(*mleq)++] = i;
      }
      else if ( stageN == stages[i] )
      {
         if ( gmoequ_E == eTypes[i] )
            perm[(*mLeq)++] = i;
         else
            perm[(*mLleq)++] = i;
      }
   }

   return 0;
}

/**
 * @brief Extracts a submatrix from the GAMS Model Object (GMO) into a sparse format.
 *
 * This function reads a specified range of rows from the GMO and populates a sparse
 * matrix representation in row-major format. It is used to build the block matrices
 * for PIPS-IPM++.
 *
 * @param gmo GAMS Model Object handle.
 * @param mStart Starting row index (0-based) in the GMO.
 * @param mEnd Ending row index (0-based, exclusive) in the GMO.
 * @param rm Output array for row-major pointers (cumulative count of non-zeros per row).
 * @param col Output array for column indices of non-zero elements.
 * @param val Output array for values of non-zero elements.
 * @param nnz Pointer to store the total number of non-zero elements found.
 * @return 0 on success, non-zero on failure.
 */
int fillMatrix(const gmoHandle_t gmo, const int mStart, const int mEnd, int32_t rm[], int col[], double val[], int64_t* nnz)
{
   int m = mEnd - mStart;
   int i, nz, nlnz, n=gmoN(gmo);
   int* colidx = (int *) malloc(n*sizeof(int));
   double* jacval = (double *) malloc(n*sizeof(double));

   assert(m);
   rm[0] = 0;
   for ( i=0; i<m; i++)
   {
      if ( gmoGetRowSparse (gmo,i+mStart,colidx,jacval,NULL,&nz,&nlnz) )
         PRINTANDEXIT("Cannot get row %d in sparse format", i+mStart);
      assert(0==nlnz);
      rm[i+1] = rm[i] + nz;
      memcpy(col+rm[i],colidx,nz*sizeof(int));
      memcpy(val+rm[i],jacval,nz*sizeof(double));
   }
   *nnz = rm[m];
   free(colidx);
   free(jacval);
   return 0;
}

int readBlockSqueezed(int numBlocks,         /** < total number of blocks n in problem 0..n */
              int actBlock,                  /** < number of block to read 0..n */
              int strict,                    /** < indicator for clean blocks */
              const char* cntrFilename,      /** < Control filename */
              const char* blk0DictFilename,  /** < Dictionary file name for block 0 */
              const char* GAMSSysDir,        /** < GAMS system directory to locate shared libraries (can be NULL) */
              GMSPIPSBlockData_t* blk)       /** < block structure to be filled */
{
   gevHandle_t  fGEV=NULL;
   gmoHandle_t  fGMO=NULL;
   char msg[GMS_SSSIZE];
   int rc=0;

   assert(blk);
   assert(numBlocks>0);
   assert(actBlock>=0 && actBlock<numBlocks);

   memset(blk,0,sizeof(GMSPIPSBlockData_t)); /* Initialize everything to 0/NULL */
   blk->numBlocks = numBlocks;
   blk->blockID = actBlock;

   if ( GAMSSysDir )
   {
      rc = gevCreateD (&fGEV, GAMSSysDir, msg, sizeof(msg));
      if (!rc)
         PRINTANDEXIT("Could not create gev object: %s\n", msg);
      rc = gmoCreateD (&fGMO, GAMSSysDir, msg, sizeof(msg));
      if (!rc)
         PRINTANDEXIT("Could not create gmo object: %s\n", msg);
   }
   else
   {
      rc = gevCreate (&fGEV, msg, sizeof(msg));
      if (!rc)
         PRINTANDEXIT("Could not create gev object: %s\n", msg);
      rc = gmoCreate (&fGMO, msg, sizeof(msg));
      if (!rc)
         PRINTANDEXIT("Could not create gmo object: %s\n", msg);
   }

   assert(cntrFilename);
   rc = gevInitEnvironmentLegacy(fGEV,cntrFilename);
   if (rc)
      PRINTANDEXIT("Failed gevInitEnvironmentLegacy\n");

   rc = gmoRegisterEnvironment(fGMO, fGEV, msg);
   if (rc)
      PRINTANDEXIT("Could not register gev environment: %s\n", msg);

   rc = gmoLoadDataLegacy(fGMO, msg);
   if (rc)
      PRINTANDEXIT("Could not load data: %s\n", msg);

   /* Make sure objective variable and objective row are at the end */
   gmoIndexBaseSet(fGMO, 0);
   if ( gmoN(fGMO)!=gmoObjVar(fGMO)-1 )
      PRINTANDEXIT("Objective variable not at the of columns\n");

   if ( gmoM(fGMO)!=gmoObjRow(fGMO)-1 )
      PRINTANDEXIT("Objective equation not at the of rows\n");

   /* First we set some GMO objective function flavors */
   gmoObjStyleSet(fGMO, gmoObjType_Fun);
   gmoObjReformSet(fGMO, 1);

   if ( 0 == actBlock )
   {
      int mAStart, mAEnd;
      int mCStart, mCEnd;
      int mBLStart, mBLEnd;
      int mDLStart, mDLEnd;
      int gmom = gmoM(fGMO), gmon = gmoN(fGMO), n0, pipsm, pipsn;
      int* rowPerm;
      int* colPerm;

      rowPerm = (int *) malloc(gmom * sizeof(int));
      colPerm = (int *) malloc(gmon * sizeof(int));

      rc = doRowPermutation(fGMO, gmom, strict, actBlock+OFFSET, numBlocks+OFFSET, &(blk->mA), &(blk->mC), &(blk->mBL), &(blk->mDL), rowPerm);
      assert(0==rc);

      rc = doColumnPermutation(fGMO, gmon, strict, actBlock+OFFSET, OFFSET, &(blk->ni), &n0, colPerm);
      assert(0==rc);

      pipsn = blk->ni;
      pipsm = blk->mA + blk->mC + blk->mBL + blk->mDL;

      rc = gmoSetRvEquPermutation(fGMO, rowPerm, pipsm);
      if (rc)
         PRINTANDEXIT("Could not install row permutation\n");
      free(rowPerm);

      rc = gmoSetRvVarPermutation(fGMO, colPerm, pipsn);
      if (rc)
         PRINTANDEXIT("Could not install column permutation\n");
      free(colPerm);

      /* Now fill the block */

      mAStart  = 0;      mAEnd  = mAStart  + blk->mA;
      mCStart  = mAEnd;  mCEnd  = mCStart  + blk->mC;
      mBLStart = mCEnd;  mBLEnd = mBLStart + blk->mBL;
      mDLStart = mBLEnd; mDLEnd = mDLStart + blk->mDL;

#if defined(GMSGENPIPSINPUTMAIN)
      /* Write row permutation for linking constraints to disk */
      {
         FILE* fpLinkingRowsPerm;
         int i;
         if ( (fpLinkingRowsPerm = fopen("block0LCPerm.txt", "w")) == NULL )
            PRINTANDEXIT("Error opening block0LCPerm.txt for writing\n");
         fprintf(fpLinkingRowsPerm,"%d %d\n",gmom,mDLEnd-mBLStart);
         for ( i=mBLStart; i<mDLEnd; i++ )
            fprintf(fpLinkingRowsPerm,"%d %d\n",i,rowPerm[i]);
         fclose(fpLinkingRowsPerm);
      }
      /* Write column permutation for linking variables to disk */
      {
         FILE* fpLinkingColumnsPerm;
         int j;
         if ( (fpLinkingColumnsPerm = fopen("block0LVPerm.txt", "w")) == NULL )
            PRINTANDEXIT("Error opening block0LVPerm.txt for writing\n");
         fprintf(fpLinkingColumnsPerm,"%d %d\n",gmon,pipsn);
         for ( j=0; j<pipsn; j++ )
            fprintf(fpLinkingColumnsPerm,"%d %d\n",j,colPerm[j]);
         fclose(fpLinkingColumnsPerm);
      }
#endif

      /* Variable allocation */
      blk->c     = (double *)  calloc(blk->ni, sizeof(double));
      blk->xlow  = (double *)  calloc(blk->ni, sizeof(double));
      blk->xupp  = (double *)  calloc(blk->ni, sizeof(double));
      blk->ixlow = (int16_t *) calloc(blk->ni, sizeof(int16_t));
      blk->ixupp = (int16_t *) calloc(blk->ni, sizeof(int16_t));

      if (!gmoGetObjVector(fGMO,blk->c,NULL))
         PRINTANDEXIT("Could not get objective vector\n");
      if (!gmoGetVarLower(fGMO, blk->xlow))
         PRINTANDEXIT("Could not get variable lower bound\n");
      if (!gmoGetVarUpper(fGMO, blk->xupp))
         PRINTANDEXIT("Could not get variable lower bound\n");
      /* Set indicator vectors */
      {
         int j;
         for ( j=0; j<gmon; j++)
         {
            if (blk->xlow[j]!=GMS_SV_MINF)
               blk->ixlow[j] = 1;
            if (blk->xupp[j]!=GMS_SV_PINF)
               blk->ixupp[j] = 1;
         }
      }
      if ( blk->mA )
         blk->b     = (double *)  calloc(blk->mA,   sizeof(double));
      if ( blk->mC )
      {
         blk->clow  = (double *)  calloc(blk->mC,   sizeof(double));
         blk->cupp  = (double *)  calloc(blk->mC,   sizeof(double));
         blk->iclow = (int16_t *) calloc(blk->mC,   sizeof(int16_t));
         blk->icupp = (int16_t *) calloc(blk->mC,   sizeof(int16_t));
      }
      if ( blk->mBL )
         blk->bL    = (double *)  calloc(blk->mBL,  sizeof(double));
      if ( blk->mDL )
      {
         blk->dlow  = (double *)  calloc(blk->mDL,  sizeof(double));
         blk->dupp  = (double *)  calloc(blk->mDL,  sizeof(double));
         blk->idlow = (int16_t *) calloc(blk->mDL,  sizeof(int16_t));
         blk->idupp = (int16_t *) calloc(blk->mDL,  sizeof(int16_t));
      }

      {
         int i;
         double* rhs = (double *)  malloc(gmom*sizeof(double));
         int* eType = (int *)  malloc(gmom*sizeof(double));

         if (!gmoGetRhs(fGMO,rhs))
            PRINTANDEXIT("Could not get rhs vector\n");
         if (!gmoGetEquType(fGMO,eType))
            PRINTANDEXIT("Could not get equation type vector\n");

         if ( blk->mA )
            memcpy(blk->b,   rhs+mAStart ,blk->mA *sizeof(double));
         if ( blk->mC )
         {
            memcpy(blk->clow,rhs+mCStart ,blk->mC *sizeof(double));
            memcpy(blk->cupp,rhs+mCStart ,blk->mC *sizeof(double));
            memcpy(blk->bL,  rhs+mBLStart,blk->mBL*sizeof(double));
         }
         if ( blk->mDL )
         {
            memcpy(blk->dlow,rhs+mDLStart,blk->mDL*sizeof(double));
            memcpy(blk->dupp,rhs+mDLStart,blk->mDL*sizeof(double));
         }

         for ( i=mCStart; i<mCEnd; i++ )
         {
            assert(eType[i]==gmoequ_L || eType[i]==gmoequ_G);
            if ( gmoequ_L == eType[i] )
               blk->icupp[i-mCStart] = 1;
            else
               blk->iclow[i-mCStart] = 1;
         }
         for ( i=mDLStart; i<mDLEnd; i++ )
         {
            assert(eType[i]==gmoequ_L || eType[i]==gmoequ_G);
            if ( gmoequ_L == eType[i])
               blk->idupp[i-mDLStart] = 1;
            else
               blk->idlow[i-mDLStart] = 1;
         }
         free(rhs);
         free(eType);
      }

#define FILLMATRIX(mat)                                                                              \
         if ( blk->m##mat )                                                                          \
         {                                                                                           \
            blk->rm##mat  = (int32_t *) calloc(blk->m##mat+1, sizeof(int32_t));                      \
            if ( fillMatrix(fGMO,m##mat##Start,m##mat##End,blk->rm##mat,jcol,jval,&(blk->nnz##mat)) )\
               return 1;                                                                             \
            MATALLOC(mat);                                                                           \
            memcpy(blk->ci##mat,jcol,sizeof(int)*blk->nnz##mat);                                     \
            memcpy(blk->val##mat,jcol,sizeof(double)*blk->nnz##mat);                                 \
         }

      /* Fill matrices */
      {
         int gmonz = gmoNZ(fGMO);
         int* jcol = (int *) malloc(gmonz * sizeof(int));
         double* jval = (double *) malloc(gmonz * sizeof(double));

         FILLMATRIX(A);
         FILLMATRIX(C);
         FILLMATRIX(BL);
         FILLMATRIX(DL);

         free(jcol);
         free(jval);
      }
   }

   gmoFree(&fGMO);
   gevFree(&fGEV);
   return 0;
}
#endif

void copyGDXSymbol(int         numBlocks,
                   int         actBlock,
                   gdxHandle_t bGDX[],
                   gdxHandle_t fGDX,
                   const char* symName,
                   const int   nUelOffSet,
                   const int   offSet,
                   const int   stage[],
                   const int   vstage[],
                   const int   estage[],
                   const int   uelmap[],
                   const int   linkingBlock,
                   const int   readType,
                   const int   objVarUel,
                   const int   objRowUel)
{
   int k, rc;
   int symNr=0, symType=0, symDim=0, recNr=0, userInfo=0;
   int dimFirst=0;
   gdxValues_t   vals;
   gdxUelIndex_t keyInt;
   char symText[GMS_SSSIZE];

   rc = gdxFindSymbol(fGDX, symName, &symNr);
   if (!rc && 0==strcmp(symName,"ANl"))
   {
      printf("Copying %s\n", symName); fflush(stdout);
      for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
      {
         GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], symName, "Non-linear Jacobian indicator", 2, dt_par, 0));
         GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
		 if (actBlock >= 0) break;
      }
      return;
   }
   if (!rc && 0==strcmp(symName,"iobj"))
   {
      printf("Copying %s\n", symName); fflush(stdout);
      vals[GMS_VAL_LEVEL] = 0;
      keyInt[0] = objRowUel;
      for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
      {
         GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], symName, "Objective row (if reformulation possible, empty otherwise)", 1, dt_set, 0));
         GDXSAVECALLX(bGDX[k],gdxDataWriteRaw (bGDX[k], keyInt, vals));
         GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
 		 if (actBlock >= 0) break;
      }
      return;
   }
   if (!rc && 0==strcmp(symName,"jb"))
   {
      printf("Copying %s\n", symName); fflush(stdout);
      for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
      {
         GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], symName, "binary variables", 1, dt_set, 0));
         GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
		 if (actBlock >= 0) break;
      }
      return;
   }
   if (!rc && 0==strcmp(symName,"ji"))
   {
      printf("Copying %s\n", symName); fflush(stdout);
      for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
      {
         GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], symName, "integer variables", 1, dt_set, 0));
         GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
		 if (actBlock >= 0) break;
      }
      return;
   }
   if (!rc && 0==strcmp(symName,"objconst"))
   {
      printf("Copying %s\n", symName); fflush(stdout);
      for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
      {
         GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], symName, "objective constant", 1, dt_set, 0));
         GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
		 if (actBlock >= 0) break;
      }
      return;
   }
   GDXSAVECALLX(fGDX,gdxSymbolInfo(fGDX, symNr, symText, &symDim, &symType));
   GDXSAVECALLX(fGDX,gdxSymbolInfoX(fGDX, symNr, &recNr, &userInfo, symText));
   printf("Copying %s (#recs=%d)\n", symName, recNr); fflush(stdout);

   for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
   {
      GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], symName, symText, symDim, symType, userInfo));
      if (actBlock >= 0) break;
   }
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &recNr));

   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      if ( 0 == readType || 3 == readType )
      {
         int blk;
         blk = stage[uelmap[keyInt[0] - 1]];
         if (blk==linkingBlock)
         {
            for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
            {
               GDXSAVECALLX(bGDX[k],gdxDataWriteRaw (bGDX[k], keyInt, vals));
               if (actBlock >= 0) break;
            }
         }
         else
         {
            assert(blk<numBlocks);
			if (actBlock<0 || actBlock==blk)
			{
				GDXSAVECALLX(bGDX[blk],gdxDataWriteRaw (bGDX[blk], keyInt, vals));
			}
         }
      }
      else if ( 1 == readType )
      {
         for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
         {
            GDXSAVECALLX(bGDX[k],gdxDataWriteRaw (bGDX[k], keyInt, vals));
            if (actBlock >= 0) break;
         }
      }
      else if ( 2 == readType )
      {
         int row = uelmap[keyInt[0]-1], col = uelmap[keyInt[1]-1];
         int jblk = vstage[col], iblk = estage[row];
         if (iblk<numBlocks)
         {
            if ( jblk!=0 && jblk!=iblk) /* Bad matrix element */
               printf("*** Unexpected matrix coefficient %f of equation e%d (stage=%d) and variable x%d (stage=%d)\n", vals[GMS_VAL_LEVEL], row+1,estage[row]+offSet,col+1,vstage[col]+offSet);
            else if (iblk > 0)
            {
     			   if (actBlock<0 || actBlock==iblk)
	     		   {
			   	   GDXSAVECALLX(bGDX[iblk],gdxDataWriteRaw (bGDX[iblk], keyInt, vals));
			      }
            }
            else /* iblk == 0 */
            {
               assert(jblk<numBlocks);
   			   if (actBlock<0 || actBlock==jblk)
   			   {
	  		    	   GDXSAVECALLX(bGDX[jblk],gdxDataWriteRaw (bGDX[jblk], keyInt, vals));
		    	   }
            }
         }
         else /* linking constraint */
         {
            if ( keyInt[1] == objVarUel )
            {
               for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
               {
                  GDXSAVECALLX(bGDX[k],gdxDataWriteRaw (bGDX[k], keyInt, vals));
                  if (actBlock >= 0) break;
               }
            }
            else
            {
               assert(jblk<numBlocks);
   			   if (actBlock<0 || actBlock==jblk)
   			   {
	     			   GDXSAVECALLX(bGDX[jblk],gdxDataWriteRaw (bGDX[jblk], keyInt, vals));
			      }
            }
         }
      }
   }
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   for (k=(actBlock < 0)? 0:actBlock; k<numBlocks; k++)
   {
      GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
      if (actBlock >= 0) break;
   }
}

int gdxSplitting(const int numBlocks,        /** < total number of blocks n in problem 0..n */
              const int actBlock,            /** < block to split from big GDX file, -1 split all */
              const int offset,              /** < indicator for clean blocks */
              const int skipStrings,         /** < indicator for not registering uels and strings */
              const char* gdxFilename)       /** < GDX file name with CONVERTD jacobian structure */
{
   gdxHandle_t  fGDX=NULL;
   gdxHandle_t* bGDX=NULL;

   char msg[GMS_SSSIZE];
   int rc=0;
   int symNr=0, recNr=0;
   int gdxN = 0, gdxM = 0, gdxNNZ = 0;
   int objVarUel=0, objRowUel=0;
   int dimFirst=0, numUels;
   gdxValues_t  vals;
   gdxUelIndex_t keyInt;
   int /*i=0,j=0,*/k=0;
   char bFileStem[GMS_SSSIZE], fileName[GMS_SSSIZE];
   int* varstage = NULL;
   int* rowstage = NULL;
   int* isE = NULL;
   int intMaxBlock = 0;
   //INT64 size;
   int* varmap;
   int* rowmap;
   int* uelmap;
   int count;
   int varcount;
   int objvarrowcnt = 0;
   bool keepObjVar = false;
   int numpipsvar = 0, numpipsrow = 0;

   assert(numBlocks>0);
   assert(gdxFilename);

   rc = gdxCreate (&fGDX, msg, sizeof(msg));
   if ( !rc )
   {
      printf("Could not create gdx object: %s\n", msg);
      return 1;
   }

   gdxOpenRead(fGDX, gdxFilename, &rc);
   if (rc)
   {
      printf("Could not open GDX file %s (errNr=%d)\n", gdxFilename, rc);
      return 1;
   }

   printf("Reading equations stages\n");fflush(stdout);
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "i", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &gdxM));
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   rowstage = (int *)calloc(gdxM,sizeof(int));
   rowmap = (int *)calloc(gdxM, sizeof(int));
   if (actBlock <= 0)
	   isE = (int *)calloc(gdxM,sizeof(int));
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "e", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &rc));

   /* mapping the position of the row to the uel id */
   count = 0;
   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      rowmap[count] = keyInt[0];
      rowstage[count] = (int) vals[GMS_VAL_SCALE] - offset;
	   if ((actBlock <= 0) && (vals[GMS_VAL_LOWER] == vals[GMS_VAL_UPPER]))
		  isE[keyInt[0]-1] = 1;

      count++;
   }
   assert(count == gdxM);
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

   printf("Reading variable stages\n");fflush(stdout);
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "j", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &gdxN));
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   varstage = (int *) calloc(gdxN,sizeof(int));
   varmap = (int *) calloc(gdxN,sizeof(int));

   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "x", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &rc));
   varcount = 0;
   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      int blk;
      blk = (int) vals[GMS_VAL_SCALE] - offset;
      varmap[varcount] = keyInt[0];
      varstage[varcount] = blk;
      if (blk>intMaxBlock)
         intMaxBlock = blk;
      varcount++;
   }
   assert(varcount <= gdxN);
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));


   if (intMaxBlock+offset != numBlocks)
   {
      printf("numblocks from command line (%d) does not match blocks in GDX file (%d)\n", numBlocks, intMaxBlock+offset);
      return 1;
   }
   {
      char* lastdot;
         strcpy(bFileStem,gdxFilename);
      lastdot = strrchr (bFileStem, '.');
      if (lastdot != NULL)
           *lastdot = '\0';

   }

   GDXSAVECALLX(fGDX,gdxSystemInfo (fGDX, &symNr, &numUels));
   bGDX = (gdxHandle_t*) calloc(numBlocks, sizeof(gdxHandle_t));
   for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++)
   {
      int nUel;
      rc = gdxCreate (&(bGDX[k]), msg, sizeof(msg));
      if ( !rc )
      {
         printf("Could not create %dth gdx object: %s\n", k, msg);
         return 1;
      }
      rc = snprintf(fileName, GMS_SSSIZE, "%s%d.gdx", bFileStem, k);
      if( rc < 0 )  abort();
      gdxOpenWrite (bGDX[k], fileName, "gdxSplitter", &rc);
      assert(!rc);
	  gdxStoreDomainSetsSet(bGDX[k],0);

      if ( !skipStrings )
      {
         if (0==k)
         {
            printf("#UELs: %d\n",numUels);
            fflush(stdout);
         }

         printf("UEL Registration block %d\n",k);fflush(stdout);
         GDXSAVECALLX(bGDX[k],gdxUELRegisterRawStart(bGDX[k]));
         for (nUel=1; nUel<=numUels; nUel++)
         {
            char uel[GMS_SSSIZE];
            int map;
            GDXSAVECALLX(fGDX,gdxUMUelGet (fGDX,nUel,uel,&map));
            GDXSAVECALLX(bGDX[k],gdxUELRegisterRaw(bGDX[k],uel));
         }

         for (nUel=1; nUel<=numUels; nUel++)
         {
            char elemText[GMS_SSSIZE];
            int node, rc;
            rc = gdxGetElemText (fGDX, nUel, elemText, &node);
            if (0==rc) break;
            GDXSAVECALLX(bGDX[k],gdxAddSetText(bGDX[k], elemText, &node));
         }
         GDXSAVECALLX(bGDX[k],gdxUELRegisterDone(bGDX[k]));
      }
      else
      {
          GDXSAVECALLX(bGDX[k],gdxDataWriteRawStart(bGDX[k], "numUel", "Number of UELS", 0, GMS_DT_PAR, 0));
          vals[GMS_VAL_LEVEL] = numUels;
          GDXSAVECALLX(bGDX[k],gdxDataWriteRaw (bGDX[k], keyInt, vals));
          GDXSAVECALLX(bGDX[k],gdxDataWriteDone(bGDX[k]));
      }
      if (actBlock >= 0)
		  break;

   }

   /* Get objective uels */
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "jobj", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &recNr));
   gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst);
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   objVarUel = keyInt[0];
   assert(objVarUel);
   /* if the varcount == gdxN, then the mapping for the objective variable has already been stored. Otherwise, we need
    * to store the mapping.
    */
   if (varcount < gdxN)
      varmap[varcount] = objVarUel;

   rc = gdxFindSymbol(fGDX, "iobj", &symNr);
   if (!rc) /* old jacobian without iobj */
   {
      GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "A", &symNr));
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &recNr));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
         if (objVarUel==keyInt[1])
         {
            if (objRowUel)
            {
               objRowUel = 0;
               break;
            }
            else
            {
               objRowUel = keyInt[0];
            }
         }

      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   }
   else
   {
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &recNr));
      rc = gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst);
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
      if (rc)
         objRowUel = keyInt[0];

      assert(rc == 0 || objRowUel);
   }

   /* passing over the matrix to identify if the objective function is defined as a single variable */
   GDXSAVECALLX(fGDX, gdxFindSymbol(fGDX, "A", &symNr));
   GDXSAVECALLX(fGDX, gdxDataReadRawStart(fGDX, symNr, &gdxNNZ));

   while (gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst)) {
      if (objVarUel == keyInt[1]) {
         if (objvarrowcnt) {
            keepObjVar = true;
            break;
         }
         objvarrowcnt++;
      }
   }

   /* if there is a single objective variable, then we set the objective row uel to 0 */
   if (keepObjVar) {
      objRowUel = 0;
   }

   /* creating a mapping between the uel id and the var/row index */
   uelmap = (int *) calloc(numUels, sizeof(int));
   assert(numUels >= gdxM + gdxN);
   for (int i = 0; i < gdxM; i++)
      uelmap[rowmap[i] - 1] = i;
   for (int i = 0; i < gdxN; i++)
      uelmap[varmap[i] - 1] = i;

   /* if the objective row doesn't have the stage set, this is set to numBlocks */
   if ( rowstage[uelmap[objRowUel - 1]] == -1 )
      rowstage[uelmap[objRowUel - 1]] = numBlocks;

   numpipsvar = gdxN - (keepObjVar ? 0 : 1);
   numpipsrow = gdxM - (keepObjVar ? 0 : 1);
   /* Create PIPS2GAMS mapping file */
   if ( actBlock <= 0 )
   {
      FILE *fmap;
      int* p2gmap;
      int* p2gblkmap;
      int i,j,k,cnt,start;
      char fileName[GMS_SSSIZE];
      strcpy(fileName,bFileStem);
      fmap = fopen(strcat(fileName,".map"), "w");
      assert(fmap);
      /* NOTE: the last entry of the header is set to 1 to indicate that the variable and row names are stored */
      fprintf(fmap, "%d %d %d %d 1\n", numpipsvar, numpipsrow, objVarUel - gdxM - 1, objRowUel - 1);

      p2gblkmap = (int*) calloc(numBlocks+1,sizeof(int));
      /* Counts by block */
      for (j=0; j<gdxN; j++)
         if (keepObjVar || varmap[j] != objVarUel)
            p2gblkmap[varstage[j]]++;
      /* Calculate start into map array by block */
      start = 0;
      for (k=0; k<numBlocks; k++)
      {
         cnt = p2gblkmap[k];
         p2gblkmap[k] = start;
         start += cnt;
      }
      assert(start == numpipsvar);
      /* Fill map array */
      p2gmap = (int*) malloc(gdxN*sizeof(int));
      for (j=0; j<gdxN; j++)
         if (keepObjVar || varmap[j] != objVarUel)
            p2gmap[p2gblkmap[varstage[j]]++] = j;
      for (j = 0; j < numpipsvar; j++) {
         char elemname[GMS_SSSIZE];
         int node, rc;

         /* writing the mapping. */
         fprintf(fmap, "%d", p2gmap[j]);

         rc = gdxGetElemText(fGDX, varmap[p2gmap[j]], elemname, &node);

         /* if the element text doesn't exist, then we take the UEL name */
         if (!rc)
            rc = gdxUMUelGet(fGDX, varmap[p2gmap[j]], elemname, &node);

         /* if the UEL name also doesn't exist, then we store a generic name */
         if (rc)
            fprintf(fmap, " %s", elemname);
         else
            fprintf(fmap, " x%d", p2gmap[j]);

         fprintf(fmap, "\n");
      }
      free(p2gmap);

      /* Now the same for rows */
      memset(p2gblkmap,0,(numBlocks+1)*sizeof(int));
      /* Counts by block */
      for (i=0; i<gdxM; i++)
         if (keepObjVar || rowmap[i] != objRowUel)
            p2gblkmap[rowstage[i]]++;
      /* Calculate start into map array by block */
      start = 0;
      for (k=0; k<=numBlocks; k++)
      {
         cnt = p2gblkmap[k];
         p2gblkmap[k] = start;
         start += cnt;
      }
      assert(start == numpipsrow);
      /* Fill map array */
      p2gmap = (int*) malloc(gdxM*sizeof(int));
      for (i=0; i<gdxM; i++)
         if (keepObjVar || rowmap[i] != objRowUel)
            p2gmap[p2gblkmap[rowstage[i]]++] = i;
      for (i = 0; i < numpipsrow; i++) {
         char elemname[GMS_SSSIZE];
         int node, rc;
         fprintf(fmap, "%d %d", p2gmap[i], isE[p2gmap[i]]);

         /* we first check if there is element text for the uel */
         rc = gdxGetElemText(fGDX, rowmap[p2gmap[i]], elemname, &node);

         /* if the element text doesn't exist, then we take the UEL name */
         if (!rc)
            rc = gdxUMUelGet(fGDX, rowmap[p2gmap[i]], elemname, &node);

         /* if the UEL name also doesn't exist, then we store a generic name */
         if (rc)
            fprintf(fmap, " %s", elemname);
         else
            fprintf(fmap, " %s%d", isE[p2gmap[i]] ? "e" : "i", p2gmap[i]);

         fprintf(fmap, "\n");
      }
      free(p2gmap);
      free(p2gblkmap);
      fclose(fmap);
      free(isE);
  }

   /* Copy symbols */

   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("size before %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"i",      gdxM,offset,rowstage,NULL,     NULL, uelmap,    numBlocks,0,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after i %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"j",      gdxM,offset,varstage,NULL,     NULL, uelmap,    0        ,3,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after j %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"jobj",   gdxM,offset,NULL,    NULL,     NULL, uelmap,    0        ,1,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after jobj %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"jb",     gdxM,offset,varstage,NULL,     NULL, uelmap,    0        ,3,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after jb %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"ji",     gdxM,offset,varstage,NULL,     NULL, uelmap,    0        ,3,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after ji %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"iobj",   gdxM,offset,NULL,    NULL,     NULL, uelmap,    0        ,1,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after iobj %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"objcoef",gdxM,offset,NULL,    NULL,     NULL, uelmap,    0        ,1,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after objcoef %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"objconst",gdxM,offset,NULL,   NULL,     NULL, uelmap,    0        ,1,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after objconst %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"e",      gdxM,offset,rowstage,NULL,     NULL, uelmap,    numBlocks,0,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after e %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"x",      gdxM,offset,varstage,NULL,     NULL, uelmap,    0        ,3,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after x %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"A",      gdxM,offset,NULL,    varstage, rowstage, uelmap,0        ,2,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after A %ld\n", size);
   copyGDXSymbol(numBlocks,actBlock,bGDX,fGDX,"ANl",    gdxM,offset,NULL,    NULL,     NULL, uelmap,    0        ,1,objVarUel,objRowUel);
   //size = 0; for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++) size += gdxGetMemoryUsed(bGDX[k]); printf("after ANl %ld\n", size);

   if (actBlock <= 0)
	   printf("gmspipscall: gmspips %d %s [scale] ...\n",numBlocks,bFileStem);
   for (k=(actBlock < 0)? 0:actBlock;k<numBlocks; k++)
   {
      int errNr = gdxGetLastError(bGDX[k]);
      if (errNr)
      {
         char s[GMS_SSSIZE];
         gdxErrorStr(bGDX[k], errNr, s);
         printf("GDX Error for GDX file %d: %s\n",k,s);
      }
      assert(0==errNr);
      gdxClose(bGDX[k]);
      gdxFree(&(bGDX[k]));
      if (actBlock >= 0)
		  break;

   }
   gdxClose(fGDX);
   gdxFree(&fGDX);

   if (uelmap) free(uelmap);
   if (varmap) free(varmap);
   if (varstage) free(varstage);
   if (rowmap) free(rowmap);
   if (rowstage) free(rowstage);

   return 0;
}


int readBlock(const int numBlocks,       /** < total number of blocks n in problem 0..n */
              const int actBlock,        /** < number of block to read 0..n */
              const int debugMode,       /** < indicator for clean blocks */
              const int offset,          /** < indicator for clean blocks */
              const char* gdxFilename,   /** < GDX file name with CONVERTD jacobian structure */
              GMSPIPSBlockData_t* blk)   /** < block structure to be filled */
{
   gdxHandle_t  fGDX=NULL;
   char msg[GMS_SSSIZE];
   int rc=0;
   int symNr=0, idummy;
   int gdxN=0, gdxM=0, gdxNNZ=0;
   int dimFirst=0;
   gdxValues_t  vals;
   gdxUelIndex_t keyInt;
   int j, i;
   int* varPerm = NULL;
   int* equTypeNr = NULL;
   int objRowUel=0;
   int objVarUel=0;
   int* cIdxUel=NULL;
   double* cVal=NULL;
   int cCnt=0, badCnt=0, numUels=0;
   double gdxObjCoef = 0.0; /* objcoef given in GDX file, usually used for objective sense */
   double objCoef = 0.0;    /* coefficient of objective variable in the equation that will be reformulated to objective function (if any) */
   double objConstant = 0.0;
   char** varname = NULL;
   char** rowname = NULL;
   int* varstage = NULL;
   int* rowstage = NULL;
   int* vemap = NULL;
   int zjv=0;
   bool keepObjVar = false;

   assert(blk);
   assert(numBlocks>0);
   assert(actBlock>=0 && actBlock<numBlocks);
   assert(gdxFilename);

   memset(blk, 0, sizeof(GMSPIPSBlockData_t)); /* Initialize everything to 0/NULL */

   rc = gdxCreate (&fGDX, msg, sizeof(msg));
   if ( !rc )
   {
      printf("Could not create gdx object: %s\n", msg);
      return 1;
   }

   gdxOpenRead(fGDX, gdxFilename, &rc);
   if (rc)
   {
      printf("Could not open GDX file %s (errNr=%d)\n", gdxFilename, rc);
      char s[GMS_SSSIZE];
      gdxErrorStr(fGDX, rc, s);
      printf("GDX Error for GDX file: %s\n",s);
      return 1;
   }
   {
	   double sv[GMS_SVIDX_MAX];
       GDXSAVECALLX(fGDX,gdxGetSpecialValues(fGDX,sv));
       sv[GMS_SVIDX_EPS] = 0.0;
       GDXSAVECALLX(fGDX,gdxSetReadSpecialValues(fGDX,sv));
   }

   GDXSAVECALLX(fGDX,gdxSystemInfo (fGDX, &symNr, &numUels));
   if ( 0 == numUels )
   {
      GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "numUel", &symNr));
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst);
      numUels = (int) vals[GMS_VAL_LEVEL];
      assert(numUels);
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   }
   vemap = (int*) calloc(numUels,sizeof(int));

   /* Objective variable UEL */
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "objcoef", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
   gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst);
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   gdxObjCoef = vals[GMS_VAL_LEVEL];
   assert(gdxObjCoef != 0.0);

   /* Objective constant UEL */
   if (gdxFindSymbol(fGDX, "objconst", &symNr) != 0)
   {
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst);
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
      objConstant = vals[GMS_VAL_LEVEL];
   }

   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "i", &symNr));
   GDXSAVECALLX(fGDX,gdxSymbolInfoX (fGDX, symNr, &gdxM, &idummy, msg));
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "j", &symNr));
   GDXSAVECALLX(fGDX,gdxSymbolInfoX (fGDX, symNr, &gdxN, &idummy, msg));

   if ( debugMode )
   {
      int i=0,j=0;
      GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "j", &symNr));
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      varname = (char **) calloc(gdxN, sizeof(char*));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
      {
         int node, textNr = (int) vals[GMS_VAL_LEVEL];
         char buf[GMS_SSSIZE];
         gdxGetElemText(fGDX, textNr, buf, &node);
         varname[j] = (char *)malloc(sizeof(char)*(strlen(buf)+1));
         strcpy(varname[j],buf);
         j++;
      }
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

      j = 0;
      GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "x", &symNr));
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      varstage = (int *) malloc(gdxN*sizeof(int));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
         varstage[j++] = (int) vals[GMS_VAL_SCALE];
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

      GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "i", &symNr));
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      rowname = (char **) calloc(gdxM, sizeof(char*));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
      {
         int node, textNr = (int) vals[GMS_VAL_LEVEL];
         char buf[GMS_SSSIZE];
         gdxGetElemText(fGDX, textNr, buf, &node);
         rowname[i] = (char *)malloc(sizeof(char)*(strlen(buf)+1));
         strcpy(rowname[i],buf);
         i++;
      }
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

      i = 0;
      GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "e", &symNr));
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      rowstage = (int *)malloc(gdxM*sizeof(int));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
         rowstage[i++] = (int) vals[GMS_VAL_SCALE];
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   }

   /* Objective variable UEL */
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "jobj", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
   gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst);
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   objVarUel = keyInt[0];
   assert(objVarUel);

   DEBUG("First pass over the matrix to identify objective function");
   /* First pass over the matrix to identify objective function */
   cVal = (double *)malloc(gdxN*sizeof(double));
   cIdxUel = (int *)malloc(gdxN*sizeof(int));

   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "A", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &gdxNNZ));

   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      if ( 1==dimFirst && 0==objRowUel ) /* New row */
         cCnt = 0;
      if (objVarUel == keyInt[1])
      {
         if ( objRowUel )
         {
            if (0 == actBlock) {
               printf("Objective variable used in more than one row: e%d e%d\n", objRowUel, keyInt[0]);
               printf("Objective function will comprise only the objective variable.\n");
            }
            keepObjVar = true;
            break;
         }
         objRowUel = keyInt[0];
         objCoef = vals[GMS_VAL_LEVEL];
      }
      else if ((0==objRowUel || keyInt[0] == objRowUel) && !zjv )
      {
         cVal[cCnt] = vals[GMS_VAL_LEVEL];
         cIdxUel[cCnt] = keyInt[1];
         cCnt++;
      }
   }
   /* No objective coefficients */
   if (0==objRowUel)
      cCnt = 0;

   /* if there is a single objective variable, then we need to adjust the objective coefficient accordingly */
   if (keepObjVar) {
      objRowUel = 0;
      cIdxUel[0] = objVarUel;
      cVal[0] = 1.0;
      cCnt = 1;
      objCoef = -1.0;
   }

   blk->numBlocks = numBlocks;
   blk->blockID = actBlock;

   DEBUG("First pass over the variables to get variable counts right");
   /* First pass over the variables to get variable counts right */
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "j", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
   {  int n = 1;
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
         vemap[keyInt[0]-1] = n++;
   }
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "x", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
   varPerm = (int *) calloc(gdxN, sizeof(gdxN));
   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      int blockNr = (int) vals[GMS_VAL_SCALE] - offset;
      int n = vemap[keyInt[0]-1]-1;
      if ( !keepObjVar && objVarUel==keyInt[0] ) /* skip objective variable */
         continue;
      if ( 0 == blockNr )
      {
         varPerm[n] = 1;
         blk->n0++;
      }
      else if ( actBlock == blockNr )
      {
         varPerm[n] = blockNr+1;
         blk->ni++;
      }
      else if ( debugMode > 1 )
         printf("*** Variable %s with block index %d while scanning for block index %d\n", varname[n],blockNr+offset, actBlock+offset);
   }
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

   {
      int n0=0, ni=blk->n0;
      for ( j=0; j<gdxN; j++)
      {
         if (0==varPerm[j])
            continue;
         if (1==varPerm[j])
            varPerm[j] = ++n0;
         else
            varPerm[j] = ++ni;
      }
      assert(blk->n0==n0);
      assert(n0+blk->ni==ni);
   }
   if ( 0 == actBlock )
      blk->ni = blk->n0;

   if ( 0==blk->ni )
   {
      if ( 0==actBlock )
       {
          printf("Zero joint variable count!\n");
		  zjv = 1;
       }
	   else
       {
          printf("Zero variable count for block %d!\n", actBlock);
          return 1;
       }
   }

   if (!zjv)
   {
      /* Variable allocation */
      blk->c     = (double *)  calloc(blk->ni, sizeof(double));
      blk->xlow  = (double *)  calloc(blk->ni, sizeof(double));
      blk->xupp  = (double *)  calloc(blk->ni, sizeof(double));
      blk->ixlow = (int16_t *) calloc(blk->ni, sizeof(int16_t));
      blk->ixupp = (int16_t *) calloc(blk->ni, sizeof(int16_t));
      blk->ixtyp = (int16_t *) calloc(blk->ni, sizeof(int16_t));

      DEBUG("Second pass over the variables to get the bounds");
      /* Second pass over the variables to get the bounds */
      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      {  int n=0;
         while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
         {
            int blockNr = (int) vals[GMS_VAL_SCALE] - offset;
            if ( !keepObjVar && objVarUel==keyInt[0] ) /* skip objective variable */
               continue;
            if ( actBlock == blockNr )
            {
               if ( GMS_SV_MINF!=vals[GMS_VAL_LOWER] )
               {
                  blk->xlow[n] = vals[GMS_VAL_LOWER];
                  blk->ixlow[n] = 1;
               }
               if ( GMS_SV_PINF!=vals[GMS_VAL_UPPER] )
               {
                  blk->xupp[n] = vals[GMS_VAL_UPPER];
                  blk->ixupp[n] = 1;
               }
               n++;
               assert(n<=blk->ni);
            }
         }
      }
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

      if ( !zjv )
      {
          rc = gdxFindSymbol(fGDX, "jb", &symNr);
          if ( rc == 1 )
          {
              GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
              while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
              {
                  int col = vemap[keyInt[0]-1]-1;
                  if ( 0==varPerm[col] )
                  {
                     if ( debugMode > 1)
                        printf("*** Binary variable %s with block index %d while scanning for block index %d\n", varname[col], varstage[col], actBlock+offset);
                     continue;
                  }
                  if ( varPerm[col] <= blk->n0 && actBlock > 0 )
                     continue;

                  col = varPerm[col] - ((varPerm[col] <= blk->n0)? 1:(blk->n0+1));
                  blk->ixtyp[col] = 1;
              }
              GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
          }
          rc = gdxFindSymbol(fGDX, "ji", &symNr);
          if ( rc == 1 )
          {
              GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
              while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
              {
                  int col = vemap[keyInt[0]-1]-1;
                  if ( 0==varPerm[col] )
                  {
                     if ( debugMode > 1)
                        printf("*** Integer variable %s with block index %d while scanning for block index %d\n", varname[col], varstage[col], actBlock+offset);
                     continue;
                  }
                  if ( varPerm[col] <= blk->n0 && actBlock > 0 )
                     continue;

                  col = varPerm[col] - ((varPerm[col] <= blk->n0)? 1:(blk->n0+1));
                  blk->ixtyp[col] = 2;
              }
              GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
          }
      }


   }
   blk->objconstant = objConstant / gdxObjCoef;
   blk->gdxobjcoef = gdxObjCoef;

   if (1 == actBlock && gdxObjCoef != 1.0) {
      if (gdxObjCoef == -1.0)
         printf("Note: Problem converted to minimization sense for PIPS-IPM++. Objective values in solver log are negated!\n");
      else
         printf("Note: Divided objective function by %g due to value of objcoef in GDX file!\n", gdxObjCoef);
   }

   assert(cCnt==0 || objCoef>1e-9 || objCoef<-1e-9);
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

   DEBUG("First pass over the equations to get equation counts right");
   /* First pass over the equations to get equation counts right */
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "i", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
   {  int m = 1;
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
         vemap[keyInt[0]-1] = m++;
   }
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "e", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
   equTypeNr = (int *) calloc(gdxM, sizeof(int));
   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      int blockNr = (int) vals[GMS_VAL_SCALE] - offset;
      int m = vemap[keyInt[0]-1]-1;
      if ( GMS_SV_MINF==vals[GMS_VAL_LOWER] && GMS_SV_PINF==vals[GMS_VAL_UPPER] ) /* =n= */
         continue;
      if ( objRowUel==keyInt[0] ) /* skip objective defining row */
         continue;
      if ( actBlock == blockNr )
      {
         if ( GMS_SV_MINF==vals[GMS_VAL_LOWER] || GMS_SV_PINF==vals[GMS_VAL_UPPER] ) /* =l= or =g= */
            equTypeNr[m] = 2;
         else /* =e= */
            equTypeNr[m] = 1;
      }
      else if ( numBlocks == blockNr ) /* linking constraint */
      {
         if ( GMS_SV_MINF==vals[GMS_VAL_LOWER] || GMS_SV_PINF==vals[GMS_VAL_UPPER] ) /* =l= or =g= */
            equTypeNr[m] = 4;
         else /* =e= */
            equTypeNr[m] = 3;
      }
      else if ( debugMode > 1 )
         printf("*** Equation %s with block index %d while scanning for block index %d\n", rowname[m],blockNr+offset, actBlock+offset);

   }
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));

   for ( j=0; j<cCnt; j++ )
   {
      int col = vemap[cIdxUel[j]-1]-1;
      if ( 0==varPerm[col] )
      {
         if ( debugMode > 1)
            printf("*** Objective (%s) coefficient of variable %s with block index %d while scanning for block index %d\n", rowname[vemap[objRowUel-1]-1], varname[col], varstage[col], actBlock+offset);
         continue;
      }
      if ( varPerm[col] <= blk->n0 && actBlock > 0 )
         continue;

      col = varPerm[col] - ((varPerm[col] <= blk->n0)? 1:(blk->n0+1));
      blk->c[col] = -cVal[j] / objCoef / gdxObjCoef;
   }

   for ( i=0; i<gdxM; i++)
   {
      switch (equTypeNr[i])
      {
         case 1: blk->mA++; break;
         case 2: blk->mC++; break;
         case 3: blk->mBL++; break;
         case 4: blk->mDL++; break;
      }
   }

   if ( blk->mA )
   {
      blk->b   = (double *)  calloc(blk->mA,   sizeof(double));
      blk->rmA = (int32_t *) calloc(blk->mA+1, sizeof(int32_t));
      if ( 0!=actBlock )
         blk->rmB = (int32_t *) calloc(blk->mA+1, sizeof(int32_t));
   }
   if ( blk->mC )
   {
      blk->clow  = (double *)  calloc(blk->mC,   sizeof(double));
      blk->cupp  = (double *)  calloc(blk->mC,   sizeof(double));
      blk->iclow = (int16_t *) calloc(blk->mC,   sizeof(int16_t));
      blk->icupp = (int16_t *) calloc(blk->mC,   sizeof(int16_t));
      blk->rmC   = (int32_t *) calloc(blk->mC+1, sizeof(int32_t));
      if ( 0!=actBlock )
         blk->rmD = (int32_t *) calloc(blk->mC+1, sizeof(int32_t));
   }
   if ( blk->mBL )
   {
      blk->bL   = (double *)  calloc(blk->mBL,   sizeof(double));
      blk->rmBL = (int32_t *) calloc(blk->mBL+1, sizeof(int32_t));
   }

   if ( blk->mDL )
   {
      blk->dlow  = (double *)  calloc(blk->mDL,   sizeof(double));
      blk->dupp  = (double *)  calloc(blk->mDL,   sizeof(double));
      blk->idlow = (int16_t *) calloc(blk->mDL,   sizeof(int16_t));
      blk->idupp = (int16_t *) calloc(blk->mDL,   sizeof(int16_t));
      blk->rmDL  = (int32_t *) calloc(blk->mDL+1, sizeof(int32_t));
   }

   DEBUG("Second pass over the equations to get lhs/rhs");
   /* Second pass over the equations to get lhs/rhs */
   {
      int mA=0, mC=0, mBL=0, mDL=0;

      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &idummy));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
      {
         int blockNr = (int) vals[GMS_VAL_SCALE] - offset;
         if ( GMS_SV_MINF==vals[GMS_VAL_LOWER] && GMS_SV_PINF==vals[GMS_VAL_UPPER] ) /* =n= */
            continue;
         if ( objRowUel==keyInt[0] ) /* skip objective defining row */
            continue;
         if ( actBlock == blockNr )
         {
            if ( GMS_SV_MINF==vals[GMS_VAL_LOWER] ) /* =l= */
            {
               blk->cupp[mC] = vals[GMS_VAL_UPPER];
               blk->icupp[mC++] = 1;
            }
            else if ( GMS_SV_PINF==vals[GMS_VAL_UPPER] ) /* =g= */
            {
               blk->clow[mC] = vals[GMS_VAL_LOWER];
               blk->iclow[mC++] = 1;
            }
            else /* =e= */
               blk->b[mA++] = vals[GMS_VAL_LOWER];
         }
         else if ( numBlocks == blockNr ) /* linking constraint */
         {
            if ( GMS_SV_MINF==vals[GMS_VAL_LOWER] ) /* =l= */
            {
               blk->dupp[mDL] = vals[GMS_VAL_UPPER];
               blk->idupp[mDL++] = 1;
            }
            else if ( GMS_SV_PINF==vals[GMS_VAL_UPPER] ) /* =g= */
            {
               blk->dlow[mDL] = vals[GMS_VAL_LOWER];
               blk->idlow[mDL++] = 1;
            }
            else /* =e= */
               blk->bL[mBL++] = vals[GMS_VAL_LOWER];
         }
      }
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
      assert(mA==blk->mA);
      assert(mC==blk->mC);
      assert(mBL==blk->mBL);
      assert(mDL==blk->mDL);
   }

   if (zjv) goto skipMatrix;
   /* For now */
   //assert(0==blk->mBL);
   //assert(0==blk->mDL);

   DEBUG("Second pass over the matrix to get nnz counts right");
   /* Second pass over the matrix to get nnz counts right */
   GDXSAVECALLX(fGDX,gdxFindSymbol(fGDX, "A", &symNr));
   GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &gdxNNZ));
   while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
   {
      int row = vemap[keyInt[0]-1]-1;
      int col = vemap[keyInt[1]-1]-1;

      //printf("actblk %d gdxN %d gdxM %d col %d coluel %d row %d rowuel %d\n", actBlock, gdxN, gdxM, keyInt[1], col, row, keyInt[0]);
      if ( objRowUel==keyInt[0] ) /* skip objective defining row */
         continue;
      if ( 0 == varPerm[col] && 0 == equTypeNr[row] ) /* skip block not relevant to actBlock */
         continue;
      if ( varPerm[col] <= blk->n0 && 0==equTypeNr[row] ) /* skip block not relevant to actBlock */
         continue;
      if ( equTypeNr[row] > 2 &&  0 == varPerm[col] ) /* skip nz in BL/DL not relevant to actBlock */
         continue;
      /* Skip the nz in BL/DL for block 0 variables if actBlock!=0 */
      if ( varPerm[col] <= blk->n0 && equTypeNr[row] > 2 && 0!=actBlock)
         continue;
      if ( !(varPerm[col] && equTypeNr[row]) )
      {
         badCnt++;
         //printf("i=%d j=%d row=%d col=%d  varPerm[col]=%d blk->n0=%d equTypeNr[row]=%d\n",keyInt[0],keyInt[1],row,col, varPerm[col], blk->n0, equTypeNr[row]);
         if ( debugMode )
            printf("*** Unexpected matrix coefficient %f of equation %s (stage=%d) and variable %s (stage=%d) while scanning for block index %d [col %d coluel %d vp %d row %d rowuel %d et %d]\n", vals[GMS_VAL_LEVEL], rowname[row],rowstage[row], varname[col], varstage[col], actBlock+offset,col,keyInt[1],varPerm[col],row,keyInt[0],equTypeNr[row]);
      }

      if ( varPerm[col] <= blk->n0 )
      {
         switch (equTypeNr[row])
         {
            case 1: blk->nnzA++; break;
            case 2: blk->nnzC++; break;
            case 3: blk->nnzBL++; break;
            case 4: blk->nnzDL++; break;
         }
      }
      else
      {
         switch (equTypeNr[row])
         {
            case 1: blk->nnzB++; break;
            case 2: blk->nnzD++; break;
            case 3: blk->nnzBL++; break;
            case 4: blk->nnzDL++; break;
         }
      }
   }
   GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));
   if (badCnt)
   {
      printf("*** The variable and equation annotation in block %d is not suitable for PIPS-IPM++.\n", actBlock);
      printf("*** There are unexpected matrix coefficients where var.stage != equ.stage and not linking.\n");
      if (!debugMode)
         printf("*** Add -d to the gmschk call to see details.\n");
      return 1;
   }
   assert( 0 == badCnt );

   MATALLOC(A);
   MATALLOC(B);
   MATALLOC(C);
   MATALLOC(D);
   MATALLOC(BL);
   MATALLOC(DL);

   DEBUG("Third pass over the matrix to setup the matrix structures");
   //printf("mA %d mC %d mBL %d mDL %d\n", blk->mA, blk->mC, blk->mBL, blk->mDL);
   //printf("n0 %d mi %d\n", blk->n0, blk->ni);
   /* Third pass over the matrix to setup the matrix structures */
   {

      int mA=0, mC=0, mBL=0, mDL=0;
      int lastA=0, lastB=0, lastC=0, lastD=0, lastBL=0, lastDL=0;
      int irow=0, icol=0, lastrow=-1;

      GDXSAVECALLX(fGDX,gdxDataReadRawStart(fGDX, symNr, &gdxNNZ));
      while ( gdxDataReadRaw(fGDX, keyInt, vals, &dimFirst) )
      {
         int row = vemap[keyInt[0]-1]-1;
         int col = vemap[keyInt[1]-1]-1;
         int doX; /* 1:A 2:C 3:BL 4:DL 5:B 6:D*/

         //printf("uel %d %d val %f col %d varPerm %d row %d etype %d\n", keyInt[0], keyInt[1], vals[GMS_VAL_LEVEL], col, varPerm[col], row, equTypeNr[row] );
         if ( objRowUel==keyInt[0] ) /* skip objective defining row */
            continue;
         if ( 0 == varPerm[col] && 0 == equTypeNr[row] ) /* skip block not relevant to actBlock */
            continue;
         if ( varPerm[col] <= blk->n0 && 0==equTypeNr[row] ) /* skip block not relevant to actBlock */
            continue;

         if (1==dimFirst) /* new row */
         {
            int i;
            for (i=lastrow+1; i<row; i++)
            {
               if ( 3 == equTypeNr[i] )
                  ++mBL;
               else if ( 4 == equTypeNr[i] )
                  ++mDL;
            }
            lastrow = row;
            switch (equTypeNr[row])
            {
               case 1: irow = ++mA;  break;
               case 2: irow = ++mC;  break;
               case 3: irow = ++mBL; break;
               case 4: irow = ++mDL; break;
            }
         }
         if ( equTypeNr[row] > 2 &&  0 == varPerm[col] ) /* skip nz in BL/DL not relevant to actBlock */
            continue;
         /* Skip the nz in BL/DL for block 0 variables if actBlock!=0 */
         if ( varPerm[col] <= blk->n0 && equTypeNr[row] > 2 && 0!=actBlock)
            continue;
         if ( varPerm[col] <= blk->n0 )
         {
            doX = equTypeNr[row];
            icol = varPerm[col]-1;
         }
         else
         {
            doX = (equTypeNr[row]<3)? equTypeNr[row]+4:equTypeNr[row];
            icol = varPerm[col] - blk->n0-1;
         }

#define MATSTORE(mat)                                                                                \
{                                                                                                    \
   while (last##mat<irow) { blk->rm##mat[last##mat+1] = blk->rm##mat[last##mat]; last##mat++; }      \
   blk->ci##mat[blk->rm##mat[irow]] = icol; blk->val##mat[blk->rm##mat[irow]] = vals[GMS_VAL_LEVEL]; \
   blk->rm##mat[irow]++;                                                                             \
}
         //printf("dox %d irow %d icol %d\n", doX, irow, icol);fflush(stdout);
         switch (doX)
         {
            case 1: MATSTORE(A); break;
            case 2: MATSTORE(C); break;
            case 3: MATSTORE(BL); break;
            case 4: MATSTORE(DL); break;
            case 5: MATSTORE(B); break;
            case 6: MATSTORE(D); break;
         }
      }
      GDXSAVECALLX(fGDX,gdxDataReadDone(fGDX));


#define FILLMAT(mat,mmat)                                                                              \
if (blk->rm##mat)                                                                                      \
{                                                                                                      \
   while (last##mat<blk->m##mmat) {blk->rm##mat[last##mat+1] = blk->rm##mat[last##mat]; last##mat++; } \
   assert(blk->nnz##mat==blk->rm##mat[blk->m##mmat]);                                                  \
}

      DEBUG("Finalize matrix structures");
      FILLMAT(A,A);
      FILLMAT(C,C);
      FILLMAT(BL,BL);
      FILLMAT(DL,DL);
      FILLMAT(B,A);
      FILLMAT(D,C);
   }

   skipMatrix:
   gdxClose(fGDX);
   gdxFree(&fGDX);
   free(equTypeNr);
   free(varPerm);
   free(cIdxUel);
   free(cVal);
   free(vemap);

   if (debugMode)
   {
      int i,j;
      for (j=0; j<gdxN; j++)
         free(varname[j]);
      free(varname);
      free(varstage);
      for (i=0; i<gdxM; i++)
         free(rowname[i]);
      free(rowname);
      free(rowstage);
   }
   DEBUG("Returning from readBlock");

   return 0;
}

int initGMSPIPSIO()
{
   return 0;
}

#if defined(__cplusplus)
}
#endif
