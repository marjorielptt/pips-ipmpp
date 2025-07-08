/*
 * Mc30Scaler.C
 *
 *  Created on: Nov 6, 2020
 *      Author: bzfkempk
 */
#include "Mc30Scaler.h"

#include "../LinearAlgebra/Dense/DenseVector.hpp"

#include <algorithm>

#ifndef FNAME
#define FNAME(f) f ## _
#endif

#ifdef WITH_MC30
/** MC30 function from HSL library (symbols resolved at linktime) */
extern "C"
{
   PIPS_DECL_MC30AD(FNAME(mc30ad));
}
#endif

Mc30Scaler::Mc30Scaler()
#ifdef WITH_MC30
   // use HSL functions that should be available in linked HSL library
   : mc30ad(&::FNAME(mc30ad))
#endif
{ }

void Mc30Scaler::loadHSLFunction(std::shared_ptr<LibraryLoader>& hslloader)
{
#ifndef WITH_MC30
   assert(hslloader != NULL);
   mc30ad = (PIPS_DECL_MC30AD(*))hslloader->loadSymbol("mc30ad");
#endif
   assert(mc30ad != NULL);
}

void Mc30Scaler::getFortranIndex(const int* rowM, const int* colM, int length, int max_index) {
   assert(length > 0);
   if (static_cast<size_t>(length) > rowM_ft_indexed.size()) {
      rowM_ft_indexed.resize(length);
      colM_ft_indexed.resize(length);
   }

   auto transform_index = [max_index](int c_idx) {
      assert(c_idx + 1 < max_index);
      return c_idx + 1;
   };

   std::transform(rowM, rowM + length, rowM_ft_indexed.begin(), transform_index);
   std::transform(colM, colM + length, colM_ft_indexed.begin(), transform_index);
}

void Mc30Scaler::scaleMatrixTripletFormat(int n, int nnz, double* M, const int* rowM, const int* colM, bool fortran_indexed) {
   assert(n > 0);
   assert(nnz > 0);

   if (!fortran_indexed)
      getFortranIndex(rowM, colM, nnz, n);

   /* set working arrays for scaling */
   if (scaling_factors.size() < static_cast<size_t>(n)) {
      scaling_factors.resize(n);
      scaling_workspace.resize(4 * n);
   }

   /* compute the log scaling factors */
   mc30ad(&n, &nnz, M, fortran_indexed ? rowM : rowM_ft_indexed.data(), fortran_indexed ? colM : colM_ft_indexed.data(),
         scaling_factors.data(), scaling_workspace.data(), &scaling_output_control, &scaling_error);
   assert(scaling_error == 0);

   /* compute the scaling factors */
   for (size_t i = 0; i < scaling_factors.size(); ++i)
      scaling_factors[i] = std::exp(scaling_factors[i]);

   /* do the actual scaling */
   if (fortran_indexed) {
      for (int i = 0; i < nnz; ++i) {
         const double scale_ai = scaling_factors[rowM[i] - 1] * scaling_factors[colM[i] - 1];
         M[i] *= scale_ai;
      }
   }
   else {
      for (int i = 0; i < nnz; ++i) {
         const double scale_ai = scaling_factors[rowM[i]] * scaling_factors[colM[i]];
         M[i] *= scale_ai;
      }
   }
}

void Mc30Scaler::scaleVector(Vector<double>& vec_in) const {
   DenseVector<double>& vec = dynamic_cast<DenseVector<double>&>(vec_in);
   assert(static_cast<size_t>(vec.length()) == scaling_factors.size());

   for (size_t i = 0; i < scaling_factors.size(); ++i)
      vec[i] *= scaling_factors[i];
}

void Mc30Scaler::unscaleVector(Vector<double>& vec_in) const {
   DenseVector<double>& vec = dynamic_cast<DenseVector<double>&>(vec_in);
   assert(static_cast<size_t>(vec.length()) == scaling_factors.size());

   for (size_t i = 0; i < scaling_factors.size(); ++i)
      vec[i] /= scaling_factors[i];
}

