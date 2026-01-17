/*
 * pipsdef.h
 *
 *  Created on: 29.01.2018
 *      Author: bzfrehfe
 */

#ifndef PIPS_IPM_CORE_UTILITIES_PIPSDEF_H_
#define PIPS_IPM_CORE_UTILITIES_PIPSDEF_H_

#include "mpi_debug.h"
#include "omp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "custom_mpi_types.h"

using Permutation = std::vector<unsigned int>;

const double pips_eps = 1e-13;
const double pips_eps0 = 1e-40;

static const double feastol = 1.0e-6; // was 1.0e-6
static const double infinity = 1.0e30;

static inline double relativeDiff(double val1, double val2) {
   const double val1Abs = std::fabs(val1);
   const double val2Abs = std::fabs(val2);
   const double div = std::max(1.0, std::max(val1Abs, val2Abs));

   return (val1 - val2) / div;
}

/** Given a type that has '<<' implemented, return the std::string that is being printed to a stream (useful for printing objects via printf). */
template <typename T>
std::string to_string(const T& value) {
   std::ostringstream oss;
   oss << value;
   return oss.str();
}

#define assert_if_then_else(antecedent, consequent1, consequent2) assert((!(antecedent) || (consequent1)) && ((antecedent) || (consequent2)))
#define assert_if_then(antecedent, consequent) assert(!(antecedent) || (consequent))
#define assert_iff(a, b) assert(((a) && (b)) || (!(a) && !(b)))

#if defined(__GNUC__) || defined(__clang__)
__attribute__((optimize("no-fast-math")))
#endif
inline bool is_inf_neg(double x) {
   return std::isinf(x) && x < 0.0;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((optimize("no-fast-math")))
#endif
inline bool is_inf_pos(double x) {
   return std::isinf(x) && x > 0.0;
}

inline void check_zero(int return_code, std::string message, std::string file, std::string function) {
   if (return_code != 0) {
      throw std::runtime_error("Error encounter: " + message + " - " + file + ":" + function);
   }
}

inline bool PIPSisEQFeas(double val1, double val2) {
   return (std::fabs(val1 - val2) <= feastol);
}

inline bool PIPSisEQ(double val1, double val2, double eps = pips_eps) {
   return (std::fabs(val1 - val2) <= eps);
}

inline bool PIPSisRelEQ(double val1, double val2, double eps = pips_eps) {
   const double reldiff = relativeDiff(val1, val2);

   return (std::fabs(reldiff) <= eps);
}

inline bool PIPSisRelEQFeas(double val1, double val2) {
   const double reldiff = relativeDiff(val1, val2);

   return std::fabs(reldiff) <= feastol;
}

inline bool PIPSisLE(double val1, double val2, double eps = pips_eps) {
   return (val1 <= val2 + eps);
}

inline bool PIPSisLEFeas(double val1, double val2) {
   return (val1 <= val2 + feastol);
}

inline bool PIPSisRelLEFeas(double val1, double val2) {
   const double reldiff = relativeDiff(val1, val2);

   return reldiff <= feastol;
}

inline bool PIPSisLT(double val1, double val2, double eps = pips_eps) {
   return (val1 < val2 - eps);
}

inline bool PIPSisLTFeas(double val1, double val2) {
   return (val1 < val2 - feastol);
}

inline bool PIPSisRelLT(double val1, double val2, double eps = pips_eps) {
   const double reldiff = relativeDiff(val1, val2);

   return (reldiff < -eps);
}

inline bool PIPSisRelLTFeas(double val1, double val2) {
   const double reldiff = relativeDiff(val1, val2);

   return (reldiff < -feastol);
}

inline bool PIPSisZero(double val, double eps0 = pips_eps0) {
   return (std::fabs(val) < eps0);
}

inline bool PIPSisZeroFeas(double val) {
   return (std::fabs(val) < feastol);
}

template <typename T>
inline bool isInVector(const T& elem, const std::vector<T>& vec) {
   return std::find(vec.begin(), vec.end(), elem) != vec.end();
}

template <typename T>
inline bool containsSorted(const std::vector<T>& subset, const std::vector<T>& vec) {
   assert(std::is_sorted(subset.begin(), subset.end()));
   assert(std::is_sorted(vec.begin(), vec.end()));

   return std::includes(vec.begin(), vec.end(), subset.begin(), subset.end());
}

template <typename T>
inline bool contains(const std::vector<T>& subset, const std::vector<T>& vec) {
   std::vector<T> subset_cpy(subset);
   std::vector<T> vec_cpy(vec);

   std::sort(subset_cpy.begin(), subset_cpy.end());
   std::sort(vec_cpy.begin(), vec_cpy.end());

   return containsSorted(subset_cpy, vec_cpy);
}

void doubleLexSort(int first[], int n, int second[], double data[]);

template <typename T>
void permuteArray(const Permutation& permutation, T* array, size_t size) {
   assert(permutation.size() == size && "Permutation size must match array size");

   std::vector<T> temp(array, array + size);

   for (size_t i = 0; i < size; ++i) {
      assert(permutation[i] < size && "Permutation index out of range");
      array[i] = temp[permutation[i]];
   }
}

template <typename T>
inline void permuteVector(const Permutation& perm, std::vector<T>& vec) {
   assert(perm.size() == vec.size());

   std::vector<T> tmp(vec.size());

   for (size_t i = 0; i < vec.size(); ++i)
      tmp[i] = vec[perm[i]];
   vec = std::move(tmp);
}

inline Permutation getInversePermutation(const Permutation& perm) {
   size_t size = perm.size();
   Permutation perm_inv(size, 0);

   for (size_t i = 0; i < size; i++)
      perm_inv[perm[i]] = i;

   return perm_inv;
}

template <typename T>
inline unsigned int getNDistinctValues(const std::vector<T>& values) {
   return std::set<T>(values.begin(), values.end()).size();
}

inline int PIPSgetnOMPthreads() {
   return omp_get_max_threads();
}

/** Basic MPI wrappers with error checking. */

inline int PIPS_MPIgetRank(MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (mpiComm == MPI_COMM_NULL)
      return 0;
   int myrank;
   MPI_CALL(MPI_Comm_rank(mpiComm, &myrank));
   return myrank;
}

inline MPI_Comm PIPS_MPIcreateGroupFromRanks(const int* chosen_ranks, unsigned int n_chosen_ranks, MPI_Comm mpi_comm_all = MPI_COMM_WORLD) {
   MPI_Group all_group;
   MPI_CALL(MPI_Comm_group(MPI_COMM_WORLD, &all_group));

   MPI_Group sub_group;
   MPI_CALL(MPI_Group_incl(all_group, n_chosen_ranks, chosen_ranks, &sub_group));

   MPI_Comm sub_comm;
   MPI_CALL(MPI_Comm_create(mpi_comm_all, sub_group, &sub_comm));

   MPI_CALL(MPI_Group_free(&sub_group));
   return sub_comm;
}

inline MPI_Comm PIPS_MPIcreateGroupFromRanks(const std::vector<int> chosen_ranks, MPI_Comm mpi_comm_all = MPI_COMM_WORLD) {
   return PIPS_MPIcreateGroupFromRanks(chosen_ranks.data(), chosen_ranks.size(), mpi_comm_all);
}

inline bool PIPS_MPIiAmSpecial(int iAmDistrib, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   bool iAmSpecial = true;

   if (iAmDistrib && PIPS_MPIgetRank(mpiComm) > 0)
      iAmSpecial = false;

   return iAmSpecial;
}

inline bool iAmSpecial(int iAmDistrib, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   return PIPS_MPIiAmSpecial(iAmDistrib, mpiComm);
}

inline int PIPS_MPIgetSize(MPI_Comm comm = MPI_COMM_WORLD) {
   if (comm == MPI_COMM_NULL)
      return -1;
   int mysize;
   MPI_CALL(MPI_Comm_size(comm, &mysize));
   return mysize;
}

inline bool PIPS_MPIgetDistributed(MPI_Comm comm = MPI_COMM_WORLD) {
   return PIPS_MPIgetSize(comm) > 1;
}

inline void PIPS_MPIallreduceInPlace(void* buffer, int count, MPI_Datatype datatype, MPI_Op op, MPI_Comm comm = MPI_COMM_WORLD) {
   MPI_CALL(MPI_Allreduce(MPI_IN_PLACE, buffer, count, datatype, op, comm));
}

inline void PIPS_MPIallreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype datatype, MPI_Op op, MPI_Comm comm = MPI_COMM_WORLD) {
   MPI_CALL(MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm));
}

inline void PIPS_MPIallgatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, const int* recvcounts, const int* displs,
      MPI_Datatype recvtype, MPI_Comm comm = MPI_COMM_WORLD) {
   MPI_CALL(MPI_Allgatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs, recvtype, comm));
}

inline void PIPS_MPIallgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount, MPI_Datatype recvtype,
      MPI_Comm comm = MPI_COMM_WORLD) {
   MPI_CALL(MPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm));
}

inline void PIPS_MPIgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount, MPI_Datatype recvtype, int root,
      MPI_Comm comm = MPI_COMM_WORLD) {
   MPI_CALL(MPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm));
}

inline void PIPS_MPIgatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, const int* recvcounts, const int* displs,
      MPI_Datatype recvtype, int root, MPI_Comm comm = MPI_COMM_WORLD) {
   MPI_CALL(MPI_Gatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs, recvtype, root, comm));
}

void inline PIPS_MPIabortInfeasible(std::string message, std::string file, std::string function, MPI_Comm comm = MPI_COMM_WORLD) {
   std::cerr << "Infesibility detected in " << file << " function " << function << "!\n";
   std::cerr << "Message: " << message << "\n";
   std::cerr << "Aborting now.\n";
   MPI_CALL(MPI_Abort(comm, 1));
}

void inline _PIPS_MPIabortIf(bool cond, const std::string& message, const char* file, int line) {
   if (cond) {
      std::cerr << "Called MPI_Abort in " << file << " at " << line << " saying " << message << "\n";
      MPI_CALL(MPI_Abort(MPI_COMM_WORLD, 1));
   }
}
#define PIPS_MPIabortIf(cond, message) _PIPS_MPIabortIf(cond, message, __FILE__, __LINE__)

template <typename T>
struct get_mpi_datatype_t {
   static inline MPI_Datatype get();
};

// specialization for particular types:
template <>
inline MPI_Datatype get_mpi_datatype_t<int>::get() {
   return MPI_INT;
};

template <>
inline MPI_Datatype get_mpi_datatype_t<long>::get() {
   return MPI_LONG;
};

template <>
inline MPI_Datatype get_mpi_datatype_t<long long>::get() {
   return MPI_LONG_LONG;
};

template <>
inline MPI_Datatype get_mpi_datatype_t<double>::get() {
   return MPI_DOUBLE;
};

template <>
inline MPI_Datatype get_mpi_datatype_t<char>::get() {
   return MPI_CHAR;
};

template <>
inline MPI_Datatype get_mpi_datatype_t<bool>::get() {
   return MPI_CXX_BOOL;
};

template <>
inline MPI_Datatype get_mpi_datatype_t<unsigned int>::get() {
   return MPI_UNSIGNED;
};

/* long unsigned int == unsigned long */
template <>
inline MPI_Datatype get_mpi_datatype_t<long unsigned int>::get() {
   return MPI_UNSIGNED_LONG;
};

template <typename T>
inline MPI_Datatype get_mpi_datatype(const T&) {
   return get_mpi_datatype_t<T>::get();
};

template <typename T>
inline MPI_Datatype get_mpi_datatype(T*) {
   return get_mpi_datatype_t<T>::get();
};

template <typename T>
inline MPI_Datatype get_mpi_datatype(const T* const) {
   return get_mpi_datatype_t<T>::get();
};

template <typename T>
struct get_mpi_locdatatype_t {
   static inline MPI_Datatype get();
};

template <>
inline MPI_Datatype get_mpi_locdatatype_t<float>::get() {
   return MPI_FLOAT_INT;
};

template <>
inline MPI_Datatype get_mpi_locdatatype_t<double>::get() {
   return MPI_DOUBLE_INT;
};

template <>
inline MPI_Datatype get_mpi_locdatatype_t<long>::get() {
   return MPI_LONG_INT;
};

template <>
inline MPI_Datatype get_mpi_locdatatype_t<int>::get() {
   return MPI_2INT;
};

template <>
inline MPI_Datatype get_mpi_locdatatype_t<short>::get() {
   return MPI_SHORT_INT;
};

template <>
inline MPI_Datatype get_mpi_locdatatype_t<long double>::get() {
   return MPI_LONG_DOUBLE_INT;
};

template <typename T>
inline MPI_Datatype get_mpi_locdatatype(const T&) {
   return get_mpi_locdatatype_t<T>::get();
};

template <typename T>
inline MPI_Datatype get_mpi_locdatatype(const T* const) {
   return get_mpi_locdatatype_t<T>::get();
};

template <typename T>
inline MPI_Datatype get_mpi_locdatatype(T*) {
   return get_mpi_locdatatype_t<T>::get();
};

template <typename T>
inline std::vector<std::pair<T, int>> PIPS_MPIminlocArray(const T* localmin, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (length <= 0)
      return std::vector<std::pair<T, int>>();

   const int my_rank = PIPS_MPIgetRank(mpiComm);
   std::vector<std::pair<T, int>> pairs(length);

   for (unsigned int i = 0; i < pairs.size(); ++i) {
      pairs[i].first = localmin[i];
      pairs[i].second = my_rank;
   }

   PIPS_MPIallreduce(MPI_IN_PLACE, &pairs[0], length, get_mpi_locdatatype(localmin), MPI_MINLOC, mpiComm);

   return pairs;
}

template <typename T>
inline std::vector<std::pair<T, int>> PIPS_MPIminlocArray(const std::vector<T>& localmin, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (localmin.size() == 0)
      return std::vector<std::pair<T, int>>();

   const int my_rank = PIPS_MPIgetRank(mpiComm);
   std::vector<std::pair<T, int>> pairs(localmin.size());

   for (unsigned int i = 0; i < pairs.size(); ++i) {
      pairs[i].first = localmin[i];
      pairs[i].second = my_rank;
   }

   PIPS_MPIallreduce(MPI_IN_PLACE, &pairs[0], localmin.size(), get_mpi_locdatatype(localmin[0]), MPI_MINLOC, mpiComm);

   return pairs;
}

template <typename T>
inline std::vector<std::pair<T, int>> PIPS_MPImaxlocArray(const T* localmax, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (length <= 0)
      return std::vector<std::pair<T, int>>();

   const int my_rank = PIPS_MPIgetRank(mpiComm);
   std::vector<std::pair<T, int>> pairs(length);

   for (unsigned int i = 0; i < pairs.size(); ++i) {
      pairs[i].first = localmax[i];
      pairs[i].second = my_rank;
   }

   PIPS_MPIallreduce(MPI_IN_PLACE, &pairs[0], length, get_mpi_locdatatype(localmax), MPI_MAXLOC, mpiComm);

   return pairs;
}

template <typename T>
inline std::vector<std::pair<T, int>> PIPS_MPImaxlocArray(const std::vector<T>& localmax, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (localmax.size() == 0)
      return std::vector<std::pair<T, int>>();

   const int my_rank = PIPS_MPIgetRank(mpiComm);
   std::vector<std::pair<T, int>> pairs(localmax.size());

   for (unsigned int i = 0; i < pairs.size(); ++i) {
      pairs[i].first = localmax[i];
      pairs[i].second = my_rank;
   }

   PIPS_MPIallreduce(MPI_IN_PLACE, &pairs[0], localmax.size(), get_mpi_locdatatype(localmax[0]), MPI_MAXLOC, mpiComm);

   return pairs;
}

template <typename T>
inline T PIPS_MPIgetMin(const T& localmin, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   T globalmin = 0.0;
   PIPS_MPIallreduce(&localmin, &globalmin, 1, get_mpi_datatype(localmin), MPI_MIN, mpiComm);

   return globalmin;
}

template <typename T>
inline T PIPS_MPIgetMax(const T& localmax, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   T globalmax = 0.0;
   PIPS_MPIallreduce(&localmax, &globalmax, 1, get_mpi_datatype(localmax), MPI_MAX, mpiComm);

   return globalmax;
}

template <typename T>
void PIPS_MPIgetMaxInPlace(T& max, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   PIPS_MPIallreduce(MPI_IN_PLACE, &max, 1, get_mpi_datatype(max), MPI_MAX, mpiComm);
}

template <typename T>
void PIPS_MPIgetMinInPlace(T& min, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   PIPS_MPIallreduce(MPI_IN_PLACE, &min, 1, get_mpi_datatype(min), MPI_MIN, mpiComm);
}

template <typename T>
inline void PIPS_MPImaxArrayInPlace(T* localmax, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, localmax, length, get_mpi_datatype(localmax), MPI_MAX, mpiComm);
}

template <typename T>
inline void PIPS_MPImaxArrayInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, &elements[0], elements.size(), get_mpi_datatype(&elements[0]), MPI_MAX, mpiComm);
}

template <typename T>
inline void PIPS_MPIminArrayInPlace(T* elements, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, elements, length, get_mpi_datatype(elements), MPI_MIN, mpiComm);
}

template <typename T>
inline void PIPS_MPIminArrayInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, &elements[0], elements.size(), get_mpi_datatype(&elements[0]), MPI_MIN, mpiComm);
}

template <typename T>
inline T PIPS_MPIgetSum(const T& localsummand, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   T sum;
   PIPS_MPIallreduce(&localsummand, &sum, 1, get_mpi_datatype(localsummand), MPI_SUM, mpiComm);

   return sum;
}

template <typename T>
inline void PIPS_MPIgetLogicOrInPlace(T& localval, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   PIPS_MPIallreduce(MPI_IN_PLACE, &localval, 1, get_mpi_datatype(localval), MPI_LOR, mpiComm);
}

template <typename T>
inline T PIPS_MPIgetLogicOr(const T& localval, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   T lor;
   PIPS_MPIallreduce(&localval, &lor, 1, get_mpi_datatype(localval), MPI_LOR, mpiComm);

   return lor;
}

template <typename T>
inline void PIPS_MPIgetLogicAndInPlace(T& localval, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   PIPS_MPIallreduce(MPI_IN_PLACE, &localval, 1, get_mpi_datatype(localval), MPI_LAND, mpiComm);
}

template <typename T>
inline T PIPS_MPIgetLogicAnd(const T& localval, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   T land;
   PIPS_MPIallreduce(&localval, &land, 1, get_mpi_datatype(localval), MPI_LAND, mpiComm);

   return land;
}

template <typename T>
inline void PIPS_MPIlogicOrArrayInPlace(T* elements, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, elements, length, get_mpi_datatype(elements), MPI_LOR, mpiComm);
}

template <typename T>
inline void PIPS_MPIlogicOrArrayInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, &elements[0], elements.size(), get_mpi_datatype(&elements[0]), MPI_LOR, mpiComm);
}

template <typename T>
inline void PIPS_MPIlogicAndArrayInPlace(T* elements, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, elements, length, get_mpi_datatype(elements), MPI_LAND, mpiComm);
}

template <typename T>
inline void PIPS_MPIlogicAndArrayInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, &elements[0], elements.size(), get_mpi_datatype(&elements[0]), MPI_LAND, mpiComm);
}

template <typename T>
inline void PIPS_MPIbitwiseXorArrayInPlace(T* elements, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, elements, length, get_mpi_datatype(elements), MPI_BXOR, mpiComm);
}

template <typename T>
inline void PIPS_MPIbitwiseXorArrayInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, &elements[0], elements.size(), get_mpi_datatype(&elements[0]), MPI_BXOR, mpiComm);
}

template <typename T>
inline bool PIPS_MPIisValueEqual(const T& val, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   std::vector<T> minmax{val, -val};
   PIPS_MPImaxArrayInPlace(minmax, mpiComm);

   return (minmax[0] == -minmax[1]);
}

template <>
inline bool PIPS_MPIisValueEqual(const bool& val, MPI_Comm mpiComm) {
   bool val_copy = val;
   PIPS_MPIgetLogicAndInPlace(val_copy, mpiComm);
   return val_copy;
}

template <typename T>
inline void PIPS_MPIgetSumInPlace(T& sum, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   PIPS_MPIallreduce(MPI_IN_PLACE, &sum, 1, get_mpi_datatype(sum), MPI_SUM, mpiComm);
}

template <typename T>
inline void PIPS_MPIsumArrayInPlace(T* elements, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);

   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, elements, length, get_mpi_datatype(elements), MPI_SUM, mpiComm);
}

template <typename T>
inline void PIPS_MPIsumArrayInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, &elements[0], elements.size(), get_mpi_datatype(&elements[0]), MPI_SUM, mpiComm);
}

template <typename T>
inline void PIPS_MPIsumArray(const T* source, T* dest, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);

   if (length == 0)
      return;

   PIPS_MPIallreduce(source, dest, length, get_mpi_datatype(source), MPI_SUM, mpiComm);
}

template <typename T>
inline void PIPS_MPImaxArray(const T* source, T* dest, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;
   PIPS_MPIallreduce(source, dest, length, get_mpi_datatype(source), MPI_MAX, mpiComm);
}

template <typename T>
inline void PIPS_MPImaxArray(const std::vector<T>& source, std::vector<T>& dest, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(source.size() <= dest.size());
   if (source.size() == 0)
      return;

   PIPS_MPIallreduce(&source[0], &dest[0], source.size(), get_mpi_datatype(&source[0]), MPI_MAX, mpiComm);
}

template <typename T>
inline void PIPS_MPIminArray(const std::vector<T>& source, std::vector<T>& dest, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(source.size() <= dest.size());
   if (source.size() == 0)
      return;

   PIPS_MPIallreduce(&source[0], &dest[0], source.size(), get_mpi_datatype(&source[0]), MPI_MIN, mpiComm);
}

/** All-gather the distributed vectors vec_local and return the gathered result (ordered by rank) as well as start and end position of
 * vec_local in the gathered array. */
template <typename T>
inline std::vector<T> PIPS_MPIallgather(
      const std::vector<T>& vec_local, int& start_vec_local, int& end_vec_local, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   const auto size = PIPS_MPIgetSize(mpiComm);
   std::vector<T> vec_gathered;

   if (size > 1) {
      int rank = PIPS_MPIgetRank(mpiComm);
      /* Allgather the sizes of each vec_local and compute offsets into the result array. */
      std::vector<int> receive_sizes(size);
      std::vector<int> receive_offsets(size);
      int n_vec_local = int(vec_local.size());

      PIPS_MPIallgather(&n_vec_local, 1, MPI_INT, receive_sizes.data(), 1, MPI_INT, mpiComm);

      /* Compute offsets into the result array. */
      receive_offsets[0] = 0;
      for (int i = 1; i < size; ++i)
         receive_offsets[i] = receive_offsets[i - 1] + receive_sizes[i - 1];

      const int n_vec_gathered = receive_offsets.back() + receive_sizes.back();
      start_vec_local = receive_offsets[rank];

      /* not the last rank? */
      if (rank < size - 1) {
         end_vec_local = receive_offsets[rank + 1];
      }
      else {
         assert(rank == size - 1);
         end_vec_local = n_vec_gathered;
      }

      if (n_vec_gathered == 0)
         return {};

      vec_gathered.resize(n_vec_gathered);

      PIPS_MPIallgatherv(vec_local.data(), n_vec_local, get_mpi_datatype(vec_local.data()), vec_gathered.data(), receive_sizes.data(),
            receive_offsets.data(), get_mpi_datatype(vec_gathered.data()), mpiComm);
   }
   else {
      start_vec_local = 0;
      end_vec_local = int(vec_local.size());

      vec_gathered = vec_local;
   }

   return vec_gathered;
}

/** All-gather the distributed vectors vec_local and return the gathered result (ordered by rank). */
template <typename T>
inline std::vector<T> PIPS_MPIallgather(const std::vector<T>& vec_local, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   int _;

   return PIPS_MPIallgather(vec_local, _, _, mpiComm);
}

/** All-gather the distributed vectors vec_local and return the gathered result (ordered by rank) as well as start and end position of
 * vec_local in the gathered array. */
template <typename T>
inline void PIPS_MPIallgather(const T* vec_local, int n_vec_local, T*& vec_gathered, int& n_vec_gathered, int& start_vec_local, int& end_vec_local,
      MPI_Comm mpiComm = MPI_COMM_WORLD) {
   const int size = PIPS_MPIgetSize(mpiComm);

   assert(vec_gathered == nullptr);

   if (size > 1) {
      int rank = PIPS_MPIgetRank(mpiComm);
      /* Allgather the sizes of each vec_local and compute offsets into the result array. */
      std::vector<int> receive_sizes(size);
      std::vector<int> receive_offsets(size);

      PIPS_MPIallgather(&n_vec_local, 1, MPI_INT, receive_sizes.data(), 1, MPI_INT, mpiComm);

      receive_offsets[0] = 0;
      for (int i = 1; i < size; ++i)
         receive_offsets[i] = receive_offsets[i - 1] + receive_sizes[i - 1];

      n_vec_gathered = receive_offsets.back() + receive_sizes.back();
      start_vec_local = receive_offsets[rank];

      /* not the last rank? */
      if (rank < size - 1) {
         end_vec_local = receive_offsets[rank + 1];
      }
      else {
         assert(rank == size - 1);
         end_vec_local = n_vec_gathered;
      }

      if (n_vec_gathered == 0)
         return;

      vec_gathered = new T[n_vec_gathered];

      PIPS_MPIallgatherv(vec_local, n_vec_local, get_mpi_datatype(vec_local), vec_gathered, receive_sizes.data(), receive_offsets.data(),
            get_mpi_datatype(vec_gathered), mpiComm);
   }
   else {
      start_vec_local = 0;
      end_vec_local = n_vec_local;
      n_vec_gathered = n_vec_local;

      vec_gathered = new T[n_vec_local];
      std::uninitialized_copy(vec_local, vec_local + n_vec_local, vec_gathered);
   }
}

/** All-gather the distributed vectors vec_local and return the gathered result (ordered by rank). */
template <typename T>
inline void PIPS_MPIallgather(const T* vec_local, int n_vec_local, T*& vec_gathered, int& n_vec_gathered, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   int _;

   PIPS_MPIallgather(vec_local, n_vec_local, vec_gathered, n_vec_gathered, _, _, mpiComm);
}

inline std::string PIPS_MPIallgatherString(const std::string& str, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   const char* vec_local = str.c_str();
   char* vec_gathered{};
   int n_vec_gathered{0};

   PIPS_MPIallgather(vec_local, str.size(), vec_gathered, n_vec_gathered, mpiComm);

   std::string str_gathered(vec_gathered, n_vec_gathered);
   delete[] vec_gathered;
   return str_gathered;
}

template <typename T>
inline void PIPS_MPIgatherv(
      const T* sendbuf, int sendcnt, T* recvbuf, int* recvcnts, const int* recvoffsets, int root, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(sendcnt >= 0);
   PIPS_MPIgatherv(sendbuf, sendcnt, get_mpi_datatype(sendbuf), recvbuf, recvcnts, recvoffsets, get_mpi_datatype(recvbuf), root, mpiComm);
}

template <typename T>
inline void PIPS_MPIallgather(const T* sendbuf, int sendcnt, T* recvbuf, int recvcnt, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(sendcnt >= 0);
   assert(recvcnt >= 0);
   PIPS_MPIallgather(sendbuf, sendcnt, get_mpi_datatype(recvbuf), recvbuf, recvcnt, get_mpi_datatype(recvbuf), mpiComm);
}

template <typename T>
inline void PIPS_MPIcustomTypeOpInPlace(T* elements, int length, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   assert(length >= 0);
   if (length == 0)
      return;

   PIPS_MPIallreduce(MPI_IN_PLACE, elements, length, MpiType<T>::get_type(), MpiType<T>::get_custom_op(), mpiComm);
}

template <typename T>
inline void PIPS_MPIcustomTypeOpInPlace(std::vector<T>& elements, MPI_Comm mpiComm = MPI_COMM_WORLD) {
   if (elements.size() == 0)
      return;

   PIPS_MPIcustomTypeOpInPlace(&elements[0], elements.size(), mpiComm);
}

#endif
