// What hypre 2.32's CUDA code takes from Thrust and CUDA 13 (CCCL 3) no longer provides, restored for hypre's
// CUDA compiles (forced in by build_pymfem_cuda_mixedint.sh with -include):
//  - thrust::unary_function / thrust::binary_function, the functors' base classes (typedefs only);
//  - thrust::identity, thrust::not1 and thrust::not2;
//  - the headers of thrust::tuple, pair, reverse iterators and the functional objects, which hypre's code
//    used without including them.
#pragma once
#include <thrust/version.h>
#if THRUST_VERSION >= 300000
#include <thrust/tuple.h>
#include <thrust/pair.h>
#include <thrust/functional.h>
#include <thrust/iterator/reverse_iterator.h>
namespace thrust {
template <typename Arg, typename Result>
struct unary_function {
  typedef Arg argument_type;
  typedef Result result_type;
};
template <typename Arg1, typename Arg2, typename Result>
struct binary_function {
  typedef Arg1 first_argument_type;
  typedef Arg2 second_argument_type;
  typedef Result result_type;
};
template <typename T = void>
struct identity {
  typedef T argument_type;
  typedef T result_type;
  __host__ __device__ const T& operator()(const T& x) const { return x; }
};
template <>
struct identity<void> {
  template <typename U>
  __host__ __device__ U&& operator()(U&& x) const { return static_cast<U&&>(x); }
};
template <typename Predicate>
struct unary_negate {
  mutable Predicate pred;  // hypre's predicates have non-const call operators
  __host__ __device__ explicit unary_negate(const Predicate& p) : pred(p) {}
  template <typename T>
  __host__ __device__ bool operator()(const T& x) const { return !pred(x); }
};
template <typename Predicate>
struct binary_negate {
  mutable Predicate pred;
  __host__ __device__ explicit binary_negate(const Predicate& p) : pred(p) {}
  template <typename T1, typename T2>
  __host__ __device__ bool operator()(const T1& x, const T2& y) const { return !pred(x, y); }
};
template <typename Predicate>
__host__ __device__ unary_negate<Predicate> not1(const Predicate& p) { return unary_negate<Predicate>(p); }
template <typename Predicate>
__host__ __device__ binary_negate<Predicate> not2(const Predicate& p) { return binary_negate<Predicate>(p); }
}  // namespace thrust
#endif
