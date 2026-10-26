#pragma once
#include "utilities.hpp"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sim {

namespace detail {

template <typename Model, typename = void> struct HasSetTime : std::false_type {};

template <typename Model>
struct HasSetTime<Model, std::void_t<decltype(Model::set_time(0.0))>>
    : std::true_type {};

template <typename Model> inline void maybe_set_time(double t) {
  if constexpr (HasSetTime<Model>::value) {
    Model::set_time(t);
  }
}

} // namespace detail

template <typename Model, typename SubstepFn, typename Noise, int IncMultiplier>
inline std::vector<double>
solve(SubstepFn substep, Noise &noise, const double *theta,
      const std::array<double, Model::dim> &x0, const double total_time,
      const double observational_interval, const int A) {
  static_assert(Model::dim > 0, "Model::dim must be > 0");
  if (A <= 0)
    throw std::runtime_error("A must be > 0");

  constexpr int D = Model::dim;
  constexpr int R = Model::n_reactions;

  const int n_intervals =
      util::compute_n_intervals(total_time, observational_interval);
  const size_t L = (size_t)(n_intervals + 1);
  const double h = observational_interval / double(A);
  noise.set_h(h);

  double x[D];
  std::vector<double> out(L * (size_t)D);
  for (int d = 0; d < D; ++d) {
    x[d] = x0[d];
    out[d * L] = x0[d];
  }

  double inc[IncMultiplier * R];
  double t = 0.0;
  detail::maybe_set_time<Model>(0.0);

  for (int j = 0; j < n_intervals; ++j) {
    for (int k = 0; k < A; ++k) {
      if constexpr (IncMultiplier == 1)
        noise.next_full(inc);
      else
        noise.next_halves(inc);

      detail::maybe_set_time<Model>(t);
      substep(x, h, inc, theta);
      t += h;
    }
    for (int d = 0; d < D; ++d)
      out[(size_t)d * L + (size_t)(j + 1)] = x[d];
  }

  return out;
}

template <typename Model, typename SubstepFn, typename Noise>
inline std::vector<double>
solve_full(SubstepFn substep, Noise &noise, const double *theta,
           const std::array<double, Model::dim> &x0, const double total_time,
           const double observational_interval, const int A) {
  return solve<Model, SubstepFn, Noise, 1>(
      substep, noise, theta, x0, total_time, observational_interval, A);
}

template <typename Model, typename SubstepFn, typename Noise>
inline std::vector<double>
solve_halves(SubstepFn substep, Noise &noise, const double *theta,
             const std::array<double, Model::dim> &x0, const double total_time,
             const double observational_interval, const int A) {
  return solve<Model, SubstepFn, Noise, 2>(
      substep, noise, theta, x0, total_time, observational_interval, A);
}

} // namespace sim
