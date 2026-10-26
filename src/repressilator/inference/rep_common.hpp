#pragma once

// Repressilator CLE solvers shared by the repressilator drivers. theta is the
// full vector (alpha0, alpha, K, n, beta, gamma); states are
// (M1, P1, M2, P2, M3, P3). The solvers return all six paths at the
// observation times, species-major.

#include "sim/boundary.hpp"
#include "sim/models/repressilator.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace rep_common {

using REP = sim::Repressilator;
// Strang splitting: proteins (half), mRNAs (full), proteins (half).
using REPSchedule =
    sim::Schedule<sim::HalfBlock<1, 3, 5>, sim::FullBlock<0, 2, 4>,
                  sim::HalfBlock<1, 3, 5>>;

// Euler--Maruyama.
inline std::vector<double> simulate_em(const double *theta, std::uint64_t seed,
                                       int A, double total_time, double obs_dt,
                                       const std::array<double, 6> &x0) {
  sim::OnlineNoise noise(REP::n_reactions, seed);
  return sim::solve_full<REP>(REP::em_step, noise, theta, x0, total_time,
                              obs_dt, A);
}

// Strang splitting with Lamperti ODE-SDE inner steps, projected at zero.
inline std::vector<double> simulate_split(const double *theta,
                                          std::uint64_t seed, int A,
                                          double total_time, double obs_dt,
                                          const std::array<double, 6> &x0) {
  sim::OnlineNoise noise(REP::n_reactions, seed);
  auto substep = [](double *x, double h, const double *inc, const double *th) {
    sim::substep_halves<REP, sim::OdeSde<sim::Project0>, REPSchedule>(x, h, inc,
                                                                       th);
  };
  return sim::solve_halves<REP>(substep, noise, theta, x0, total_time, obs_dt,
                                A);
}

// The three protein paths [P1, P2, P3] of a six-species path.
inline std::vector<double> proteins(const std::vector<double> &traj) {
  const std::size_t L = traj.size() / 6;
  std::vector<double> y(3 * L);
  for (std::size_t t = 0; t < L; ++t) {
    y[0 * L + t] = traj[1 * L + t];
    y[1 * L + t] = traj[3 * L + t];
    y[2 * L + t] = traj[5 * L + t];
  }
  return y;
}

} // namespace rep_common
