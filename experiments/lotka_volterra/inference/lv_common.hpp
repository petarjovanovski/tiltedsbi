#pragma once

// Lotka--Volterra CLE solvers shared by the LV drivers. Each returns the
// prey and predator paths at the observation times, [prey_0..L, pred_0..L].

#include "sim/boundary.hpp"
#include "sim/noise_drift_noise.hpp"
#include "sim/models/lotka_volterra.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace lv_common {

using LV = sim::LotkaVolterra;
using StrangSchedule =
    sim::Schedule<sim::HalfBlock<0>, sim::FullBlock<1>, sim::HalfBlock<0>>;
using LtOuterSchedule = sim::Schedule<sim::FullBlock<0>, sim::FullBlock<1>>;

// Euler--Maruyama.
inline std::vector<double> simulate_em(const double *theta, std::uint64_t seed,
                                       int A, double total_time, double obs_dt,
                                       const std::array<double, 2> &x0) {
  sim::BrownianNoise noise(LV::n_reactions, seed);
  return sim::solve_full<LV>(LV::em_step, noise, theta, x0, total_time, obs_dt,
                             A);
}

// Strang splitting of the two species, Lamperti ODE-SDE inner steps.
inline std::vector<double>
simulate_stranglt(const double *theta, std::uint64_t seed, int A,
                  double total_time, double obs_dt,
                  const std::array<double, 2> &x0) {
  sim::BrownianNoise noise(LV::n_reactions, seed);
  auto substep = [](double *x, double h, const double *inc, const double *th) {
    sim::substep_halves<LV, sim::OdeSde<sim::AbsorbAtZero>, StrangSchedule>(x, h,
                                                                        inc, th);
  };
  return sim::solve_halves<LV>(substep, noise, theta, x0, total_time, obs_dt,
                               A);
}

// Lie--Trotter splitting of the two species, Lamperti ODE-SDE inner steps.
inline std::vector<double> simulate_ltlt(const double *theta,
                                         std::uint64_t seed, int A,
                                         double total_time, double obs_dt,
                                         const std::array<double, 2> &x0) {
  sim::BrownianNoise noise(LV::n_reactions, seed);
  auto substep = [](double *x, double h, const double *inc, const double *th) {
    sim::substep_full<LV, sim::OdeSde<sim::AbsorbAtZero>, LtOuterSchedule>(x, h,
                                                                       inc, th);
  };
  return sim::solve_full<LV>(substep, noise, theta, x0, total_time, obs_dt, A);
}

// Noise-drift-noise: half diffusion kick, drift flow, half diffusion kick.
inline std::vector<double>
simulate_noise_drift_noise(const double *theta, std::uint64_t seed, int A,
                       double total_time, double obs_dt,
                       const std::array<double, 2> &x0) {
  sim::BrownianNoise noise(LV::n_reactions, seed);
  auto substep = [](double *x, double h, const double *inc, const double *th) {
    sim::noise_drift_noise_step<LV, sim::AbsorbAtZero>(x, h, inc, th);
  };
  return sim::solve_halves<LV>(substep, noise, theta, x0, total_time, obs_dt,
                               A);
}

} // namespace lv_common
