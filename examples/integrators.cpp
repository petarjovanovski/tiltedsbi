// Four model setups and explicit LV splitting schedules. No training required.
#include "sim/models/lotka_volterra.hpp"
#include "sim/models/repressilator.hpp"
#include "sim/models/nfkb.hpp"
#include "sim/hh_solver.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"
#include "lotka_volterra/inference/lv_common.hpp"
#include "repressilator/inference/rep_common.hpp"
#include "nfkb/inference/nfkb_common.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  using LV = sim::LotkaVolterra;
  const std::array<double, 2> initial_state = {100.0, 100.0};
  const double theta[] = {0.5, 0.0025, 0.3};
  const double total_time = 2.0;
  const double observation_interval = 1.0;
  const int substeps = 10;
  const std::uint64_t seed = 42;

  // Each block lists the coordinates updated while the others are frozen.
  // The first and last blocks use separate Brownian half increments.
  using Strang = sim::Schedule<sim::HalfBlock<0>, sim::FullBlock<1>, sim::HalfBlock<0>>;
  sim::BrownianNoise splitting_noise(LV::n_reactions, seed);
  auto strang_step = [](double *x, double h, const double *increments, const double *parameters) {
    sim::substep_halves<LV, sim::OdeSde<sim::AbsorbAtZero>, Strang>(x, h, increments, parameters);
  };
  const auto splitting_path = sim::solve_halves<LV>(strang_step, splitting_noise, theta,
      initial_state, total_time, observation_interval, substeps);
  assert(splitting_path == lv_common::simulate_stranglt(
      theta, seed, substeps, total_time, observation_interval, initial_state));

  // Euler--Maruyama uses a full Brownian increment per step.
  sim::BrownianNoise em_noise(LV::n_reactions, seed);
  const auto em_path = sim::solve_full<LV>(LV::em_step, em_noise, theta,
      initial_state, total_time, observation_interval, substeps);
  assert(em_path == lv_common::simulate_em(
      theta, seed, substeps, total_time, observation_interval, initial_state));

  // Repressilator: protein half block, mRNA full block, protein half block.
  // The named simulator uses Schedule<HalfBlock<1,3,5>, FullBlock<0,2,4>, HalfBlock<1,3,5>>.
  const double rep_theta[] = {1.0, 1000.0, 20.0, 2.0, 5.0, 1.0};
  const std::array<double, 6> rep_initial = {0, 40, 0, 20, 0, 60};
  const auto rep_path = rep_common::simulate_split(rep_theta, seed, 10, 1.0, 0.2, rep_initial);

  // NF-kB: joint diffusion half step, exact coordinate drift sweeps, diffusion half step.
  // set_omega configures this thread, as in the paper drivers.
  sim::NFkB::set_omega(10000.0);
  const double nfkb_theta[] = {0.08, 0.074, 2.2e-5, 1.8e-3, 1.0};
  const auto nfkb_path = nfkb_common::simulate_noise_drift_noise(nfkb_theta, seed, 40, 5.0, 5.0);

  // HH: the splitting integrates voltage and the stochastic gating coordinates.
  sim::HodgkinHuxley::set_noise_levels(200, 200, 200);
  const double hh_theta[] = {50.0, 5.0, 0.3};
  const std::array<double, 4> hh_initial = {-65.0, 0.05, 0.6, 0.32};
  const auto hh_path = sim::simulate_hh_ls_path(hh_theta, hh_initial, 5.0, 0.01, seed).trajectory;

  for (const auto &path : {splitting_path, em_path, rep_path, nfkb_path, hh_path}) {
    assert(!path.empty());
    for (double value : path) assert(std::isfinite(value));
  }
  std::cout << "Four model paths are finite. Explicit LV integrators match the inference helpers exactly.\n";
}
