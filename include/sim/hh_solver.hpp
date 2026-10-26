#pragma once
#include "sim/models/hodgkin_huxley.hpp"
#include "sim/noise.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sim {

struct HHPath {
  std::vector<double> t;    // size L
  std::vector<double> traj; // size 4 * L, component-major
};

inline std::vector<double> hh_time_grid(double total_time, double h,
                                        double tol = 1e-12) {
  if (!(total_time > 0.0)) {
    throw std::runtime_error("hh_time_grid: total_time must be > 0");
  }
  if (!(h > 0.0)) {
    throw std::runtime_error("hh_time_grid: h must be > 0");
  }

  const int n_full = static_cast<int>(std::floor((total_time + tol) / h));
  std::vector<double> t;
  t.reserve(static_cast<std::size_t>(n_full + 2));
  t.push_back(0.0);

  for (int k = 1; k <= n_full; ++k) {
    const double tk = static_cast<double>(k) * h;
    if (tk <= total_time + tol) {
      t.push_back((tk > total_time) ? total_time : tk);
    }
  }

  if (total_time - t.back() > tol) {
    t.push_back(total_time);
  } else {
    t.back() = total_time;
  }

  return t;
}

template <typename StepFn>
inline HHPath
simulate_hh_path_on_grid(StepFn step_fn, const double *theta,
                         const std::array<double, HodgkinHuxley::dim> &x0,
                         const std::vector<double> &t_grid,
                         std::uint64_t seed) {
  using HH = HodgkinHuxley;
  if (t_grid.size() < 2) {
    throw std::runtime_error("simulate_hh_path_on_grid: need at least 2 times");
  }

  const std::size_t L = t_grid.size();
  HHPath out;
  out.t = t_grid;
  out.traj.assign(HH::dim * L, 0.0);

  double x[HH::dim];
  for (int d = 0; d < HH::dim; ++d) {
    x[d] = x0[d];
    out.traj[static_cast<std::size_t>(d) * L + 0] = x[d];
  }

  sim::OnlineNoise noise(HH::n_reactions, seed);
  double dW[HH::n_reactions];
  for (std::size_t i = 0; i + 1 < L; ++i) {
    const double dt = out.t[i + 1] - out.t[i];
    if (!(dt > 0.0)) {
      throw std::runtime_error(
          "simulate_hh_path_on_grid: non-increasing time grid");
    }
    noise.set_h(dt);
    noise.next_full(dW);
    step_fn(x, dt, dW, theta);
    for (int d = 0; d < HH::dim; ++d) {
      out.traj[static_cast<std::size_t>(d) * L + (i + 1)] = x[d];
    }
  }

  return out;
}

inline HHPath
simulate_hh_em_path(const double *theta,
                    const std::array<double, HodgkinHuxley::dim> &x0,
                    double total_time, double h, std::uint64_t seed) {
  const auto grid = hh_time_grid(total_time, h);
  return simulate_hh_path_on_grid(HodgkinHuxley::em_step, theta, x0, grid,
                                  seed);
}

inline HHPath
simulate_hh_ls_path(const double *theta,
                    const std::array<double, HodgkinHuxley::dim> &x0,
                    double total_time, double h, std::uint64_t seed) {
  const auto grid = hh_time_grid(total_time, h);
  auto ls_step = [](double *x, double dt, const double *dW, const double *th) {
    HodgkinHuxley::casr_strang_step(x, dt, dW, th);
  };
  return simulate_hh_path_on_grid(ls_step, theta, x0, grid, seed);
}

inline HHPath
simulate_hh_lt_path(const double *theta,
                    const std::array<double, HodgkinHuxley::dim> &x0,
                    double total_time, double h, std::uint64_t seed) {
  const auto grid = hh_time_grid(total_time, h);
  auto lt_step = [](double *x, double dt, const double *dW, const double *th) {
    HodgkinHuxley::casr_lt_step(x, dt, dW, th);
  };
  return simulate_hh_path_on_grid(lt_step, theta, x0, grid, seed);
}

inline HHPath
simulate_hh_milstein_path(const double *theta,
                          const std::array<double, HodgkinHuxley::dim> &x0,
                          double total_time, double h, std::uint64_t seed) {
  const auto grid = hh_time_grid(total_time, h);
  return simulate_hh_path_on_grid(HodgkinHuxley::milstein_step, theta, x0, grid,
                                  seed);
}

} // namespace sim
