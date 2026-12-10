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
  std::vector<double> times; // size number_of_timepoints
  // size 4 * number_of_timepoints, component-major
  std::vector<double> trajectory;
};

inline std::vector<double> hh_time_grid(double total_time, double step_size,
                                        double time_tolerance = 1e-12) {
  if (!(total_time > 0.0)) {
    throw std::runtime_error("hh_time_grid: total_time must be > 0");
  }
  if (!(step_size > 0.0)) {
    throw std::runtime_error("hh_time_grid: step_size must be > 0");
  }

  const int number_of_full_steps =
      static_cast<int>(std::floor((total_time + time_tolerance) / step_size));
  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(number_of_full_steps + 2));
  times.push_back(0.0);

  for (int step_index = 1; step_index <= number_of_full_steps; ++step_index) {
    const double time = static_cast<double>(step_index) * step_size;
    if (time <= total_time + time_tolerance) {
      times.push_back((time > total_time) ? total_time : time);
    }
  }

  if (total_time - times.back() > time_tolerance) {
    times.push_back(total_time);
  } else {
    times.back() = total_time;
  }

  return times;
}

template <typename StepFunction>
inline HHPath simulate_hh_path_on_grid(
    StepFunction step, const double *parameters,
    const std::array<double, HodgkinHuxley::dim> &initial_state,
    const std::vector<double> &time_grid, std::uint64_t seed) {
  using HH = HodgkinHuxley;
  if (time_grid.size() < 2) {
    throw std::runtime_error("simulate_hh_path_on_grid: need at least 2 times");
  }

  const std::size_t number_of_timepoints = time_grid.size();
  HHPath path;
  path.times = time_grid;
  path.trajectory.assign(HH::dim * number_of_timepoints, 0.0);

  double state[HH::dim];
  for (int coordinate = 0; coordinate < HH::dim; ++coordinate) {
    state[coordinate] = initial_state[coordinate];
    path.trajectory[static_cast<std::size_t>(coordinate) *
                        number_of_timepoints +
                    0] = state[coordinate];
  }

  sim::BrownianNoise noise(HH::n_reactions, seed);
  double brownian_increments[HH::n_reactions];
  for (std::size_t time_index = 0; time_index + 1 < number_of_timepoints;
       ++time_index) {
    const double step_size =
        path.times[time_index + 1] - path.times[time_index];
    if (!(step_size > 0.0)) {
      throw std::runtime_error(
          "simulate_hh_path_on_grid: non-increasing time grid");
    }
    noise.set_step_size(step_size);
    noise.next_full(brownian_increments);
    step(state, step_size, brownian_increments, parameters);
    for (int coordinate = 0; coordinate < HH::dim; ++coordinate) {
      path.trajectory[static_cast<std::size_t>(coordinate) *
                          number_of_timepoints +
                      (time_index + 1)] = state[coordinate];
    }
  }

  return path;
}

inline HHPath
simulate_hh_em_path(const double *parameters,
                    const std::array<double, HodgkinHuxley::dim> &initial_state,
                    double total_time, double step_size, std::uint64_t seed) {
  const auto time_grid = hh_time_grid(total_time, step_size);
  return simulate_hh_path_on_grid(HodgkinHuxley::em_step, parameters,
                                  initial_state, time_grid, seed);
}

inline HHPath
simulate_hh_ls_path(const double *parameters,
                    const std::array<double, HodgkinHuxley::dim> &initial_state,
                    double total_time, double step_size, std::uint64_t seed) {
  const auto time_grid = hh_time_grid(total_time, step_size);
  auto strang_step = [](double *state, double step_size,
                        const double *brownian_increments,
                        const double *parameters) {
    HodgkinHuxley::casr_strang_step(state, step_size, brownian_increments,
                                    parameters);
  };
  return simulate_hh_path_on_grid(strang_step, parameters, initial_state,
                                  time_grid, seed);
}

inline HHPath
simulate_hh_lt_path(const double *parameters,
                    const std::array<double, HodgkinHuxley::dim> &initial_state,
                    double total_time, double step_size, std::uint64_t seed) {
  const auto time_grid = hh_time_grid(total_time, step_size);
  auto lie_trotter_step = [](double *state, double step_size,
                             const double *brownian_increments,
                             const double *parameters) {
    HodgkinHuxley::casr_lt_step(state, step_size, brownian_increments,
                                parameters);
  };
  return simulate_hh_path_on_grid(lie_trotter_step, parameters, initial_state,
                                  time_grid, seed);
}

inline HHPath simulate_hh_milstein_path(
    const double *parameters,
    const std::array<double, HodgkinHuxley::dim> &initial_state,
    double total_time, double step_size, std::uint64_t seed) {
  const auto time_grid = hh_time_grid(total_time, step_size);
  return simulate_hh_path_on_grid(HodgkinHuxley::milstein_step, parameters,
                                  initial_state, time_grid, seed);
}

} // namespace sim
