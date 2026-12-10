#pragma once
#include "utilities.hpp"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sim {

namespace detail {

template <typename Model, typename = void>
struct HasSetTime : std::false_type {};

template <typename Model>
struct HasSetTime<Model, std::void_t<decltype(Model::set_time(0.0))>>
    : std::true_type {};

template <typename Model> inline void maybe_set_time(double time) {
  if constexpr (HasSetTime<Model>::value) {
    Model::set_time(time);
  }
}

} // namespace detail

template <typename Model, typename StepFunction, typename Noise,
          int increments_per_channel>
inline std::vector<double>
solve(StepFunction step, Noise &noise, const double *parameters,
      const std::array<double, Model::dim> &initial_state,
      const double total_time, const double observation_interval,
      const int steps_per_observation_interval) {
  static_assert(Model::dim > 0, "Model::dim must be > 0");
  if (steps_per_observation_interval <= 0)
    throw std::runtime_error("steps_per_observation_interval must be > 0");

  constexpr int number_of_components = Model::dim;
  constexpr int number_of_noise_channels = Model::n_reactions;

  const int number_of_observation_intervals =
      util::compute_n_intervals(total_time, observation_interval);
  const size_t number_of_timepoints =
      (size_t)(number_of_observation_intervals + 1);
  const double step_size =
      observation_interval / double(steps_per_observation_interval);
  noise.set_step_size(step_size);

  double state[number_of_components];
  std::vector<double> trajectory(number_of_timepoints *
                                 (size_t)number_of_components);
  for (int component = 0; component < number_of_components; ++component) {
    state[component] = initial_state[component];
    trajectory[component * number_of_timepoints] = initial_state[component];
  }

  double brownian_increments[increments_per_channel * number_of_noise_channels];
  double time = 0.0;
  detail::maybe_set_time<Model>(0.0);

  for (int observation_index = 0;
       observation_index < number_of_observation_intervals;
       ++observation_index) {
    for (int step_index = 0; step_index < steps_per_observation_interval;
         ++step_index) {
      if constexpr (increments_per_channel == 1)
        noise.next_full(brownian_increments);
      else
        noise.next_halves(brownian_increments);

      detail::maybe_set_time<Model>(time);
      step(state, step_size, brownian_increments, parameters);
      time += step_size;
    }
    for (int component = 0; component < number_of_components; ++component)
      trajectory[(size_t)component * number_of_timepoints +
                 (size_t)(observation_index + 1)] = state[component];
  }

  return trajectory;
}

template <typename Model, typename StepFunction, typename Noise>
inline std::vector<double>
solve_full(StepFunction step, Noise &noise, const double *parameters,
           const std::array<double, Model::dim> &initial_state,
           const double total_time, const double observation_interval,
           const int steps_per_observation_interval) {
  return solve<Model, StepFunction, Noise, 1>(
      step, noise, parameters, initial_state, total_time, observation_interval,
      steps_per_observation_interval);
}

template <typename Model, typename StepFunction, typename Noise>
inline std::vector<double>
solve_halves(StepFunction step, Noise &noise, const double *parameters,
             const std::array<double, Model::dim> &initial_state,
             const double total_time, const double observation_interval,
             const int steps_per_observation_interval) {
  return solve<Model, StepFunction, Noise, 2>(
      step, noise, parameters, initial_state, total_time, observation_interval,
      steps_per_observation_interval);
}

} // namespace sim
