#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace sim {

// Component-major input and output. Draw noise in time-then-component order.
// Seed selection belongs to the caller, independently of simulator noise.
inline std::vector<double>
observe_trajectory(const std::vector<double> &trajectory,
                   int number_of_components,
                   const std::vector<int> &observed_components,
                   double measurement_sd, std::uint64_t seed) {
  if (number_of_components <= 0 ||
      trajectory.size() % number_of_components != 0)
    throw std::runtime_error("Observation trajectory dimensions mismatch");
  if (!std::isfinite(measurement_sd) || measurement_sd < 0.0)
    throw std::runtime_error("Measurement SD must be finite and nonnegative");
  for (int component : observed_components)
    if (component < 0 || component >= number_of_components)
      throw std::runtime_error("Observed component index out of range");

  // Allocate observation vector and set up random number generator.
  const auto number_of_timepoints = trajectory.size() / number_of_components;
  std::vector<double> observations(observed_components.size() *
                                   number_of_timepoints);
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> normal(0.0, 1.0);

  for (std::size_t time = 0; time < number_of_timepoints; ++time) {
    // Iterate over observed components and add noise if requested.
    for (std::size_t component = 0; component < observed_components.size();
         ++component) {
      double value =
          trajectory[observed_components[component] * number_of_timepoints +
                     time];
      if (measurement_sd > 0.0)
        value += measurement_sd * normal(generator);
      observations[component * number_of_timepoints + time] = value;
    }
  }
  return observations;
}

} // namespace sim
