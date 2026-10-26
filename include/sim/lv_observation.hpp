#pragma once

#include "utilities.hpp"

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace sim {

inline std::vector<double>
observe_lv_full(const std::vector<double> &trajectory, double sigma_obs,
                std::uint64_t seed) {
  if (sigma_obs < 0.0) {
    throw std::runtime_error("sigma_obs must be >= 0");
  }
  if (sigma_obs == 0.0) {
    return trajectory;
  }
  if ((trajectory.size() % 2) != 0) {
    throw std::runtime_error("LV trajectory must contain two equally sized states");
  }

  const std::size_t length = trajectory.size() / 2;
  std::vector<double> observed(trajectory.size());
  std::mt19937_64 gen(
      util::splitmix64(seed ^ 0xBC1D2A64ULL));
  std::normal_distribution<double> normal(0.0, sigma_obs);
  for (std::size_t t = 0; t < length; ++t) {
    observed[t] = trajectory[t] + normal(gen);
    observed[length + t] = trajectory[length + t] + normal(gen);
  }
  return observed;
}

} // namespace sim
