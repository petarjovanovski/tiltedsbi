#pragma once

#include "utilities.hpp"
#include "sim/boundary.hpp"
#include "sim/models/nfkb.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// NF-kB simulators shared by the data, calibration and inference drivers.
// Each returns the 11 observed channels (all states except NIp) at the
// observation times, starting from the default initial counts for theta.
namespace nfkb_common {

using NF = sim::NFkB;

using util::splitmix64;

inline void diffusion_kick(double *x, const double *dW,
                           const double *theta) {
  const auto p = NF::params_from_theta(theta);
  double a[NF::n_reactions];
  NF::propensities(x, p, a);
  double next[NF::dim];
  for (int i = 0; i < NF::dim; ++i) {
    next[i] = x[i];
  }
  for (int j = 0; j < NF::n_reactions; ++j) {
    const double increment = std::sqrt(std::max(0.0, a[j])) * dW[j];
    for (int i = 0; i < NF::dim; ++i) {
      next[i] += static_cast<double>(NF::Nu[j][i]) * increment;
    }
  }
  for (int i = 0; i < NF::dim; ++i) {
    x[i] = sim::Project0::apply_x(next[i]);
  }
}

// The model carries 12 states; the data use the first 11.
inline std::vector<double>
first_eleven_channels(const std::vector<double> &full) {
  const std::size_t length = full.size() / NF::dim;
  std::vector<double> observed(11 * length, 0.0);
  for (int d = 0; d < 11; ++d) {
    for (std::size_t t = 0; t < length; ++t) {
      observed[static_cast<std::size_t>(d) * length + t] =
          full[static_cast<std::size_t>(d) * length + t];
    }
  }
  return observed;
}

// Kick-drift-kick (NDN): half diffusion kick, exact/frozen drift flow, half
// diffusion kick.
inline std::vector<double> simulate_kickdriftkick(const double *theta,
                                                   std::uint64_t seed, int A,
                                                   double total_time,
                                                   double obs_dt) {
  const auto p = NF::params_from_theta(theta);
  const auto x0 = NF::default_x0_counts(p);
  sim::OnlineNoise noise(NF::n_reactions, seed);
  const auto drift_cache =
      NF::make_ndn_drift_cache(theta, obs_dt / static_cast<double>(A));
  auto substep = [&drift_cache](double *x, double, const double *increments,
                                const double *th) {
    diffusion_kick(x, increments, th);
    NF::ndn_drift_operator(x, drift_cache);
    diffusion_kick(x, increments + NF::n_reactions, th);
  };
  const auto full =
      sim::solve_halves<NF>(substep, noise, theta, x0, total_time, obs_dt, A);
  return first_eleven_channels(full);
}

// Euler-Maruyama on the same model and channels.
inline std::vector<double> simulate_em(const double *theta, std::uint64_t seed,
                                       int A, double total_time,
                                       double obs_dt) {
  const auto p = NF::params_from_theta(theta);
  const auto x0 = NF::default_x0_counts(p);
  sim::OnlineNoise noise(NF::n_reactions, seed);
  const auto full =
      sim::solve_full<NF>(NF::em_step, noise, theta, x0, total_time, obs_dt, A);
  return first_eleven_channels(full);
}

inline std::vector<double>
read_full11_observed_csv(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Could not open observed CSV: " + path.string());
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("Observed CSV is empty: " + path.string());
  }
  std::vector<std::string> header;
  {
    std::stringstream row(line);
    std::string value;
    while (std::getline(row, value, ',')) {
      header.push_back(value);
    }
  }
  std::array<int, 11> columns{};
  for (int d = 0; d < 11; ++d) {
    columns[static_cast<std::size_t>(d)] = -1;
    for (std::size_t j = 0; j < header.size(); ++j) {
      if (header[j] == "x" + std::to_string(d) ||
          header[j] == "y" + std::to_string(d)) {
        columns[static_cast<std::size_t>(d)] = static_cast<int>(j);
        break;
      }
    }
    if (columns[static_cast<std::size_t>(d)] < 0) {
      throw std::runtime_error("Observed CSV missing x" + std::to_string(d));
    }
  }
  std::array<std::vector<double>, 11> channels;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    std::stringstream row(line);
    std::vector<std::string> values;
    std::string value;
    while (std::getline(row, value, ',')) {
      values.push_back(value);
    }
    for (int d = 0; d < 11; ++d) {
      const int column = columns[static_cast<std::size_t>(d)];
      if (column >= static_cast<int>(values.size())) {
        throw std::runtime_error("Malformed observed CSV row");
      }
      channels[static_cast<std::size_t>(d)].push_back(
          std::stod(values[static_cast<std::size_t>(column)]));
    }
  }
  const std::size_t length = channels[0].size();
  std::vector<double> observed(11 * length, 0.0);
  for (int d = 0; d < 11; ++d) {
    if (channels[static_cast<std::size_t>(d)].size() != length) {
      throw std::runtime_error("Observed CSV channel length mismatch");
    }
    for (std::size_t t = 0; t < length; ++t) {
      observed[static_cast<std::size_t>(d) * length + t] =
          channels[static_cast<std::size_t>(d)][t];
    }
  }
  return observed;
}

} // namespace nfkb_common
