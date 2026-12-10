#pragma once

#include "abc/param_config.hpp"
#include "utilities.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace abc {

inline double nan() { return std::numeric_limits<double>::quiet_NaN(); }

// Shared by parameter-proposal weights and calibration diagnostics.
inline double logsumexp(const std::vector<double> &values, double scale = 1.0) {
  double maximum = -std::numeric_limits<double>::infinity();
  for (double value : values)
    maximum = std::max(maximum, scale * value);
  if (!std::isfinite(maximum))
    return maximum;
  double sum = 0.0;
  for (double value : values)
    sum += std::exp(scale * value - maximum);
  return maximum + std::log(sum);
}

inline double choose_h(const std::vector<double> &q, double quantile = 0.5) {
  std::vector<double> finite;
  finite.reserve(q.size());
  for (double x : q) {
    if (std::isfinite(x)) {
      finite.push_back(x);
    }
  }
  return std::sqrt(std::max(util::quantile(finite, quantile), 1e-12));
}

// Convert log weights to normalized weights without exponentiating large
// values.
inline std::vector<double>
normalize_log_weights(const std::vector<double> &log_weights) {
  const double normalizer = logsumexp(log_weights);
  if (!std::isfinite(normalizer))
    throw std::runtime_error("Particle weights have no finite normalizer");
  std::vector<double> weights;
  weights.reserve(log_weights.size());
  for (double weight : log_weights)
    weights.push_back(std::exp(weight - normalizer));
  return weights;
}

inline double particle_ess(const std::vector<Particle> &particles) {
  double squared_weight_sum = 0.0;
  for (const auto &particle : particles)
    squared_weight_sum += particle.weight * particle.weight;
  return 1.0 / squared_weight_sum;
}

struct PosteriorMoments {
  Eigen::VectorXd mean;
  Eigen::VectorXd sd;
};

inline PosteriorMoments
posterior_moments(const std::vector<Particle> &particles) {
  const auto dimension = particles.front().inferred_parameters.size();
  PosteriorMoments moments{Eigen::VectorXd::Zero(dimension),
                           Eigen::VectorXd::Zero(dimension)};
  for (const auto &particle : particles)
    moments.mean += particle.weight * particle.inferred_parameters;
  for (const auto &particle : particles)
    moments.sd.array() +=
        particle.weight *
        (particle.inferred_parameters - moments.mean).array().square();
  moments.sd = moments.sd.array().max(0.0).sqrt();
  return moments;
}

} // namespace abc
