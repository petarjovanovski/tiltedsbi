#pragma once

#include "abc/mvn_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace abc {

inline std::vector<Particle> load_weighted_particle_cloud_csv(
    const std::string &path, const std::vector<std::string> &parameter_columns,
    const std::string &weight_column = "weight") {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open initial particle cloud: " + path);
  }

  auto split_line = [](const std::string &line) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ',')) {
      if (!field.empty() && field.back() == '\r') {
        field.pop_back();
      }
      fields.push_back(field);
    }
    return fields;
  };

  std::string line;
  if (!std::getline(f, line)) {
    throw std::runtime_error("Initial particle cloud is empty: " + path);
  }
  const auto header = split_line(line);
  auto column_index = [&](const std::string &name) {
    const auto it = std::find(header.begin(), header.end(), name);
    if (it == header.end()) {
      throw std::runtime_error("Initial particle cloud missing column '" +
                               name + "': " + path);
    }
    return static_cast<std::size_t>(std::distance(header.begin(), it));
  };

  std::vector<std::size_t> theta_columns;
  theta_columns.reserve(parameter_columns.size());
  for (const auto &name : parameter_columns) {
    theta_columns.push_back(column_index(name));
  }
  const std::size_t weight_index = column_index(weight_column);

  std::vector<Particle> particles;
  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    const auto fields = split_line(line);
    Particle particle;
    particle.theta.reserve(theta_columns.size());
    for (const std::size_t index : theta_columns) {
      if (index >= fields.size()) {
        throw std::runtime_error("Malformed initial particle row: " + line);
      }
      particle.theta.push_back(std::stod(fields[index]));
    }
    if (weight_index >= fields.size()) {
      throw std::runtime_error("Malformed initial particle row: " + line);
    }
    particle.weight = std::stod(fields[weight_index]);
    particles.push_back(std::move(particle));
  }
  if (particles.empty()) {
    throw std::runtime_error("Initial particle cloud has no data rows: " + path);
  }
  return particles;
}

// Informed round-0 proposal: with probability prior_mix draw from the prior,
// otherwise from a Gaussian mixture over (at most max_centers systematically
// resampled) particles of an earlier run, fitted in the logit coordinates of
// the prior box.
class LogitParticleCloudProposal {
public:
  LogitParticleCloudProposal(const ParamConfig &config,
                             std::vector<Particle> source_particles,
                             double prior_mix = 0.05,
                             std::size_t max_centers = 2000)
      : config_(config), prior_mix_(prior_mix) {
    const std::size_t dimension = config_.random_idx.size();
    if (dimension == 0 || config_.prior.size() != dimension) {
      throw std::runtime_error(
          "Logit particle proposal requires matching non-empty priors.");
    }
    if (source_particles.empty() || max_centers == 0) {
      throw std::runtime_error(
          "Logit particle proposal requires particles and max_centers > 0.");
    }
    if (!(prior_mix_ >= 0.0 && prior_mix_ <= 1.0)) {
      throw std::runtime_error(
          "Particle proposal prior mixture must be in [0, 1].");
    }

    double weight_sum = 0.0;
    for (const auto &particle : source_particles) {
      if (particle.theta.size() != dimension ||
          !config_.in_support(particle.theta) ||
          !(particle.weight >= 0.0) || !std::isfinite(particle.weight)) {
        throw std::runtime_error(
            "Invalid particle in initial particle-cloud proposal.");
      }
      weight_sum += particle.weight;
    }
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
      throw std::runtime_error(
          "Initial particle-cloud weights must have a finite positive sum.");
    }

    std::vector<Particle> transformed;
    transformed.reserve(source_particles.size());
    for (auto &particle : source_particles) {
      particle.weight /= weight_sum;
      transformed.push_back(Particle{to_logit(particle.theta), particle.weight});
    }
    kernel_ = std::make_unique<MVNKernel>(
        MVNKernel::from_particles(transformed, static_cast<int>(dimension)));

    const std::size_t center_count =
        std::min(max_centers, transformed.size());
    centers_.reserve(center_count);
    std::size_t source_index = 0;
    double cumulative = transformed[0].weight;
    for (std::size_t m = 0; m < center_count; ++m) {
      const double target =
          (static_cast<double>(m) + 0.5) / static_cast<double>(center_count);
      while (source_index + 1 < transformed.size() && cumulative < target) {
        ++source_index;
        cumulative += transformed[source_index].weight;
      }
      centers_.push_back(transformed[source_index].theta);
    }
  }

  void sample(std::mt19937_64 &gen, std::vector<double> &theta) const {
    std::bernoulli_distribution use_prior(prior_mix_);
    if (prior_mix_ > 0.0 && use_prior(gen)) {
      theta.assign(config_.random_idx.size(), 0.0);
      config_.sample_random(gen, theta);
      return;
    }

    std::uniform_int_distribution<std::size_t> choose_center(
        0, centers_.size() - 1);
    std::vector<double> z;
    kernel_->mvn_sample(gen, centers_[choose_center(gen)], z);
    theta = from_logit(z);
  }

  double log_pdf(const std::vector<double> &theta) const {
    if (!config_.in_support(theta)) {
      return -std::numeric_limits<double>::infinity();
    }

    std::vector<double> mixture_terms;
    mixture_terms.reserve(2);
    if (prior_mix_ > 0.0) {
      mixture_terms.push_back(std::log(prior_mix_) + config_.log_prior(theta));
    }

    if (prior_mix_ < 1.0 && strictly_inside(theta)) {
      const auto z = to_logit(theta);
      std::vector<double> cloud_terms;
      cloud_terms.reserve(centers_.size());
      const double log_center_weight =
          -std::log(static_cast<double>(centers_.size()));
      for (const auto &center : centers_) {
        cloud_terms.push_back(log_center_weight + kernel_->log_pdf(z, center));
      }
      mixture_terms.push_back(std::log1p(-prior_mix_) +
                              logsumexp(cloud_terms) + logit_jacobian(theta));
    }
    return logsumexp(mixture_terms);
  }

  std::size_t center_count() const { return centers_.size(); }
  double prior_mix() const { return prior_mix_; }

private:
  static double logsumexp(const std::vector<double> &values) {
    const double maximum =
        *std::max_element(values.begin(), values.end());
    if (!std::isfinite(maximum)) {
      return maximum;
    }
    double sum = 0.0;
    for (const double value : values) {
      sum += std::exp(value - maximum);
    }
    return maximum + std::log(sum);
  }

  bool strictly_inside(const std::vector<double> &theta) const {
    for (std::size_t k = 0; k < theta.size(); ++k) {
      if (!(theta[k] > config_.prior[k].lo &&
            theta[k] < config_.prior[k].hi)) {
        return false;
      }
    }
    return true;
  }

  std::vector<double> to_logit(const std::vector<double> &theta) const {
    constexpr double edge = 1e-12;
    std::vector<double> z(theta.size(), 0.0);
    for (std::size_t k = 0; k < theta.size(); ++k) {
      const auto &prior = config_.prior[k];
      double u = (theta[k] - prior.lo) / (prior.hi - prior.lo);
      u = std::max(edge, std::min(1.0 - edge, u));
      z[k] = std::log(u) - std::log1p(-u);
    }
    return z;
  }

  std::vector<double> from_logit(const std::vector<double> &z) const {
    std::vector<double> theta(z.size(), 0.0);
    for (std::size_t k = 0; k < z.size(); ++k) {
      const auto &prior = config_.prior[k];
      const double exp_value = std::exp(-std::abs(z[k]));
      const double u = z[k] >= 0.0 ? 1.0 / (1.0 + exp_value)
                                   : exp_value / (1.0 + exp_value);
      theta[k] = prior.lo + (prior.hi - prior.lo) * u;
      theta[k] = std::max(std::nextafter(prior.lo, prior.hi),
                          std::min(std::nextafter(prior.hi, prior.lo), theta[k]));
    }
    return theta;
  }

  double logit_jacobian(const std::vector<double> &theta) const {
    double value = 0.0;
    for (std::size_t k = 0; k < theta.size(); ++k) {
      const auto &prior = config_.prior[k];
      value += std::log(prior.hi - prior.lo) -
               std::log(theta[k] - prior.lo) -
               std::log(prior.hi - theta[k]);
    }
    return value;
  }

  ParamConfig config_;
  double prior_mix_ = 0.05;
  std::vector<std::vector<double>> centers_;
  std::unique_ptr<MVNKernel> kernel_;
};

} // namespace abc
