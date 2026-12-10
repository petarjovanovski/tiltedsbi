#pragma once
#include "abc/param_config.hpp"
#include "abc/statistics.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace abc {

// weighted covariance.
inline Eigen::MatrixXd
weighted_covariance(const std::vector<Particle> &particles, int dimension) {
  if (dimension <= 0) {
    throw std::runtime_error("weighted_covariance: dimension must be > 0");
  }
  if (particles.empty()) {
    throw std::runtime_error(
        "weighted_covariance: particles must be non-empty");
  }

  Eigen::VectorXd mean = Eigen::VectorXd::Zero(dimension);
  for (const auto &particle : particles)
    mean += particle.weight * particle.inferred_parameters;

  Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(dimension, dimension);
  for (const auto &particle : particles) {
    const Eigen::VectorXd difference = particle.inferred_parameters - mean;
    covariance += particle.weight * difference * difference.transpose();
  }
  covariance *= 2.0;
  return covariance;
}

// Replace a positive-definite square matrix with its lower Cholesky factor.
inline bool cholesky_inplace(Eigen::MatrixXd &matrix) {
  if (matrix.rows() == 0 || matrix.rows() != matrix.cols())
    return false;
  Eigen::LLT<Eigen::MatrixXd> factor(matrix);
  if (factor.info() != Eigen::Success)
    return false;
  matrix = factor.matrixL();
  return true;
}

struct MVNKernel {
  Eigen::MatrixXd cholesky_factor; // dimension x dimension lower-triangular
  int dimension = 0;
  double log_norm_const =
      0.0; // -0.5*dimension*log(2pi) - sum(log(diag(cholesky_factor)))

  MVNKernel(Eigen::MatrixXd cholesky_factor_, int dimension_)
      : cholesky_factor(std::move(cholesky_factor_)), dimension(dimension_) {
    double log_diagonal_sum = 0.0;
    for (int i = 0; i < dimension; ++i) {
      log_diagonal_sum += std::log(cholesky_factor(i, i));
    }
    constexpr double PI = 3.14159265358979323846;
    log_norm_const = -0.5 * dimension * std::log(2.0 * PI) - log_diagonal_sum;
  }

  static MVNKernel from_particles(const std::vector<Particle> &particles,
                                  int dimension) {
    const Eigen::MatrixXd covariance =
        weighted_covariance(particles, dimension);
    Eigen::MatrixXd cholesky_factor = covariance;
    bool success = cholesky_inplace(cholesky_factor);
    if (!success) {
      // Retry from the original covariance with each diagonal jitter.
      for (double jitter : {1e-12, 1e-10, 1e-8, 1e-6}) {
        cholesky_factor = covariance;
        cholesky_factor.diagonal().array() += jitter;
        success = cholesky_inplace(cholesky_factor);
        if (success)
          break;
      }
      if (!success)
        throw std::runtime_error("MVNKernel: covariance not positive-definite "
                                 "after jitter retries");
    }
    return MVNKernel(std::move(cholesky_factor), dimension);
  }

  double log_pdf(const Eigen::VectorXd &x, const Eigen::VectorXd &mean) const {
    if (static_cast<int>(x.size()) != dimension ||
        static_cast<int>(mean.size()) != dimension) {
      throw std::runtime_error("MVNKernel::log_pdf: dimension mismatch");
    }
    const Eigen::VectorXd difference = x - mean;
    const Eigen::VectorXd y =
        cholesky_factor.triangularView<Eigen::Lower>().solve(difference);
    const double squared_distance = y.squaredNorm();
    return log_norm_const - 0.5 * squared_distance;
  }

  // sampling using cholesky
  inline void mvn_sample(std::mt19937_64 &gen, const Eigen::VectorXd &mean,
                         Eigen::VectorXd &out) const {
    if (static_cast<int>(mean.size()) != dimension) {
      throw std::runtime_error("MVNKernel::mvn_sample: dimension mismatch");
    }
    std::normal_distribution<double> norm(0.0, 1.0);
    Eigen::VectorXd standard_normal(dimension);
    for (int i = 0; i < dimension; ++i) {
      standard_normal[i] = norm(gen);
    }

    out = mean + cholesky_factor * standard_normal;
  }
};

// Fixed Gaussian mixture for one SMC round. Prior support is checked by the
// sampler.
struct GaussianMixtureProposal {
  std::vector<Particle> particles;
  MVNKernel kernel;
  std::vector<double> cumulative_weights;

  explicit GaussianMixtureProposal(const std::vector<Particle> &population)
      : particles(population),
        kernel(MVNKernel::from_particles(
            population, population.front().inferred_parameters.size())) {
    double total = 0.0;
    for (const auto &particle : particles) {
      total += particle.weight;
      cumulative_weights.push_back(total);
    }
    for (double &weight : cumulative_weights)
      weight /= total;
    cumulative_weights.back() = 1.0;
  }

  void sample(std::mt19937_64 &generator, Eigen::VectorXd &parameters) const {
    const double draw = std::generate_canonical<double, 53>(generator);
    const auto parent = std::upper_bound(cumulative_weights.begin(),
                                         cumulative_weights.end(), draw) -
                        cumulative_weights.begin();
    kernel.mvn_sample(generator, particles[parent].inferred_parameters,
                      parameters);
  }

  double log_density(const Eigen::VectorXd &parameters) const {
    std::vector<double> terms;
    terms.reserve(particles.size());
    for (const auto &particle : particles)
      terms.push_back(std::log(particle.weight) +
                      kernel.log_pdf(parameters, particle.inferred_parameters));
    return logsumexp(terms);
  }
};

} // namespace abc
