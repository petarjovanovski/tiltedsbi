// Independent numerical checks for the Gaussian ABC proposal kernel.
#include "abc/mvn_kernel.hpp"
#include "reference/mvn_kernel_before_eigen.hpp"

#include <cassert>
#include <iostream>

namespace {
bool close(double a, double b, double tolerance = 1e-12) {
  return std::abs(a - b) <= tolerance;
}

void covariance_and_density() {
  // Mean=(0.5,1). Twice the normalized-weight population covariance is
  // [[1.5,-1],[-1,2]], with determinant 2.
  const std::vector<abc::Particle> cloud = {
      {Eigen::VectorXd{{0.0, 0.0}}, 0.25}, {Eigen::VectorXd{{2.0, 0.0}}, 0.25}, {Eigen::VectorXd{{0.0, 2.0}}, 0.5}};
  const auto covariance = abc::weighted_covariance(cloud, 2);
  const std::vector<double> expected = {1.5, -1.0, -1.0, 2.0};
  for (std::size_t i = 0; i < expected.size(); ++i)
    assert(close(covariance(i / 2, i % 2), expected[i]));

  const auto kernel = abc::MVNKernel::from_particles(cloud, 2);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      double reconstructed = 0.0;
      for (int k = 0; k < 2; ++k)
        reconstructed += kernel.cholesky_factor(i, k) * kernel.cholesky_factor(j, k);
      assert(close(reconstructed, expected[i * 2 + j]));
    }
  }
  const double log_normalizer = -std::log(2.0 * std::acos(-1.0)) - 0.5 * std::log(2.0);
  assert(close(kernel.log_pdf(Eigen::VectorXd{{0.5, 1.0}}, Eigen::VectorXd{{0.5, 1.0}}), log_normalizer));
  // For displacement (1,1), d^T Sigma^-1 d = 2.75.
  assert(close(kernel.log_pdf(Eigen::VectorXd{{1.5, 2.0}}, Eigen::VectorXd{{0.5, 1.0}}), log_normalizer - 1.375));

  const auto scalar = abc::MVNKernel::from_particles({{Eigen::VectorXd{{-1.0}}, 0.5}, {Eigen::VectorXd{{1.0}}, 0.5}}, 1);
  assert(close(scalar.cholesky_factor(0, 0) * scalar.cholesky_factor(0, 0), 2.0));
  assert(close(scalar.log_pdf(Eigen::VectorXd{{0.0}}, Eigen::VectorXd{{0.0}}), -0.5 * std::log(4.0 * std::acos(-1.0))));
}

void factorization_and_jitter() {
  Eigen::MatrixXd matrix(2, 2);
  matrix << 4.0, 2.0, 2.0, 3.0;
  assert(abc::cholesky_inplace(matrix));
  assert(close(matrix(0, 0), 2.0) && matrix(0, 1) == 0.0);
  assert(close(matrix(1, 0), 1.0) && close(matrix(1, 1), std::sqrt(2.0)));
  Eigen::MatrixXd indefinite(2, 2);
  indefinite << 1.0, 2.0, 2.0, 1.0;
  assert(!abc::cholesky_inplace(indefinite));
  Eigen::MatrixXd wrong_size(1, 2);
  assert(!abc::cholesky_inplace(wrong_size));
  Eigen::MatrixXd empty;
  assert(!abc::cholesky_inplace(empty));

  const auto singular = abc::MVNKernel::from_particles({{Eigen::VectorXd{{3.0, 4.0}}, 1.0}}, 2);
  assert(close(singular.cholesky_factor(0, 0), 1e-6) && close(singular.cholesky_factor(1, 1), 1e-6));
  assert(std::isfinite(singular.log_pdf(Eigen::VectorXd{{3.0, 4.0}}, Eigen::VectorXd{{3.0, 4.0}})));
}

void sampling() {
  const auto kernel = abc::MVNKernel::from_particles(
      {{Eigen::VectorXd{{0.0, 0.0}}, 0.25}, {Eigen::VectorXd{{2.0, 0.0}}, 0.25}, {Eigen::VectorXd{{0.0, 2.0}}, 0.5}}, 2);
  const Eigen::VectorXd mean{{3.0, -2.0}};
  std::mt19937_64 first(142), second(142);
  Eigen::VectorXd sample, repeated;
  double sum[2] = {}, product[3] = {};
  constexpr int count = 50000;
  for (int i = 0; i < count; ++i) {
    kernel.mvn_sample(first, mean, sample);
    kernel.mvn_sample(second, mean, repeated);
    assert(sample == repeated);
    const double x = sample[0] - mean[0], y = sample[1] - mean[1];
    sum[0] += x;
    sum[1] += y;
    product[0] += x * x;
    product[1] += x * y;
    product[2] += y * y;
  }
  assert(std::abs(sum[0] / count) < 0.04 && std::abs(sum[1] / count) < 0.04);
  assert(close(product[0] / count, 1.5, 0.08));
  assert(close(product[1] / count, -1.0, 0.08));
  assert(close(product[2] / count, 2.0, 0.08));
}
} // namespace

int main() {
  // Compare the frozen implementation across dimensions and seeded clouds.
  for (int dimension = 1; dimension <= 8; ++dimension) {
    std::mt19937_64 gen(321 + dimension);
    std::normal_distribution<double> normal;
    std::vector<abc::Particle> cloud(100);
    for (auto &particle : cloud) {
      particle.weight = 0.01;
      particle.inferred_parameters.resize(dimension);
      for (auto &value : particle.inferred_parameters) value = normal(gen);
    }
    std::vector<baseline::Particle> old_cloud;
    for (const auto &p : cloud)
      old_cloud.push_back({std::vector<double>(p.inferred_parameters.data(), p.inferred_parameters.data() + dimension), p.weight});
    auto old_cov = baseline::weighted_covariance(old_cloud, dimension);
    auto new_cov = abc::weighted_covariance(cloud, dimension);
    for (std::size_t i = 0; i < old_cov.size(); ++i)
      assert(close(old_cov[i], new_cov(i / dimension, i % dimension), 1e-11));
    auto old_kernel = baseline::MVNKernel::from_particles(old_cloud, dimension);
    auto new_kernel = abc::MVNKernel::from_particles(cloud, dimension);
    std::mt19937_64 old_gen(123), new_gen(123);
    Eigen::VectorXd mean = Eigen::VectorXd::Constant(dimension, 0.5);
    Eigen::VectorXd new_sample;
    std::vector<double> old_mean(dimension, 0.5), old_sample;
    for (int draw = 0; draw < 100; ++draw) {
      old_kernel.mvn_sample(old_gen, old_mean, old_sample);
      new_kernel.mvn_sample(new_gen, mean, new_sample);
      for (int k = 0; k < dimension; ++k)
        assert(close(old_sample[k], new_sample[k], 1e-11));
      assert(close(old_kernel.log_pdf(old_sample, old_mean),
                   new_kernel.log_pdf(new_sample, mean), 1e-11));
    }
    assert(old_gen == new_gen);
  }
  covariance_and_density();
  factorization_and_jitter();
  sampling();
  std::cout << "Gaussian proposal covariance, density, factorization, jitter and sampling passed\n";
}
