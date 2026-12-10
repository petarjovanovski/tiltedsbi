#pragma once

#include "abc/mvn_kernel.hpp"
#include <Eigen/Dense>
#include <stdexcept>
#include <vector>

namespace abc {

struct SummaryWhitening {
  Eigen::VectorXd mean;
  Eigen::MatrixXd cholesky_factor;
};

// Each row is one summary. Use sample covariance (N-1), not proposal
// covariance.
inline SummaryWhitening fit_summary_whitening(const Eigen::MatrixXd &summaries,
                                              double ridge = 0.0,
                                              bool diagonal = false) {
  // summaries holds the summary statistics of the prior predictive simulations.
  if (summaries.rows() < 2 || summaries.cols() == 0)
    throw std::runtime_error("Whitening requires at least two summaries");

  // Eigen allows for simple matrix operations.
  SummaryWhitening whitening;

  // Mean and covariance.
  whitening.mean = summaries.colwise().mean();
  const Eigen::MatrixXd centered =
      summaries.rowwise() - whitening.mean.transpose();
  Eigen::MatrixXd covariance =
      centered.transpose() * centered / (summaries.rows() - 1);

  // Diagonal whitening.
  if (diagonal)
    covariance = covariance.diagonal().asDiagonal().toDenseMatrix().eval();

  // Add ridge to the diagonal to ensure positive definiteness.
  covariance.diagonal().array() += ridge;

  // Compute the Cholesky factor of the covariance matrix.
  if (!cholesky_inplace(covariance))
    throw std::runtime_error("Whitening covariance is not positive definite");
  whitening.cholesky_factor = std::move(covariance);
  return whitening;
}

// Whiten a batch of summary statistics. This is useful when we use
// ABC-SMC with P > 1.
inline Eigen::MatrixXd whiten_rows(const Eigen::MatrixXd &summaries,
                                   const Eigen::VectorXd &mean,
                                   const Eigen::MatrixXd &cholesky_factor) {
  const Eigen::MatrixXd centered = summaries.rowwise() - mean.transpose();
  return cholesky_factor.triangularView<Eigen::Lower>()
      .solve(centered.transpose())
      .transpose();
}

// Whiten a single summary statistic. This is useful when we use ABC-SMC with P
// = 1.
inline Eigen::VectorXd whiten_one(const Eigen::VectorXd &summary,
                                  const Eigen::VectorXd &mean,
                                  const Eigen::MatrixXd &cholesky_factor) {
  return cholesky_factor.triangularView<Eigen::Lower>().solve(summary - mean);
}

// Euclidean distance in summary space, squared. This is the default distance.
inline std::vector<double> euclidean_q_rows(const Eigen::MatrixXd &summaries,
                                            const Eigen::VectorXd &observed) {
  const Eigen::VectorXd distances =
      (summaries.rowwise() - observed.transpose()).rowwise().squaredNorm();
  return {distances.data(), distances.data() + distances.size()};
}

} // namespace abc
