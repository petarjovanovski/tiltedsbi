#pragma once
#include "abc/neural_summary.hpp"
#include "abc/statistics.hpp"
#include "abc/summary_whitening.hpp"
#include <numeric>

namespace abc {

struct CalibrationParameter {
  Eigen::VectorXd theta;
  std::vector<double> q;
};

struct ParameterTiltStats {
  double ess = nan();
  double ess_ratio = nan();
  double renyi2 = nan();
  double free_energy = nan();
  double max_rho = nan();
};

struct CalibrationTiltSummary {
  double tau_squared = nan();
  double q10_ess = nan();
  double median_ess = nan();
  double median_free_energy = nan();
  double median_max_rho = nan();
};

// Tilted simulation weights rho_j ∝ exp(-q_j / (2 tau^2)), with tau2 = tau^2, and
// logZ = log((1/P) sum_j exp(-q_j / (2 tau^2))).
struct TiltedWeights {
  std::vector<double> rho;
  double logZ = nan();
  double rho_sq = nan();
  double min_q = nan();
  double max_rho = nan();
};

inline TiltedWeights compute_tilted_weights(const std::vector<double> &q,
                                                  double tau2) {
  TiltedWeights out;
  const std::size_t P = q.size();
  out.rho.assign(P, 0.0);
  if (P == 0 || !(tau2 > 0.0)) {
    return out;
  }

  out.min_q = *std::min_element(q.begin(), q.end());
  const double inv_2tau = 0.5 / tau2;
  double sum_raw = 0.0;
  for (std::size_t i = 0; i < P; ++i) {
    const double raw = std::exp(-(q[i] - out.min_q) * inv_2tau);
    out.rho[i] = raw;
    sum_raw += raw;
  }
  if (!(sum_raw > 0.0) || !std::isfinite(sum_raw)) {
    return out;
  }

  out.logZ = -out.min_q * inv_2tau + std::log(sum_raw) -
             std::log(static_cast<double>(P));
  out.rho_sq = 0.0;
  out.max_rho = 0.0;
  for (std::size_t i = 0; i < P; ++i) {
    out.rho[i] /= sum_raw;
    out.rho_sq += out.rho[i] * out.rho[i];
    out.max_rho = std::max(out.max_rho, out.rho[i]);
  }
  return out;
}

inline ParameterTiltStats tau_stats(const std::vector<double> &q, double tau_squared) {
  const auto weights = compute_tilted_weights(q, tau_squared);
  ParameterTiltStats out;
  out.ess = 1.0 / weights.rho_sq;
  out.ess_ratio = out.ess / static_cast<double>(q.size());
  out.renyi2 = -std::log(std::max(out.ess_ratio, 1e-300));
  out.free_energy = -weights.logZ;
  out.max_rho = weights.max_rho;
  return out;
}

inline CalibrationTiltSummary summarize_tau(const std::vector<CalibrationParameter> &calibration_parameters,
                                double tau_squared) {
  std::vector<double> ess;
  std::vector<double> free_energy;
  std::vector<double> max_rho;
  ess.reserve(calibration_parameters.size());
  free_energy.reserve(calibration_parameters.size());
  max_rho.reserve(calibration_parameters.size());
  for (const auto &parameter : calibration_parameters) {
    const auto st = tau_stats(parameter.q, tau_squared);
    ess.push_back(st.ess);
    free_energy.push_back(st.free_energy);
    max_rho.push_back(st.max_rho);
  }
  CalibrationTiltSummary out;
  out.tau_squared = tau_squared;
  if (calibration_parameters.empty()) return out;
  out.q10_ess = util::quantile(ess, 0.1);
  out.median_ess = util::quantile(ess, 0.5);
  out.median_free_energy = util::quantile(free_energy, 0.5);
  out.median_max_rho = util::quantile(max_rho, 0.5);
  return out;
}

template <typename ESSExtractor>
inline double find_tau_root(const std::vector<CalibrationParameter> &calibration_parameters,
                            double ess_threshold, double &tau_squared_lower,
                            double &tau_squared_upper, ESSExtractor get_ess) {
  tau_squared_lower = 1e-8;
  if (get_ess(summarize_tau(calibration_parameters, tau_squared_lower)) >= ess_threshold) {
    tau_squared_upper = tau_squared_lower;
    return tau_squared_lower;
  }
  tau_squared_upper = 1e-4;
  while (get_ess(summarize_tau(calibration_parameters, tau_squared_upper)) < ess_threshold) {
    tau_squared_lower = tau_squared_upper;
    tau_squared_upper *= 2.0;
    if (tau_squared_upper > 1e6)
      throw std::runtime_error("Could not bracket tau root");
  }
  for (int it = 0; it < 60; ++it) {
    const double tau_squared_midpoint =
        std::sqrt(tau_squared_lower * tau_squared_upper);
    if (get_ess(summarize_tau(calibration_parameters, tau_squared_midpoint)) >= ess_threshold)
      tau_squared_upper = tau_squared_midpoint;
    else
      tau_squared_lower = tau_squared_midpoint;
  }
  return tau_squared_upper;
}

// tau^2 at which the median parameter ESS over the cached calibration_parameters equals
// ess_threshold.
inline double find_tau_root(const std::vector<CalibrationParameter> &calibration_parameters,
                            double ess_threshold, double &tau_squared_lower,
                            double &tau_squared_upper) {
  return find_tau_root(calibration_parameters, ess_threshold, tau_squared_lower,
                       tau_squared_upper,
                       [](const CalibrationTiltSummary &s) { return s.median_ess; });
}

// Select the closest prior-predictive parameters; distances are already in
// summary space.
inline std::vector<std::size_t>
closest_parameter_indices(const std::vector<double> &squared_distances,
                          std::size_t count) {
  std::vector<std::size_t> indices(squared_distances.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [&](auto left, auto right) {
    return squared_distances[left] < squared_distances[right];
  });
  indices.resize(std::min(count, indices.size()));
  return indices;
}

inline std::vector<CalibrationParameter> cache_tau_distances(
    const std::vector<Eigen::VectorXd> &parameters,
    const Eigen::MatrixXd &summaries, int simulations_per_parameter,
    const SummaryWhitening &whitening, const Eigen::VectorXd &observed_summary) {
  if (simulations_per_parameter <= 0 ||
      summaries.rows() != parameters.size() * simulations_per_parameter)
    throw std::runtime_error("Tau calibration summary count mismatch");
  const Eigen::MatrixXd whitened =
      whiten_rows(summaries, whitening.mean, whitening.cholesky_factor);
  std::vector<CalibrationParameter> cached(parameters.size());
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    cached[i].theta = parameters[i];
    cached[i].q =
        euclidean_q_rows(whitened.middleRows(i * simulations_per_parameter,
                                             simulations_per_parameter),
                         observed_summary);
  }
  return cached;
}

struct TauCalibrationConfig {
  std::size_t calibration_parameters = 500;
  int simulations_per_parameter = 50;
  int observation_dimension = 0;
  int number_of_timepoints = 0;
  std::uint64_t seed = 42;
  double minimum_median_ess_ratio = 0.5;
};

struct TauCalibrationResult {
  std::vector<CalibrationParameter> cached_distances;
  double tau_squared = nan();
  double tau_squared_lower = nan();
  double tau_squared_upper = nan();
};

// The simulator takes (inferred parameters, seed); the summary callback takes a
// trajectory batch and returns one summary per row, including preprocessing.
template <typename Simulate, typename Summarize>
TauCalibrationResult
calibrate_tau(const std::vector<Eigen::VectorXd> &prior_parameters,
              const std::vector<double> &prior_squared_distances,
              const SummaryWhitening &whitening,
              const Eigen::VectorXd &observed_summary,
              const TauCalibrationConfig &config, Simulate simulate,
              Summarize summarize) {
  if (prior_parameters.size() != prior_squared_distances.size() ||
      config.calibration_parameters == 0 || prior_parameters.empty() ||
      config.simulations_per_parameter <= 0 ||
      config.observation_dimension <= 0 || config.number_of_timepoints <= 0 ||
      !(config.minimum_median_ess_ratio > 0.0 &&
        config.minimum_median_ess_ratio < 1.0))
    throw std::runtime_error("Invalid tau calibration configuration");
  const auto indices = closest_parameter_indices(prior_squared_distances,
                                                 config.calibration_parameters);
  std::vector<Eigen::VectorXd> selected;
  TrajectoryBatch trajectories;
  trajectories.n = indices.size() * config.simulations_per_parameter;
  trajectories.d = config.observation_dimension;
  trajectories.l = config.number_of_timepoints;
  const auto path_size = trajectories.d * trajectories.l;
  trajectories.data.resize(trajectories.n * path_size);
  for (std::size_t i = 0; i < indices.size(); ++i) {
    selected.push_back(prior_parameters[indices[i]]);
    for (int j = 0; j < config.simulations_per_parameter; ++j) {
      const auto path = simulate(
          selected.back(), util::splitmix64(config.seed + 1000003ULL * i + j));
      if (path.size() != path_size)
        throw std::runtime_error("Tau calibration trajectory length mismatch");
      std::copy(path.begin(), path.end(),
                trajectories.data.begin() +
                    (i * config.simulations_per_parameter + j) * path_size);
    }
  }
  TauCalibrationResult result;
  result.cached_distances = cache_tau_distances(
      selected, summarize(std::move(trajectories)),
      config.simulations_per_parameter, whitening, observed_summary);
  result.tau_squared = find_tau_root(
      result.cached_distances,
      config.minimum_median_ess_ratio * config.simulations_per_parameter,
      result.tau_squared_lower, result.tau_squared_upper);
  return result;
}

} // namespace abc
