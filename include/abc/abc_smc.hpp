#pragma once

#include "abc/mvn_kernel.hpp"
#include "abc/summary_io.hpp"
#include "abc/tau_calibration.hpp"

#include <chrono>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>

namespace abc {

struct ABCEvaluation {
  double likelihood = 0.0;
  double distance = std::numeric_limits<double>::infinity();
};

// Fraction of simulations passing the rejection kernel.
// The representative distance is used only to adapt the next tolerance.
inline ABCEvaluation evaluate_abc(const std::vector<double> &distances,
                                  double threshold) {
  if (distances.empty()) {
    throw std::runtime_error("Cannot evaluate an empty set of ABC distances.");
  }

  double accepted_distance_sum = 0.0;
  double finite_distance_sum = 0.0;
  int number_accepted = 0;
  int number_finite = 0;
  for (double distance : distances) {
    if (std::isfinite(distance)) {
      finite_distance_sum += distance;
      ++number_finite;
    }
    if (std::isfinite(distance) && distance < threshold) {
      accepted_distance_sum += distance;
      ++number_accepted;
    }
  }

  ABCEvaluation evaluation;
  evaluation.likelihood = static_cast<double>(number_accepted) /
                          static_cast<double>(distances.size());
  if (number_accepted > 0) {
    evaluation.distance =
        accepted_distance_sum / static_cast<double>(number_accepted);
  } else if (number_finite > 0) {
    evaluation.distance =
        finite_distance_sum / static_cast<double>(number_finite);
  }
  return evaluation;
}

enum class ThresholdRule { MeanAcceptedDistance, TiltWeightedAcceptedDistance };
struct RoundResult;

struct ABCSMCConfig {
  int number_of_particles = 0;
  int maximum_rounds = 0;
  int simulations_per_parameter = 1;
  int number_of_threads = 1;
  int observation_dimension = 0;
  int number_of_timepoints = 0;
  std::uint64_t seed = 42;
  double initial_threshold = std::numeric_limits<double>::infinity();
  double tau_squared = 0.0; // Fixed during inference; calibration is separate.
  int max_attempts_per_particle = 10000; // 0 means unlimited.
  double minimum_acceptance_rate = 0.015;
  double quantile = 0.5;
  ThresholdRule threshold_rule = ThresholdRule::MeanAcceptedDistance;
  bool parameter_guidance = false;
  std::function<void(const RoundResult &)> round_callback;
};

struct ParticleDiagnostics {
  double likelihood = 0.0;
  double mean_accepted_squared_distance = nan();
  double summary_ess = nan();
  double free_energy = nan();
  double max_rho = nan();
  double tilted_accepted_squared_distance = nan();
};

struct RoundSummary {
  int round = 0;
  double threshold = nan();
  double next_threshold = nan();
  double particle_ess = nan();
  double round_wall_seconds = nan();
  std::vector<double> posterior_mean;
  std::vector<double> posterior_sd;
  std::uint64_t number_of_proposals = 0;
  double acceptance_rate = nan();
  bool parameter_guidance_active = false;
  double parameter_guide_relative_ess = 1.0;
  std::uint64_t round_simulations = 0;
  std::uint64_t cumulative_simulations = 0;
};

struct RoundResult {
  std::vector<Particle> particles;
  std::vector<ParticleDiagnostics> stats;
  RoundSummary summary;
};

struct InferenceResult {
  double quantile = 0.5;
  std::uint64_t total_simulations = 0;
  std::vector<RoundResult> rounds;
  std::string stop_reason = "max_rounds";
  std::uint64_t incomplete_round_proposals = 0;
  int incomplete_round_accepted = 0;
  std::uint64_t incomplete_round_simulations = 0;
  double incomplete_round_wall_seconds = 0.0;
};

// Lookahead ancestor weights, eq. (lookahead-ancestor-weights):
//   a_i ∝ w_i * Zhat_i = w_i * exp(-(F_i - F_min)),  F_i = -log Zhat_i.
// relative_ess is reported as a diagnostic: (sum_i w_i g_i)^2 / sum_i w_i
// g_i^2.
inline std::vector<double>
tilted_ancestor_weights(const std::vector<Particle> &particles,
                        const std::vector<double> &free_energy,
                        double &relative_ess) {
  if (particles.empty() || particles.size() != free_energy.size()) {
    throw std::runtime_error(
        "tilted_ancestor_weights: inconsistent particle data");
  }

  std::vector<double> weights(particles.size(), 0.0);
  double weight_sum = 0.0;
  double min_free_energy = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < particles.size(); ++i) {
    const double wi = particles[i].weight;
    if (!std::isfinite(wi) || wi < 0.0 ||
        (wi > 0.0 && !std::isfinite(free_energy[i]))) {
      throw std::runtime_error(
          "parameter guidance requires finite weights and free energies");
    }
    weight_sum += wi;
    if (wi > 0.0) {
      min_free_energy = std::min(min_free_energy, free_energy[i]);
    }
  }
  if (!(weight_sum > 0.0) || !std::isfinite(min_free_energy)) {
    throw std::runtime_error(
        "parameter guidance requires positive particle weight");
  }
  for (std::size_t i = 0; i < particles.size(); ++i) {
    weights[i] = particles[i].weight / weight_sum;
  }

  // Numerically stable free energy calculations.
  double first = 0.0;
  double second = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (!(weights[i] > 0.0)) {
      continue;
    }
    const double g = std::exp(-(free_energy[i] - min_free_energy));
    first += weights[i] * g;
    second += weights[i] * g * g;
  }
  relative_ess = (first > 0.0 && second > 0.0) ? (first * first / second) : 0.0;

  // Combine ABC weights and free energy weights.
  double normalizer = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (!(weights[i] > 0.0)) {
      continue;
    }
    weights[i] *= std::exp(-(free_energy[i] - min_free_energy));
    normalizer += weights[i];
  }
  if (!(normalizer > 0.0)) {
    throw std::runtime_error("parameter guide weights collapsed to zero");
  }
  for (double &wi : weights) {
    wi /= normalizer;
  }
  return weights;
}

// Tilt-weighted distance statistic.
inline double
weighted_accepted_squared_distance(const std::vector<double> &squared_distances,
                                   const std::vector<double> &weights,
                                   double squared_threshold) {
  double numerator = 0.0, denominator = 0.0;
  for (std::size_t i = 0; i < squared_distances.size(); ++i) {
    if (std::isfinite(squared_distances[i]) &&
        squared_distances[i] < squared_threshold) {
      numerator += weights[i] * squared_distances[i];
      denominator += weights[i];
    }
  }
  return denominator > 0.0 ? numerator / denominator : nan();
}

// One likelihood calculation shared by both methods. Invalid simulations fail.
inline ParticleDiagnostics
evaluate_squared_distances(std::vector<double> squared_distances,
                           double threshold, double tau_squared) {
  for (double &distance : squared_distances)
    if (!std::isfinite(distance) || distance < 0.0)
      distance = std::numeric_limits<double>::infinity();
  const auto evaluation =
      evaluate_abc(squared_distances, threshold * threshold);
  ParticleDiagnostics stats;
  stats.likelihood = evaluation.likelihood;
  stats.mean_accepted_squared_distance = evaluation.distance;
  if (tau_squared > 0.0 &&
      std::any_of(squared_distances.begin(), squared_distances.end(),
                  [](double distance) { return std::isfinite(distance); })) {
    const auto weights = compute_tilted_weights(squared_distances, tau_squared);
    stats.summary_ess = 1.0 / weights.rho_sq;
    stats.free_energy = -weights.logZ;
    stats.max_rho = weights.max_rho;
    stats.tilted_accepted_squared_distance = weighted_accepted_squared_distance(
        squared_distances, weights.rho, threshold * threshold);
  }
  return stats;
}

inline double next_threshold(const std::vector<ParticleDiagnostics> &stats,
                             ThresholdRule rule, double quantile) {
  std::vector<double> squared_distances;
  squared_distances.reserve(stats.size());
  for (const auto &particle : stats) {
    squared_distances.push_back(
        rule == ThresholdRule::TiltWeightedAcceptedDistance
            ? particle.tilted_accepted_squared_distance
            : particle.mean_accepted_squared_distance);
  }
  return std::sqrt(
      std::max(util::quantile(squared_distances, quantile), 1e-24));
}

namespace detail {

// Shared engine: the evaluator simulates exactly P trajectories at
// full_parameters. It may be invoked concurrently. It returns likelihood and
// summary diagnostics.
template <typename EvaluateParameter>
InferenceResult run_abc_smc(const ParamConfig &parameter_config,
                            const ABCSMCConfig &settings,
                            EvaluateParameter evaluate_parameter) {
  if (settings.number_of_particles <= 0 || settings.maximum_rounds <= 0 ||
      settings.simulations_per_parameter <= 0 ||
      settings.number_of_threads <= 0 ||
      settings.max_attempts_per_particle < 0 ||
      !(settings.initial_threshold > 0.0) ||
      !(settings.quantile > 0.0 && settings.quantile < 1.0) ||
      !(settings.minimum_acceptance_rate >= 0.0))
    throw std::runtime_error("Invalid ABC-SMC settings");
  if ((settings.parameter_guidance ||
       settings.threshold_rule ==
           ThresholdRule::TiltWeightedAcceptedDistance) &&
      (!(settings.tau_squared > 0.0) || !std::isfinite(settings.tau_squared)))
    throw std::runtime_error(
        "Tilted ABC-SMC requires a finite calibrated tau_squared");

  // Initialize random number generators for each worker thread.
  const int number_of_workers =
      std::min(settings.number_of_threads, settings.number_of_particles);
  std::vector<std::mt19937_64> generators;
  for (int worker = 0; worker < number_of_workers; ++worker)
    generators.emplace_back(settings.seed + static_cast<std::uint64_t>(worker));

  InferenceResult result;
  result.quantile = settings.quantile;
  double threshold = settings.initial_threshold;
  std::uint64_t cumulative_simulations = 0;

  // Main ABC-SMC loop.
  for (int round = 0; round < settings.maximum_rounds; ++round) {
    const auto round_start = std::chrono::steady_clock::now();

    // Round 0 uses the prior; later rounds use a Gaussian mixture proposal.
    std::optional<GaussianMixtureProposal> proposal;
    double guide_relative_ess = 1.0;

    // If parameter guidance is enabled, compute the lookahead weights for the
    // next round. This is done before the current round is executed, so that
    // the proposal can be used to sample parameters for the current round.
    if (round > 0) {
      auto ancestors = result.rounds.back().particles;
      if (settings.parameter_guidance) {
        std::vector<double> free_energies;
        for (const auto &stats : result.rounds.back().stats)
          free_energies.push_back(stats.free_energy);
        const auto weights = tilted_ancestor_weights(ancestors, free_energies,
                                                     guide_relative_ess);
        for (std::size_t i = 0; i < ancestors.size(); ++i)
          ancestors[i].weight = weights[i];
      }
      proposal.emplace(ancestors);
    }

    RoundResult completed;
    completed.particles.resize(settings.number_of_particles);
    completed.stats.resize(settings.number_of_particles);
    std::vector<double> log_weights(settings.number_of_particles);
    std::vector<std::uint64_t> worker_proposals(number_of_workers, 0);
    std::vector<std::uint64_t> worker_simulations(number_of_workers, 0);
    std::vector<int> worker_accepted(number_of_workers, 0);
    std::vector<std::exception_ptr> worker_errors(number_of_workers);

    // Each worker gets a contiguous block of particles to fill. The proposal is
    // shared, but the random number generators are independent.
    auto run_worker = [&](int worker) {
      try {
        const int assigned_particle_count =
            settings.number_of_particles / number_of_workers +
            (worker < settings.number_of_particles % number_of_workers ? 1 : 0);
        const int first_particle =
            worker * (settings.number_of_particles / number_of_workers) +
            std::min(worker, settings.number_of_particles % number_of_workers);
        const auto maximum_proposals =
            static_cast<std::uint64_t>(assigned_particle_count) *
            settings.max_attempts_per_particle;
        auto &generator = generators[worker];
        Eigen::VectorXd proposed_parameters(
            parameter_config.inferred_indices.size());
        Eigen::VectorXd full_parameters;

        while (worker_accepted[worker] < assigned_particle_count) {
          if (settings.max_attempts_per_particle > 0 &&
              worker_proposals[worker] >= maximum_proposals)
            break;
          ++worker_proposals[worker];

          // Sample inferrable parameters.
          if (round == 0) {
            parameter_config.sample_random(generator, proposed_parameters);
          } else {
            proposal->sample(generator, proposed_parameters);
            if (!parameter_config.in_support(proposed_parameters))
              continue;
          }

          // Fill with fixed parameters and evaluate the ABC likelihood.
          parameter_config.fill_full(proposed_parameters, full_parameters);
          const auto stats =
              evaluate_parameter(full_parameters, generator, threshold);
          worker_simulations[worker] += settings.simulations_per_parameter;
          if (!(stats.likelihood > 0.0))
            continue;
          double log_weight = std::log(stats.likelihood);

          // Compute the proposal log density for importance weighting.
          if (round > 0) {
            const double log_proposal_density =
                proposal->log_density(proposed_parameters);
            if (!std::isfinite(log_proposal_density))
              throw std::runtime_error(
                  "ABC-SMC produced a nonfinite proposal log density");
            log_weight += parameter_config.log_prior(proposed_parameters) -
                          log_proposal_density;
          }
          const int index = first_particle + worker_accepted[worker];
          completed.particles[index] = Particle{proposed_parameters, 0.0};
          completed.stats[index] = stats;
          log_weights[index] = log_weight;
          ++worker_accepted[worker];
        }
      } catch (...) {
        worker_errors[worker] = std::current_exception();
      }
    };

    if (number_of_workers == 1) {
      run_worker(0);
    } else {
      std::vector<std::thread> workers;
      try {
        for (int worker = 0; worker < number_of_workers; ++worker)
          workers.emplace_back(run_worker, worker);
      } catch (...) {
        for (auto &worker : workers)
          worker.join();
        throw;
      }
      for (auto &worker : workers)
        worker.join();
    }
    for (const auto &error : worker_errors)
      if (error)
        std::rethrow_exception(error);

    const auto number_of_proposals = std::accumulate(
        worker_proposals.begin(), worker_proposals.end(), std::uint64_t{0});
    const auto round_simulations = std::accumulate(
        worker_simulations.begin(), worker_simulations.end(), std::uint64_t{0});
    const int number_accepted =
        std::accumulate(worker_accepted.begin(), worker_accepted.end(), 0);
    const double elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - round_start)
                               .count();
    if (number_accepted < settings.number_of_particles) {
      result.stop_reason = "proposal_cap";
      result.incomplete_round_proposals = number_of_proposals;
      result.incomplete_round_accepted = number_accepted;
      result.incomplete_round_simulations = round_simulations;
      result.incomplete_round_wall_seconds = elapsed;
      break;
    }

    const auto weights = normalize_log_weights(log_weights);
    for (std::size_t i = 0; i < weights.size(); ++i)
      completed.particles[i].weight = weights[i];
    auto &summary = completed.summary;
    summary.round = round;
    summary.threshold = threshold;
    summary.next_threshold = next_threshold(
        completed.stats, settings.threshold_rule, settings.quantile);
    summary.particle_ess = particle_ess(completed.particles);
    summary.parameter_guidance_active =
        settings.parameter_guidance && round > 0;
    summary.parameter_guide_relative_ess = guide_relative_ess;
    summary.number_of_proposals = number_of_proposals;
    summary.acceptance_rate =
        static_cast<double>(settings.number_of_particles) / number_of_proposals;
    summary.round_simulations = round_simulations;
    cumulative_simulations += round_simulations;
    summary.cumulative_simulations = cumulative_simulations;
    result.total_simulations = cumulative_simulations;
    const auto moments = posterior_moments(completed.particles);
    summary.posterior_mean.assign(moments.mean.data(),
                                  moments.mean.data() + moments.mean.size());
    summary.posterior_sd.assign(moments.sd.data(),
                                moments.sd.data() + moments.sd.size());
    summary.round_wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      round_start)
            .count();
    result.rounds.push_back(std::move(completed));
    if (settings.round_callback)
      settings.round_callback(result.rounds.back());
    const auto &last = result.rounds.back().summary;
    std::cerr << "[ABC-SMC] Round " << round << ": threshold=" << threshold
              << "  acceptance=" << last.acceptance_rate
              << "  ESS=" << last.particle_ess
              << "  simulations=" << round_simulations
              << "  proposals=" << number_of_proposals << '\n';
    if (last.acceptance_rate < settings.minimum_acceptance_rate) {
      result.stop_reason = "acceptance";
      break;
    }
    threshold = last.next_threshold;
  }
  return result;
}

// Learned-summary adapter. Summary callbacks are serialized, as in the original
// driver pipeline; SDE simulations run concurrently. Only P paths are stored
// per worker.
template <typename SimulatePath, typename Summarize>
InferenceResult run_summary_pipeline(const ParamConfig &parameters,
                                     const CalibrationData &calibration,
                                     const ABCSMCConfig &settings,
                                     SimulatePath simulate,
                                     Summarize summarize) {
  if (settings.observation_dimension <= 0 || settings.number_of_timepoints <= 0)
    throw std::runtime_error("ABC-SMC trajectory dimensions must be positive");
  std::mutex summary_mutex;
  auto evaluate_parameter = [&](const Eigen::VectorXd &full_parameters,
                                std::mt19937_64 &generator, double threshold) {
    TrajectoryBatch trajectories;
    trajectories.n = settings.simulations_per_parameter;
    trajectories.d = settings.observation_dimension;
    trajectories.l = settings.number_of_timepoints;
    const auto path_size = trajectories.d * trajectories.l;
    trajectories.data.resize(trajectories.n * path_size);
    for (std::size_t simulation = 0; simulation < trajectories.n;
         ++simulation) {
      const auto trajectory = simulate(full_parameters, generator());
      if (trajectory.size() != path_size)
        throw std::runtime_error(
            "ABC-SMC simulated trajectory length mismatch");
      std::copy(trajectory.begin(), trajectory.end(),
                trajectories.data.begin() + simulation * path_size);
    }
    Eigen::MatrixXd summaries;
    {
      std::lock_guard<std::mutex> lock(summary_mutex);
      summaries = summarize(std::move(trajectories));
    }
    if (summaries.rows() != settings.simulations_per_parameter ||
        summaries.cols() != calibration.z_obs.size())
      throw std::runtime_error("ABC-SMC summary dimensions mismatch");
    const auto whitened =
        whiten_rows(summaries, calibration.mu_ref, calibration.chol);
    return evaluate_squared_distances(
        euclidean_q_rows(whitened, calibration.z_obs), threshold,
        settings.tau_squared);
  };
  return run_abc_smc(parameters, settings, evaluate_parameter);
}

// Single-path adapter for hand-written summaries or custom distances.
template <typename Simulate, typename Summarize, typename Distance>
InferenceResult
run_distance_pipeline(const ParamConfig &parameters,
                      const std::vector<double> &observed_summary,
                      const ABCSMCConfig &settings, Simulate simulate,
                      Summarize summarize, Distance distance) {
  auto evaluate_parameter = [&](const Eigen::VectorXd &full_parameters,
                                std::mt19937_64 &generator, double threshold) {
    std::vector<double> squared_distances;
    for (int simulation = 0; simulation < settings.simulations_per_parameter;
         ++simulation) {
      const auto trajectory = simulate(full_parameters.data(), generator());
      const double value = distance(summarize(trajectory), observed_summary);
      squared_distances.push_back(value >= 0.0 ? value * value : nan());
    }
    return evaluate_squared_distances(std::move(squared_distances), threshold,
                                      settings.tau_squared);
  };
  return run_abc_smc(parameters, settings, evaluate_parameter);
}

} // namespace detail

// Public entry points have matching arguments and return InferenceResult.
template <typename Simulate, typename Summarize>
InferenceResult forward_abc_smc(const ParamConfig &parameters,
                                const CalibrationData &calibration,
                                ABCSMCConfig settings, Simulate simulate,
                                Summarize summarize) {
  settings.parameter_guidance = false;
  settings.threshold_rule = ThresholdRule::MeanAcceptedDistance;
  return detail::run_summary_pipeline(parameters, calibration, settings,
                                      simulate, summarize);
}

template <typename Simulate, typename Summarize>
InferenceResult tilted_abc_smc(const ParamConfig &parameters,
                               const CalibrationData &calibration,
                               ABCSMCConfig settings, Simulate simulate,
                               Summarize summarize) {
  settings.parameter_guidance = true;
  settings.threshold_rule = ThresholdRule::TiltWeightedAcceptedDistance;
  return detail::run_summary_pipeline(parameters, calibration, settings,
                                      simulate, summarize);
}

template <typename Simulate, typename Summarize, typename Distance>
InferenceResult forward_abc_smc(const ParamConfig &parameters,
                                const std::vector<double> &observed_summary,
                                ABCSMCConfig settings, Simulate simulate,
                                Summarize summarize, Distance distance) {
  settings.parameter_guidance = false;
  settings.threshold_rule = ThresholdRule::MeanAcceptedDistance;
  return detail::run_distance_pipeline(parameters, observed_summary, settings,
                                       simulate, summarize, distance);
}

template <typename Simulate, typename Summarize, typename Distance>
InferenceResult tilted_abc_smc(const ParamConfig &parameters,
                               const std::vector<double> &observed_summary,
                               ABCSMCConfig settings, Simulate simulate,
                               Summarize summarize, Distance distance) {
  settings.parameter_guidance = true;
  settings.threshold_rule = ThresholdRule::TiltWeightedAcceptedDistance;
  return detail::run_distance_pipeline(parameters, observed_summary, settings,
                                       simulate, summarize, distance);
}

} // namespace abc
