#pragma once

#include "abc/logit_particle_cloud.hpp"
#include "abc/mvn_kernel.hpp"
#include "abc/gaussian_calibration.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace abc {

struct ABCSMCResult {
  std::vector<std::vector<Particle>> particles_by_round;
  std::vector<std::vector<double>> distances_by_round;
  std::vector<std::vector<double>> likelihood_scores_by_round;
  std::vector<double> epsilons;
  std::vector<double> epsilon_quantiles_by_round;
  std::vector<double> round_times_seconds;
  std::vector<int> round_simulations;
  std::vector<double> acceptance_rates;
  std::vector<double> ess_by_round;
  int total_simulations = 0;
  std::string likelihood_estimator = "indicator_bank_average";
  std::string tolerance_distance = "mean_passing_bank_distance";
};

using RoundEndCallback = std::function<void(int, const std::vector<Particle> &,
                                            const std::vector<double> &)>;

struct RejectionBankEvaluation {
  double likelihood_score = 0.0;
  double representative_distance = std::numeric_limits<double>::infinity();
  int n_pass = 0;
};

// The ABC likelihood estimate is the bank average of rejection indicators.
// The representative distance is used only to adapt the next tolerance.
inline RejectionBankEvaluation
evaluate_rejection_bank(const std::vector<double> &distances, double epsilon) {
  if (distances.empty()) {
    throw std::runtime_error("Cannot evaluate an empty ABC bank.");
  }

  double passing_sum = 0.0;
  double finite_sum = 0.0;
  int n_pass = 0;
  int n_finite = 0;
  for (double d : distances) {
    if (std::isfinite(d)) {
      finite_sum += d;
      ++n_finite;
    }
    if (d < epsilon) {
      passing_sum += d;
      ++n_pass;
    }
  }

  RejectionBankEvaluation out;
  out.n_pass = n_pass;
  out.likelihood_score =
      static_cast<double>(n_pass) / static_cast<double>(distances.size());
  if (n_pass > 0) {
    out.representative_distance = passing_sum / static_cast<double>(n_pass);
  } else if (n_finite > 0) {
    out.representative_distance = finite_sum / static_cast<double>(n_finite);
  }
  return out;
}

inline double forward_bank_importance_weight(double likelihood_score,
                                             double log_prior,
                                             double proposal_density) {
  if (!(likelihood_score > 0.0) || !(proposal_density > 0.0)) {
    return 0.0;
  }
  return likelihood_score * std::exp(log_prior) / proposal_density;
}

template <typename SimulateFn, typename SummaryFn, typename DistanceFn>
ABCSMCResult forward_bank_abc_smc(
    const ParamConfig &config, const std::vector<double> &s_obs,
    SimulateFn simulate, SummaryFn summary, DistanceFn distance,
    int max_rounds, int n_particles, std::uint64_t seed,
    int max_attempts_per_particle = 10000,
    const RoundEndCallback &on_round_end = {}, double eps_quantile = 0.5,
    double min_acceptance_rate = 0.015, int bank_size = 1,
    int bank_threads = 1,
    std::shared_ptr<const LogitParticleCloudProposal> initial_proposal = {},
    double initial_epsilon = std::numeric_limits<double>::quiet_NaN(),
    const std::vector<UniformPrior> &initial_proposal_box = {},
    double eps_quantile_after_switch =
        std::numeric_limits<double>::quiet_NaN(),
    double eps_quantile_switch_acceptance = -1.0,
    int eps_quantile_switch_min_round = 0) {
  if (max_rounds <= 0) {
    throw std::runtime_error("Forward bank ABC-SMC requires max_rounds > 0.");
  }
  if (n_particles <= 0) {
    throw std::runtime_error("Forward bank ABC-SMC requires n_particles > 0.");
  }
  if (!(eps_quantile > 0.0 && eps_quantile < 1.0)) {
    throw std::runtime_error(
        "Forward bank ABC-SMC requires 0 < eps_quantile < 1.");
  }
  const bool use_eps_quantile_switch =
      std::isfinite(eps_quantile_after_switch);
  if (use_eps_quantile_switch &&
      (!(eps_quantile_after_switch > 0.0 &&
         eps_quantile_after_switch < 1.0) ||
       !(eps_quantile_switch_acceptance >= 0.0 &&
         eps_quantile_switch_acceptance <= 1.0) ||
       eps_quantile_switch_min_round < 1)) {
    throw std::runtime_error(
        "Forward bank ABC-SMC quantile switch requires 0 < q_after < 1, "
        "0 <= acceptance <= 1, and min_round >= 1.");
  }
  if (min_acceptance_rate < 0.0) {
    throw std::runtime_error(
        "Forward bank ABC-SMC requires min_acceptance_rate >= 0.");
  }
  if (bank_size <= 0 || bank_threads <= 0) {
    throw std::runtime_error(
        "Forward bank ABC-SMC requires positive bank size and thread count.");
  }
  if (initial_proposal && !initial_proposal_box.empty()) {
    throw std::runtime_error(
        "Choose either an initial particle proposal or an initial box.");
  }
  if (!initial_proposal_box.empty()) {
    if (initial_proposal_box.size() != config.random_idx.size()) {
      throw std::runtime_error(
          "Initial proposal box dimension does not match the parameter dimension.");
    }
    for (std::size_t k = 0; k < initial_proposal_box.size(); ++k) {
      const auto &box = initial_proposal_box[k];
      const auto &prior = config.prior[k];
      if (!(box.hi > box.lo) || box.lo < prior.lo || box.hi > prior.hi) {
        throw std::runtime_error(
            "Initial proposal box must lie inside the original prior.");
      }
    }
  }
  if (initial_proposal &&
      (!(initial_epsilon > 0.0) || !std::isfinite(initial_epsilon))) {
    throw std::runtime_error(
        "An informed forward bank run requires a finite initial epsilon > 0.");
  }

  const int R = static_cast<int>(config.random_idx.size());
  const bool use_initial_box = !initial_proposal_box.empty();
  const bool use_initial_box_rejection =
      use_initial_box && std::isfinite(initial_epsilon);
  if (use_initial_box_rejection && !(initial_epsilon > 0.0)) {
    throw std::runtime_error(
        "A finite-epsilon initial box requires initial epsilon > 0.");
  }
  if (!initial_proposal && !use_initial_box &&
      std::isfinite(initial_epsilon)) {
    throw std::runtime_error(
        "Initial epsilon requires an initial particle proposal or box.");
  }
  const bool use_informed_round0 =
      static_cast<bool>(initial_proposal) || use_initial_box_rejection;
  std::mt19937_64 gen(seed);
  std::uniform_int_distribution<std::uint64_t> seed_dist;

  ABCSMCResult result;
  result.particles_by_round.reserve(static_cast<std::size_t>(max_rounds));
  result.distances_by_round.reserve(static_cast<std::size_t>(max_rounds));
  result.likelihood_scores_by_round.reserve(
      static_cast<std::size_t>(max_rounds));
  result.epsilons.reserve(static_cast<std::size_t>(max_rounds));
  result.epsilon_quantiles_by_round.reserve(
      static_cast<std::size_t>(max_rounds));
  result.round_times_seconds.reserve(static_cast<std::size_t>(max_rounds));
  result.round_simulations.reserve(static_cast<std::size_t>(max_rounds));
  result.acceptance_rates.reserve(static_cast<std::size_t>(max_rounds));
  result.ess_by_round.reserve(static_cast<std::size_t>(max_rounds));

  std::vector<Particle> particles(
      static_cast<std::size_t>(n_particles),
      Particle{std::vector<double>(static_cast<std::size_t>(R)),
               1.0 / static_cast<double>(n_particles)});

  auto evaluate_banks =
      [&](const std::vector<std::vector<double>> &theta_batch,
          const std::vector<std::uint64_t> &sim_seeds, double epsilon,
          std::vector<RejectionBankEvaluation> &out) {
        const int batch_size = static_cast<int>(theta_batch.size());
        if (batch_size == 0) {
          out.clear();
          return;
        }
        const std::size_t expected_seeds =
            static_cast<std::size_t>(batch_size) *
            static_cast<std::size_t>(bank_size);
        if (sim_seeds.size() != expected_seeds) {
          throw std::runtime_error(
              "Forward bank ABC-SMC internal seed batch size mismatch.");
        }

        std::vector<std::vector<double>> trajectories(expected_seeds);
        const int n_workers = std::max(1, std::min(bank_threads, batch_size));

        auto simulate_theta_bank = [&](int i, std::vector<double> &theta_full) {
          config.fill_full(theta_batch[static_cast<std::size_t>(i)], theta_full);
          for (int j = 0; j < bank_size; ++j) {
            const std::size_t idx =
                static_cast<std::size_t>(i) *
                    static_cast<std::size_t>(bank_size) +
                static_cast<std::size_t>(j);
            trajectories[idx] = simulate(theta_full.data(), sim_seeds[idx]);
          }
        };

        if (n_workers == 1) {
          std::vector<double> theta_full(config.theta_fixed.size(), 0.0);
          for (int i = 0; i < batch_size; ++i) {
            simulate_theta_bank(i, theta_full);
          }
        } else {
          std::atomic<int> next{0};
          std::vector<std::thread> workers;
          workers.reserve(static_cast<std::size_t>(n_workers));
          for (int w = 0; w < n_workers; ++w) {
            workers.emplace_back([&]() {
              std::vector<double> theta_full(config.theta_fixed.size(), 0.0);
              while (true) {
                const int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= batch_size) {
                  break;
                }
                simulate_theta_bank(i, theta_full);
              }
            });
          }
          for (auto &worker : workers) {
            worker.join();
          }
        }

        out.resize(static_cast<std::size_t>(batch_size));
        std::vector<double> bank_distances(static_cast<std::size_t>(bank_size));
        for (int i = 0; i < batch_size; ++i) {
          for (int j = 0; j < bank_size; ++j) {
            const std::size_t idx =
                static_cast<std::size_t>(i) *
                    static_cast<std::size_t>(bank_size) +
                static_cast<std::size_t>(j);
            bank_distances[static_cast<std::size_t>(j)] =
                distance(summary(trajectories[idx]), s_obs);
          }
          out[static_cast<std::size_t>(i)] =
              evaluate_rejection_bank(bank_distances, epsilon);
        }
      };

  // By default round zero targets the prior and only initializes epsilon_1.
  // An informed run instead starts at a finite epsilon and applies pi/q0.
  {
    const auto round_start = std::chrono::steady_clock::now();
    std::vector<double> round_distances;
    std::vector<double> round_scores;
    round_distances.reserve(static_cast<std::size_t>(n_particles));
    round_scores.reserve(static_cast<std::size_t>(n_particles));
    int attempts = 0;
    int round_simulations = 0;

    if (use_informed_round0) {
      const int max_attempts = n_particles * max_attempts_per_particle;
      int accepted = 0;
      while (accepted < n_particles) {
        if (attempts >= max_attempts) {
          throw std::runtime_error(
              "Forward bank ABC-SMC informed round 0 exceeded max attempts.");
        }
        const int remaining = n_particles - accepted;
        const int batch_n = std::min(
            std::max(remaining, std::min(bank_threads, n_particles)),
            max_attempts - attempts);
        std::vector<std::vector<double>> theta_batch(
            static_cast<std::size_t>(batch_n),
            std::vector<double>(static_cast<std::size_t>(R)));
        std::vector<std::uint64_t> sim_seeds(
            static_cast<std::size_t>(batch_n) *
            static_cast<std::size_t>(bank_size));
        for (int i = 0; i < batch_n; ++i) {
          auto &theta = theta_batch[static_cast<std::size_t>(i)];
          if (initial_proposal) {
            initial_proposal->sample(gen, theta);
          } else {
            for (int k = 0; k < R; ++k) {
              theta[static_cast<std::size_t>(k)] =
                  initial_proposal_box[static_cast<std::size_t>(k)].sample(gen);
            }
          }
          for (int j = 0; j < bank_size; ++j) {
            sim_seeds[static_cast<std::size_t>(i) *
                          static_cast<std::size_t>(bank_size) +
                      static_cast<std::size_t>(j)] = seed_dist(gen);
          }
        }
        attempts += batch_n;

        std::vector<RejectionBankEvaluation> evaluations;
        evaluate_banks(theta_batch, sim_seeds, initial_epsilon, evaluations);
        round_simulations += batch_n * bank_size;
        for (int i = 0; i < batch_n && accepted < n_particles; ++i) {
          const auto &evaluation = evaluations[static_cast<std::size_t>(i)];
          if (!(evaluation.likelihood_score > 0.0)) {
            continue;
          }
          const auto &theta = theta_batch[static_cast<std::size_t>(i)];
          double log_proposal = 0.0;
          if (initial_proposal) {
            log_proposal = initial_proposal->log_pdf(theta);
          } else {
            for (int k = 0; k < R; ++k) {
              log_proposal += initial_proposal_box[static_cast<std::size_t>(k)]
                                  .log_pdf(theta[static_cast<std::size_t>(k)]);
            }
          }
          const double log_ratio = config.log_prior(theta) - log_proposal;
          const double raw_weight =
              evaluation.likelihood_score * std::exp(log_ratio);
          particles[static_cast<std::size_t>(accepted)] =
              Particle{theta, raw_weight};
          round_distances.push_back(evaluation.representative_distance);
          round_scores.push_back(evaluation.likelihood_score);
          ++accepted;
          const double elapsed_seconds = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - round_start).count();
          std::ostringstream progress;
          progress.precision(17);
          progress << "[Forward bank ABC-SMC] informed round 0 accepted="
                   << accepted << "/" << n_particles
                   << " generated_proposals=" << attempts
                   << " simulator_calls=" << round_simulations
                   << " running_acceptance="
                   << (static_cast<double>(accepted) /
                       static_cast<double>(attempts))
                   << " elapsed_seconds=" << elapsed_seconds
                   << " accepted_per_second="
                   << (static_cast<double>(accepted) /
                       std::max(elapsed_seconds,
                                std::numeric_limits<double>::min()))
                   << " distance=" << evaluation.representative_distance
                   << " bank_score=" << evaluation.likelihood_score
                   << " raw_weight=" << raw_weight << " theta=[";
          for (std::size_t k = 0; k < theta.size(); ++k) {
            if (k > 0) {
              progress << ',';
            }
            progress << theta[k];
          }
          progress << "]\n";
          std::cout << progress.str() << std::flush;
        }
      }

      double weight_sum = 0.0;
      for (const auto &particle : particles) {
        weight_sum += particle.weight;
      }
      if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
        throw std::runtime_error(
            "Forward bank ABC-SMC informed round produced invalid weights.");
      }
      for (auto &particle : particles) {
        particle.weight /= weight_sum;
      }
    } else {
      std::vector<std::vector<double>> theta_batch(
          static_cast<std::size_t>(n_particles),
          std::vector<double>(static_cast<std::size_t>(R)));
      std::vector<std::uint64_t> sim_seeds(
          static_cast<std::size_t>(n_particles) *
          static_cast<std::size_t>(bank_size));
      for (int i = 0; i < n_particles; ++i) {
        auto &theta = theta_batch[static_cast<std::size_t>(i)];
        if (use_initial_box) {
          for (int k = 0; k < R; ++k) {
            theta[static_cast<std::size_t>(k)] =
                initial_proposal_box[static_cast<std::size_t>(k)].sample(gen);
          }
        } else {
          config.sample_random(gen, theta);
        }
        for (int j = 0; j < bank_size; ++j) {
          sim_seeds[static_cast<std::size_t>(i) *
                        static_cast<std::size_t>(bank_size) +
                    static_cast<std::size_t>(j)] = seed_dist(gen);
        }
      }
      std::vector<RejectionBankEvaluation> evaluations;
      evaluate_banks(theta_batch, sim_seeds,
                     std::numeric_limits<double>::infinity(), evaluations);
      for (int i = 0; i < n_particles; ++i) {
        particles[static_cast<std::size_t>(i)].theta =
            theta_batch[static_cast<std::size_t>(i)];
        particles[static_cast<std::size_t>(i)].weight =
            1.0 / static_cast<double>(n_particles);
        round_distances.push_back(
            evaluations[static_cast<std::size_t>(i)].representative_distance);
        round_scores.push_back(1.0);
      }
      attempts = n_particles;
      round_simulations = n_particles * bank_size;
    }

    double inverse_ess = 0.0;
    for (const auto &particle : particles) {
      inverse_ess += particle.weight * particle.weight;
    }
    const double round_acceptance =
        static_cast<double>(n_particles) / static_cast<double>(attempts);
    result.total_simulations += round_simulations;
    result.particles_by_round.push_back(particles);
    result.distances_by_round.push_back(std::move(round_distances));
    result.likelihood_scores_by_round.push_back(std::move(round_scores));
    result.epsilons.push_back(use_informed_round0
                                  ? initial_epsilon
                                  : std::numeric_limits<double>::infinity());
    result.epsilon_quantiles_by_round.push_back(
        std::numeric_limits<double>::quiet_NaN());
    result.round_times_seconds.push_back(std::chrono::duration<double>(
        std::chrono::steady_clock::now() - round_start).count());
    result.round_simulations.push_back(round_simulations);
    result.acceptance_rates.push_back(round_acceptance);
    result.ess_by_round.push_back(1.0 / inverse_ess);

    std::cerr << "[Forward bank ABC-SMC] Round 0: eps="
              << (use_informed_round0 ? std::to_string(initial_epsilon) : "inf")
              << "  acceptance=" << round_acceptance
              << "  sims=" << round_simulations << "  proposals=" << attempts
              << "  bank_size=" << bank_size
              << "  initial_proposal="
              << (initial_proposal
                      ? "particle_cloud"
                      : (use_initial_box_rejection
                             ? "uniform_box_fixed_epsilon"
                             : (use_initial_box ? "uniform_box" : "prior")))
              << "  estimator=indicator_bank_average\n";
    if (on_round_end) {
      on_round_end(0, result.particles_by_round.back(),
                   result.distances_by_round.back());
    }
    if (use_informed_round0 && round_acceptance < min_acceptance_rate) {
      std::cerr << "[Forward bank ABC-SMC] Early stop after informed round 0: "
                << "acceptance " << round_acceptance << " < "
                << min_acceptance_rate << '\n';
      return result;
    }
  }

  double active_eps_quantile = eps_quantile;
  bool eps_quantile_switched = false;
  for (int round = 1; round < max_rounds; ++round) {
    const auto round_start = std::chrono::steady_clock::now();
    const double epsilon =
        util::quantile(result.distances_by_round.back(), active_eps_quantile);
    if (!std::isfinite(epsilon)) {
      throw std::runtime_error(
          "Forward bank ABC-SMC produced a non-finite tolerance.");
    }
    result.epsilons.push_back(epsilon);
    result.epsilon_quantiles_by_round.push_back(active_eps_quantile);

    const std::vector<Particle> previous = particles;
    MVNKernel kernel = MVNKernel::from_particles(previous, R);
    std::vector<double> previous_weights(static_cast<std::size_t>(n_particles));
    for (int i = 0; i < n_particles; ++i) {
      previous_weights[static_cast<std::size_t>(i)] =
          previous[static_cast<std::size_t>(i)].weight;
    }
    std::discrete_distribution<int> resample(previous_weights.begin(),
                                             previous_weights.end());

    int accepted = 0;
    int attempts = 0;
    int round_simulations = 0;
    const int max_attempts = n_particles * max_attempts_per_particle;
    std::vector<double> theta_star(static_cast<std::size_t>(R));
    std::vector<double> round_distances;
    std::vector<double> round_scores;
    round_distances.reserve(static_cast<std::size_t>(n_particles));
    round_scores.reserve(static_cast<std::size_t>(n_particles));

    while (accepted < n_particles) {
      if (attempts >= max_attempts) {
        throw std::runtime_error(
            "Forward bank ABC-SMC round " + std::to_string(round) +
            ": exceeded max attempts.");
      }
      const int remaining = n_particles - accepted;
      const int desired_batch =
          std::max(remaining, std::min(bank_threads, n_particles));
      const int batch_n = std::min(desired_batch, max_attempts - attempts);

      std::vector<std::vector<double>> theta_batch;
      theta_batch.reserve(static_cast<std::size_t>(batch_n));
      std::vector<std::uint64_t> sim_seeds;
      sim_seeds.reserve(static_cast<std::size_t>(batch_n) *
                        static_cast<std::size_t>(bank_size));
      for (int b = 0; b < batch_n; ++b) {
        const int parent = resample(gen);
        kernel.mvn_sample(gen,
                          previous[static_cast<std::size_t>(parent)].theta,
                          theta_star);
        ++attempts;
        if (!config.in_support(theta_star)) {
          continue;
        }
        theta_batch.push_back(theta_star);
        for (int j = 0; j < bank_size; ++j) {
          sim_seeds.push_back(seed_dist(gen));
        }
      }
      if (theta_batch.empty()) {
        continue;
      }

      std::vector<RejectionBankEvaluation> evaluations;
      evaluate_banks(theta_batch, sim_seeds, epsilon, evaluations);
      round_simulations += static_cast<int>(theta_batch.size()) * bank_size;

      for (std::size_t i = 0;
           i < theta_batch.size() && accepted < n_particles; ++i) {
        const auto &evaluation = evaluations[i];
        if (!(evaluation.likelihood_score > 0.0)) {
          continue;
        }

        const auto &theta = theta_batch[i];
        double proposal_density = 0.0;
        for (int j = 0; j < n_particles; ++j) {
          const auto &parent = previous[static_cast<std::size_t>(j)];
          proposal_density +=
              parent.weight * std::exp(kernel.log_pdf(theta, parent.theta));
        }
        const double raw_weight = forward_bank_importance_weight(
            evaluation.likelihood_score, config.log_prior(theta),
            proposal_density);

        auto &particle = particles[static_cast<std::size_t>(accepted)];
        particle.theta = theta;
        particle.weight = raw_weight;
        round_distances.push_back(evaluation.representative_distance);
        round_scores.push_back(evaluation.likelihood_score);
        ++accepted;
      }
    }

    double weight_sum = 0.0;
    for (const auto &particle : particles) {
      weight_sum += particle.weight;
    }
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
      throw std::runtime_error(
          "Forward bank ABC-SMC produced invalid particle weights.");
    }
    for (auto &particle : particles) {
      particle.weight /= weight_sum;
    }

    double inverse_ess = 0.0;
    for (const auto &particle : particles) {
      inverse_ess += particle.weight * particle.weight;
    }
    const double ess = 1.0 / inverse_ess;
    const double acceptance_rate =
        static_cast<double>(n_particles) / static_cast<double>(attempts);
    result.total_simulations += round_simulations;
    result.particles_by_round.push_back(particles);
    result.distances_by_round.push_back(std::move(round_distances));
    result.likelihood_scores_by_round.push_back(std::move(round_scores));
    result.round_times_seconds.push_back(std::chrono::duration<double>(
        std::chrono::steady_clock::now() - round_start).count());
    result.round_simulations.push_back(round_simulations);
    result.acceptance_rates.push_back(acceptance_rate);
    result.ess_by_round.push_back(ess);

    std::cerr << "[Forward bank ABC-SMC] Round " << round
              << ": eps=" << epsilon
              << "  acceptance=" << acceptance_rate << "  ESS=" << ess
              << "  sims=" << round_simulations
              << "  proposals=" << attempts
              << "  bank_size=" << bank_size << '\n';
    if (on_round_end) {
      on_round_end(round, result.particles_by_round.back(),
                   result.distances_by_round.back());
    }

    if (acceptance_rate < min_acceptance_rate) {
      std::cerr << "[Forward bank ABC-SMC] Early stop after round "
                << round << ": acceptance " << acceptance_rate << " < "
                << min_acceptance_rate << '\n';
      break;
    }
    if (use_eps_quantile_switch && !eps_quantile_switched &&
        round >= eps_quantile_switch_min_round &&
        acceptance_rate < eps_quantile_switch_acceptance) {
      active_eps_quantile = eps_quantile_after_switch;
      eps_quantile_switched = true;
      std::cerr << "[Forward bank ABC-SMC] Tolerance quantile switch after "
                << "round " << round << ": acceptance " << acceptance_rate
                << " < " << eps_quantile_switch_acceptance
                << "; q=" << active_eps_quantile << " from round "
                << (round + 1) << " onward\n";
    }
  }

  return result;
}

// Tolerance statistic used to set the next tolerance (median over particles).
enum class BankThresholdRule {
  DistanceMedian,          // forward ABC-SMC: mean squared distance of accepted bank elements
  RhoWeightedAcceptedMean, // tilted ABC-SMC: eq. (distance-choice)
};

struct BankRoundResult;

struct BankABCSMCConfig {
  int n_particles = 0;
  int n_rounds = 0;
  int bank_size = 0;
  int n_threads = 1;
  int eval_batch_size = 0;
  int obs_dim = 2;
  int data_length = 0;
  std::uint64_t seed = 42ULL;
  double h0 = 0.0;
  double c_selected = 0.01; // tilting scale tau^2 (squared; paper's tau = sqrt)
  int cap_factor = 50;      // max proposals per round = cap_factor * n_particles (0 = unlimited)
  double min_acceptance = 0.015; // stop after a completed round below this rate
  BankThresholdRule threshold_rule = BankThresholdRule::DistanceMedian;
  bool parameter_guidance = false; // free-energy lookahead proposal
  std::vector<UniformPrior> initial_proposal_box;
  double initial_proposal_prior_mix = 0.05;
  std::shared_ptr<const LogitParticleCloudProposal> initial_particle_proposal;
  std::function<void(const BankRoundResult &)> round_callback;
};

// Per-particle bank statistics. The tilting quantities (ess, free_energy,
// max_rho, rho_accepted_distance2) are computed whenever a tilting scale is
// calibrated, also for forward runs, and are NaN otherwise.
struct BankParticleStats {
  double rb_score = nan(); // full-bank likelihood estimate, eq. (full-bank-estimator)
  double distance2 = nan();
  double ess = nan();
  double free_energy = nan();
  double max_rho = nan();
  // rho-weighted mean squared distance over accepted bank elements:
  //   sum_j rho_j I_j q_j / sum_j rho_j I_j   (NaN when no bank element passes)
  double rho_accepted_distance2 = nan();
  double weight = 0.0;
};

struct BankRoundSummary {
  int round = 0;
  double h = nan();
  double h_next = nan();
  double particle_ess = nan();
  double round_wall_seconds = nan();
  std::vector<double> posterior_mean;
  std::vector<double> posterior_sd;
  double bank_weighted_median_ess = nan();
  double bank_weighted_median_free_energy = nan();
  int n_proposed = 0;
  double acceptance_rate = nan();
  bool parameter_guidance_active = false;
  double parameter_guide_relative_ess = 1.0;
  std::uint64_t round_paths = 0;
  std::uint64_t cumulative_paths = 0;
};

struct BankRoundResult {
  std::vector<Particle> particles;
  std::vector<BankParticleStats> stats;
  BankRoundSummary summary;
};

struct BankABCSMCResult {
  std::vector<BankRoundResult> rounds;
  std::string stop_reason = "max_rounds";
  int incomplete_round_proposals = 0;
  int incomplete_round_accepted = 0;
  double incomplete_round_wall_seconds = 0.0;
};

inline double logsumexp(const std::vector<double> &x) {
  const double m = *std::max_element(x.begin(), x.end());
  double s = 0.0;
  for (double v : x) {
    s += std::exp(v - m);
  }
  return m + std::log(s);
}

inline std::vector<double> normalize_logweights(const std::vector<double> &logw) {
  const double lse = logsumexp(logw);
  std::vector<double> w(logw.size(), 0.0);
  for (std::size_t i = 0; i < logw.size(); ++i) {
    w[i] = std::exp(logw[i] - lse);
  }
  return w;
}

inline double ess_from_particle_weights(const std::vector<double> &w) {
  double s = 0.0;
  for (double wi : w) {
    s += wi * wi;
  }
  return 1.0 / s;
}

inline std::vector<double> weighted_mean_theta(const std::vector<Particle> &particles,
                                               int R) {
  std::vector<double> mu(static_cast<std::size_t>(R), 0.0);
  for (const auto &p : particles) {
    for (int k = 0; k < R; ++k) {
      mu[static_cast<std::size_t>(k)] += p.weight * p.theta[static_cast<std::size_t>(k)];
    }
  }
  return mu;
}

inline std::vector<double> weighted_sd_theta(const std::vector<Particle> &particles,
                                             const std::vector<double> &mu,
                                             int R) {
  std::vector<double> var(static_cast<std::size_t>(R), 0.0);
  for (const auto &p : particles) {
    for (int k = 0; k < R; ++k) {
      const double d = p.theta[static_cast<std::size_t>(k)] - mu[static_cast<std::size_t>(k)];
      var[static_cast<std::size_t>(k)] += p.weight * d * d;
    }
  }
  for (double &v : var) {
    v = std::sqrt(std::max(v, 0.0));
  }
  return var;
}

inline std::vector<int> systematic_resample(const std::vector<double> &w,
                                            std::mt19937_64 &gen, int n) {
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const double u0 = u01(gen) / static_cast<double>(n);
  std::vector<double> cdf(w.size(), 0.0);
  std::partial_sum(w.begin(), w.end(), cdf.begin());
  std::vector<int> out(static_cast<std::size_t>(n), 0);
  int j = 0;
  for (int i = 0; i < n; ++i) {
    const double u = u0 + static_cast<double>(i) / static_cast<double>(n);
    while (j + 1 < static_cast<int>(cdf.size()) && u > cdf[static_cast<std::size_t>(j)]) {
      ++j;
    }
    out[static_cast<std::size_t>(i)] = j;
  }
  return out;
}

inline void draw_proposals(std::mt19937_64 &gen, const ParamConfig &config,
                           const std::vector<Particle> *prev_particles,
                           std::vector<Particle> &particles) {
  const int R = static_cast<int>(config.random_idx.size());
  std::vector<double> theta_star(static_cast<std::size_t>(R), 0.0);
  if (!prev_particles) {
    for (auto &p : particles) {
      p.theta.assign(static_cast<std::size_t>(R), 0.0);
      config.sample_random(gen, p.theta);
      p.weight = 1.0 / static_cast<double>(particles.size());
    }
    return;
  }

  MVNKernel kernel = MVNKernel::from_particles(*prev_particles, R);
  std::vector<double> prev_w(prev_particles->size(), 0.0);
  for (std::size_t i = 0; i < prev_particles->size(); ++i) {
    prev_w[i] = (*prev_particles)[i].weight;
  }
  const auto idx = systematic_resample(prev_w, gen, static_cast<int>(particles.size()));
  for (std::size_t i = 0; i < particles.size(); ++i) {
    while (true) {
      kernel.mvn_sample(gen, (*prev_particles)[static_cast<std::size_t>(idx[i])].theta, theta_star);
      if (config.in_support(theta_star)) {
        particles[i].theta = theta_star;
        particles[i].weight = 0.0;
        break;
      }
    }
  }
}

inline double mixture_log_q(const std::vector<double> &theta,
                            const std::vector<Particle> &prev_particles) {
  const int R = static_cast<int>(theta.size());
  MVNKernel kernel = MVNKernel::from_particles(prev_particles, R);
  std::vector<double> terms(prev_particles.size(), -std::numeric_limits<double>::infinity());
  for (std::size_t j = 0; j < prev_particles.size(); ++j) {
    terms[j] = std::log(prev_particles[j].weight) + kernel.log_pdf(theta, prev_particles[j].theta);
  }
  return logsumexp(terms);
}

inline void draw_initial_proposals(
    std::mt19937_64 &gen, const ParamConfig &config,
    const std::vector<UniformPrior> &box, double prior_mix,
    std::vector<Particle> &particles) {
  std::bernoulli_distribution draw_prior(prior_mix);
  const std::size_t R = config.random_idx.size();
  for (auto &p : particles) {
    p.theta.assign(R, 0.0);
    if (draw_prior(gen)) {
      config.sample_random(gen, p.theta);
    } else {
      for (std::size_t k = 0; k < R; ++k) {
        p.theta[k] = box[k].sample(gen);
      }
    }
    p.weight = 0.0;
  }
}

inline double initial_proposal_log_q(
    const std::vector<double> &theta, const ParamConfig &config,
    const std::vector<UniformPrior> &box, double prior_mix) {
  std::vector<double> terms;
  terms.reserve(2);
  if (prior_mix > 0.0) {
    terms.push_back(std::log(prior_mix) + config.log_prior(theta));
  }
  bool in_box = theta.size() == box.size();
  double log_box = 0.0;
  for (std::size_t k = 0; in_box && k < box.size(); ++k) {
    if (!box[k].contains(theta[k])) {
      in_box = false;
    } else {
      log_box += box[k].log_pdf(theta[k]);
    }
  }
  if (in_box && prior_mix < 1.0) {
    terms.push_back(std::log1p(-prior_mix) + log_box);
  }
  return terms.empty() ? -std::numeric_limits<double>::infinity()
                       : logsumexp(terms);
}

// Lookahead ancestor weights, eq. (lookahead-ancestor-weights):
//   a_i ∝ w_i * Zhat_i = w_i * exp(-(F_i - F_min)),  F_i = -log Zhat_i.
// relative_ess is reported as a diagnostic: (sum_i w_i g_i)^2 / sum_i w_i g_i^2.
inline std::vector<double> lookahead_ancestor_weights(
    const std::vector<Particle> &particles,
    const std::vector<double> &free_energy,
    double &relative_ess) {
  if (particles.empty() || particles.size() != free_energy.size()) {
    throw std::runtime_error(
        "lookahead_ancestor_weights: inconsistent particle data");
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
  relative_ess =
      (first > 0.0 && second > 0.0) ? (first * first / second) : 0.0;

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

// Squared-distance statistic whose median over particles is the next squared
// tolerance. RhoWeightedAcceptedMean falls back to distance2 for particles
// whose bank has no accepted element.
inline double threshold_distance2(const std::vector<BankParticleStats> &stats,
                                  BankThresholdRule rule) {
  std::vector<double> distances;
  distances.reserve(stats.size());
  for (const auto &st : stats) {
    const double d2 = (rule == BankThresholdRule::RhoWeightedAcceptedMean &&
                       std::isfinite(st.rho_accepted_distance2) &&
                       st.rho_accepted_distance2 >= 0.0)
                          ? st.rho_accepted_distance2
                          : st.distance2;
    if (std::isfinite(d2) && d2 >= 0.0) {
      distances.push_back(d2);
    }
  }
  if (distances.empty()) {
    return nan();
  }
  const std::vector<double> weights(distances.size(), 1.0);
  return weighted_quantile(distances, weights, 0.5);
}

inline double choose_next_h(const std::vector<BankParticleStats> &stats,
                            double current_h, BankThresholdRule rule) {
  const double distance2 = threshold_distance2(stats, rule);
  const double proposed_h = std::sqrt(std::max(distance2, 1e-12));
  return (proposed_h < current_h) ? proposed_h
                                  : std::max(0.9 * current_h, 1e-12);
}

inline double mean_of(const std::vector<double> &x) {
  if (x.empty()) {
    return nan();
  }
  double s = 0.0;
  for (double v : x) {
    s += v;
  }
  return s / static_cast<double>(x.size());
}

// Tilted bank weights rho_j ∝ exp(-q_j / (2 tau^2)), with tau2 = tau^2, and
// logZ = log((1/P) sum_j exp(-q_j / (2 tau^2))).
struct TiltedBankWeights {
  std::vector<double> rho;
  double logZ = nan();
  double rho_sq = nan();
  double min_q = nan();
  double max_rho = nan();
};

inline TiltedBankWeights make_tilted_bank_weights(const std::vector<double> &q,
                                                  double tau2) {
  TiltedBankWeights out;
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

// rho-weighted mean squared distance over accepted bank elements. NaN when no
// bank element passes; callers fall back to their own distance statistic.
inline double rho_weighted_accepted_distance2(const std::vector<double> &q,
                                              const std::vector<double> &rho,
                                              double h2) {
  if (q.size() != rho.size() || !std::isfinite(h2)) {
    return nan();
  }
  double num = 0.0;
  double den = 0.0;
  for (std::size_t j = 0; j < q.size(); ++j) {
    if (q[j] < h2) {
      num += rho[j] * q[j];
      den += rho[j];
    }
  }
  return (den > 0.0) ? (num / den) : nan();
}

// Bank ESS, free energy -log Zhat, largest tilt weight and the tilted
// tolerance statistic.
inline void add_tilting_diagnostics(BankParticleStats &st,
                                    const std::vector<double> &q, double tau2,
                                    double h2) {
  if (q.empty() || !(tau2 > 0.0)) {
    return;
  }
  const auto tw = make_tilted_bank_weights(q, tau2);
  st.ess = 1.0 / tw.rho_sq;
  st.rho_accepted_distance2 = rho_weighted_accepted_distance2(q, tw.rho, h2);
  st.free_energy = -tw.logZ;
  st.max_rho = tw.max_rho;
}

inline std::string format_vector_brief(const std::vector<double> &x,
                                       std::size_t max_items = 3) {
  std::ostringstream ss;
  ss << "[";
  for (std::size_t i = 0; i < x.size() && i < max_items; ++i) {
    if (i > 0) {
      ss << ", ";
    }
    ss << x[i];
  }
  if (x.size() > max_items) {
    ss << ", ...";
  }
  ss << "]";
  return ss.str();
}

inline Matrix row_block(const Matrix &x, std::size_t row0, std::size_t nrows) {
  Matrix out(nrows, x.cols);
  for (std::size_t i = 0; i < nrows; ++i) {
    for (std::size_t j = 0; j < x.cols; ++j) {
      out(i, j) = x(row0 + i, j);
    }
  }
  return out;
}

// Rejection (0-1) kernel: rb_score = fraction of the P bank trajectories with
// squared distance < h^2, the full-bank estimate of p(accept | theta, h).
inline BankParticleStats bank_forward_rejection(const Matrix &z_bank,
                                                const CalibrationData &cal,
                                                double h,
                                                double tau2) {
  BankParticleStats st;
  const auto q = euclidean_q_rows(z_bank, cal.z_obs);
  const int P = static_cast<int>(q.size());
  const double h2 = h * h;
  int n_accepted = 0;
  double sum_q_accepted = 0.0;
  for (std::size_t i = 0; i < q.size(); ++i) {
    if (q[i] < h2) {
      ++n_accepted;
      sum_q_accepted += q[i];
    }
  }
  st.rb_score = static_cast<double>(n_accepted) / static_cast<double>(P);
  st.distance2 = (n_accepted > 0)
                     ? sum_q_accepted / static_cast<double>(n_accepted)
                     : mean_of(q);
  add_tilting_diagnostics(st, q, tau2, h2);
  return st;
}

// Bank ABC-SMC with the full-bank likelihood estimator. Each round proposes
// parameters until n_particles have a positive likelihood estimate (or the
// proposal cap is reached). With cfg.parameter_guidance the proposal uses the
// lookahead ancestor weights; cfg.threshold_rule selects the tolerance update.
template <typename SimulatePathFn, typename SummarizeBatchFn>
BankABCSMCResult guided_abc_smc(const ParamConfig &config,
                                const CalibrationData &cal,
                                const BankABCSMCConfig &cfg,
                                SimulatePathFn simulate_path,
                                SummarizeBatchFn summarize_batch) {
  if (cfg.n_particles <= 0 || cfg.n_rounds <= 0 || cfg.bank_size <= 0) {
    throw std::runtime_error("guided_abc_smc: invalid sizes");
  }
  const int R = static_cast<int>(config.random_idx.size());
  if (!cfg.initial_proposal_box.empty() && cfg.initial_particle_proposal) {
    throw std::runtime_error(
        "guided_abc_smc: choose either an initial box or particle cloud");
  }
  if ((cfg.parameter_guidance ||
       cfg.threshold_rule == BankThresholdRule::RhoWeightedAcceptedMean) &&
      !(cfg.c_selected > 0.0)) {
    throw std::runtime_error(
        "guided_abc_smc: tilting needs a calibrated scale (c_selected > 0)");
  }
  if (!cfg.initial_proposal_box.empty()) {
    if (static_cast<int>(cfg.initial_proposal_box.size()) != R ||
        cfg.initial_proposal_prior_mix < 0.0 ||
        cfg.initial_proposal_prior_mix > 1.0) {
      throw std::runtime_error(
          "guided_abc_smc: invalid initial proposal box or prior mixture");
    }
    for (int k = 0; k < R; ++k) {
      const auto &box = cfg.initial_proposal_box[static_cast<std::size_t>(k)];
      const auto &prior = config.prior[static_cast<std::size_t>(k)];
      if (!(box.hi > box.lo) || box.lo < prior.lo || box.hi > prior.hi) {
        throw std::runtime_error(
            "guided_abc_smc: initial proposal box must lie inside the prior");
      }
    }
  }
  std::mt19937_64 gen(cfg.seed);
  std::uniform_int_distribution<std::uint64_t> seed_dist;

  BankABCSMCResult out;
  out.rounds.reserve(static_cast<std::size_t>(cfg.n_rounds));
  std::vector<Particle> prev_particles;
  std::vector<double> prev_free_energy;
  double h = cfg.h0;
  // Tilting scale tau^2. Without a calibrated scale (c_selected <= 0, as for
  // Hodgkin--Huxley) the tilting diagnostics stay NaN.
  const double tau2 = cfg.c_selected;
  std::uint64_t cumulative_paths = 0;

  for (int r = 0; r < cfg.n_rounds; ++r) {
    const auto round_wall_start = std::chrono::steady_clock::now();
    const bool informed_initial_this_round =
        r == 0 && (!cfg.initial_proposal_box.empty() ||
                   static_cast<bool>(cfg.initial_particle_proposal));
    bool parameter_guidance_active = false;
    double parameter_guide_relative_ess = 1.0;
    std::vector<Particle> parameter_guided_prev;
    const std::vector<Particle> *proposal_particles =
        prev_particles.empty() ? nullptr : &prev_particles;
    if (cfg.parameter_guidance && !prev_particles.empty()) {
      const auto weights = lookahead_ancestor_weights(
          prev_particles, prev_free_energy, parameter_guide_relative_ess);
      parameter_guided_prev = prev_particles;
      for (std::size_t i = 0; i < parameter_guided_prev.size(); ++i) {
        parameter_guided_prev[i].weight = weights[i];
      }
      proposal_particles = &parameter_guided_prev;
      parameter_guidance_active = true;
    }
    std::uint64_t round_bank_evals = 0;
    // Simulate banks for a pre-drawn batch and fill out_stats.
    auto eval_proposals = [&](const std::vector<Particle> &batch,
                              std::vector<BankParticleStats> &out_stats) {
      const int B = static_cast<int>(batch.size());
      out_stats.resize(static_cast<std::size_t>(B));
      const int inner = (cfg.eval_batch_size > 0) ? cfg.eval_batch_size : B;
      for (int i0 = 0; i0 < B; i0 += inner) {
        const int bp = std::min(inner, B - i0);
        Tensor3f all_x;
        all_x.n = static_cast<std::size_t>(bp) * static_cast<std::size_t>(cfg.bank_size);
        all_x.d = static_cast<std::size_t>(cfg.obs_dim);
        all_x.l = static_cast<std::size_t>(cfg.data_length);
        all_x.data.assign(all_x.n * all_x.d * all_x.l, 0.0f);
        std::vector<std::uint64_t> sim_seeds(all_x.n, 0ULL);
        for (auto &s : sim_seeds) s = seed_dist(gen);
        const int nw = std::max(1, std::min(cfg.n_threads, bp));
        std::atomic<int> next_i{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(nw));
        for (int w = 0; w < nw; ++w) {
          workers.emplace_back([&, i0, bp]() {
            std::vector<double> tf(config.theta_fixed.size(), 0.0);
            while (true) {
              const int li = next_i.fetch_add(1, std::memory_order_relaxed);
              if (li >= bp) break;
              const int gi = i0 + li;
              config.fill_full(batch[static_cast<std::size_t>(gi)].theta, tf);
              for (int j = 0; j < cfg.bank_size; ++j) {
                const std::size_t br =
                    static_cast<std::size_t>(li) * static_cast<std::size_t>(cfg.bank_size) +
                    static_cast<std::size_t>(j);
                const auto traj = simulate_path(tf, sim_seeds[br]);
                const std::size_t base = br * all_x.d * all_x.l;
                for (std::size_t d = 0; d < all_x.d; ++d)
                  for (std::size_t t = 0; t < all_x.l; ++t)
                    all_x.data[base + d * all_x.l + t] =
                        static_cast<float>(traj[d * all_x.l + t]);
              }
            }
          });
        }
        for (auto &th : workers) th.join();
        round_bank_evals += static_cast<std::uint64_t>(bp);
        Matrix s_all = summarize_batch(std::move(all_x));
        Matrix z_all = whiten_rows(s_all, cal.mu_ref, cal.chol);
        for (int li = 0; li < bp; ++li) {
          const int gi = i0 + li;
          Matrix z_bank = row_block(z_all,
              static_cast<std::size_t>(li) * static_cast<std::size_t>(cfg.bank_size),
              static_cast<std::size_t>(cfg.bank_size));
          out_stats[static_cast<std::size_t>(gi)] =
              bank_forward_rejection(z_bank, cal, h, tau2);
        }
      }
    };

    // Propose in batches of N until N have a positive likelihood estimate or
    // cap_factor * N proposals are exhausted.
    std::vector<Particle> candidates;
    std::vector<BankParticleStats> cand_stats;
    int total_proposed = 0;
    const int max_proposals = (cfg.cap_factor > 0)
                                  ? cfg.cap_factor * cfg.n_particles
                                  : std::numeric_limits<int>::max();
    candidates.reserve(static_cast<std::size_t>(cfg.n_particles));
    cand_stats.reserve(static_cast<std::size_t>(cfg.n_particles));
    while (static_cast<int>(candidates.size()) < cfg.n_particles &&
           total_proposed < max_proposals) {
      const int batch_n = std::min(cfg.n_particles, max_proposals - total_proposed);
      std::vector<Particle> batch(static_cast<std::size_t>(batch_n));
      if (informed_initial_this_round) {
        if (cfg.initial_particle_proposal) {
          for (auto &particle : batch) {
            cfg.initial_particle_proposal->sample(gen, particle.theta);
            particle.weight = 0.0;
          }
        } else {
          draw_initial_proposals(gen, config, cfg.initial_proposal_box,
                                 cfg.initial_proposal_prior_mix, batch);
        }
      } else {
        draw_proposals(gen, config, proposal_particles, batch);
      }
      std::vector<BankParticleStats> bstats;
      eval_proposals(batch, bstats);
      for (int i = 0; i < batch_n; ++i) {
        if (bstats[static_cast<std::size_t>(i)].rb_score > 0.0) {
          candidates.push_back(batch[static_cast<std::size_t>(i)]);
          cand_stats.push_back(bstats[static_cast<std::size_t>(i)]);
          if (static_cast<int>(candidates.size()) >= cfg.n_particles) break;
        }
      }
      total_proposed += batch_n;
    }
    const int n_accepted = static_cast<int>(candidates.size());
    if (n_accepted < cfg.n_particles) {
      const double cap_wall_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - round_wall_start).count();
      const double incomplete_acceptance =
          total_proposed > 0
              ? static_cast<double>(n_accepted) /
                    static_cast<double>(total_proposed)
              : 0.0;
      const bool acceptance_stop =
          cfg.min_acceptance > 0.0 &&
          incomplete_acceptance < cfg.min_acceptance;
      out.stop_reason = acceptance_stop ? "acceptance" : "proposal_cap";
      out.incomplete_round_proposals = total_proposed;
      out.incomplete_round_accepted = n_accepted;
      out.incomplete_round_wall_seconds = cap_wall_seconds;
      std::cout << "  [stop] cap hit with " << n_accepted
                << " survivors after " << total_proposed
                << " proposals (acceptance=" << incomplete_acceptance
                << ") in " << cap_wall_seconds
                << "s; stop_reason=" << out.stop_reason
                << ", discarding round and stopping.\n"
                << std::flush;
      break;
    }

    auto proposal_log_q = [&](const std::vector<double> &theta) {
      if (informed_initial_this_round) {
        if (cfg.initial_particle_proposal) {
          return cfg.initial_particle_proposal->log_pdf(theta);
        }
        return initial_proposal_log_q(
            theta, config, cfg.initial_proposal_box,
            cfg.initial_proposal_prior_mix);
      }
      return proposal_particles == nullptr
                 ? config.log_prior(theta)
                 : mixture_log_q(theta, *proposal_particles);
    };

    // Importance weights, eq. (lookahead-complete-weight-unnormalized).
    std::vector<Particle> particles = std::move(candidates);
    std::vector<BankParticleStats> stats = std::move(cand_stats);
    std::vector<double> logw(static_cast<std::size_t>(cfg.n_particles), 0.0);
    for (int i = 0; i < cfg.n_particles; ++i) {
      const auto &theta = particles[static_cast<std::size_t>(i)].theta;
      logw[static_cast<std::size_t>(i)] =
          std::log(std::max(stats[static_cast<std::size_t>(i)].rb_score, 1e-300)) +
          config.log_prior(theta) - proposal_log_q(theta);
    }
    const std::vector<double> w = normalize_logweights(logw);
    for (int i = 0; i < cfg.n_particles; ++i) {
      particles[static_cast<std::size_t>(i)].weight = w[static_cast<std::size_t>(i)];
      stats[static_cast<std::size_t>(i)].weight = w[static_cast<std::size_t>(i)];
    }

    BankRoundSummary summary;
    summary.round = r;
    summary.h = h;
    summary.particle_ess = ess_from_particle_weights(w);
    summary.parameter_guidance_active = parameter_guidance_active;
    summary.parameter_guide_relative_ess = parameter_guide_relative_ess;
    summary.h_next = choose_next_h(stats, h, cfg.threshold_rule);
    summary.n_proposed = total_proposed;
    summary.acceptance_rate = total_proposed > 0
        ? double(n_accepted) / double(total_proposed) : nan();
    summary.posterior_mean = weighted_mean_theta(particles, R);
    summary.posterior_sd = weighted_sd_theta(particles, summary.posterior_mean, R);
    std::vector<double> ess_col, free_energy_col;
    ess_col.reserve(stats.size());
    free_energy_col.reserve(stats.size());
    for (const auto &st : stats) {
      ess_col.push_back(st.ess);
      free_energy_col.push_back(st.free_energy);
    }
    summary.bank_weighted_median_ess = weighted_median(ess_col, w);
    summary.bank_weighted_median_free_energy = weighted_median(free_energy_col, w);
    summary.round_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - round_wall_start).count();
    summary.round_paths =
        round_bank_evals * static_cast<std::uint64_t>(cfg.bank_size);
    cumulative_paths += summary.round_paths;
    summary.cumulative_paths = cumulative_paths;

    BankRoundResult round;
    round.particles = particles;
    round.stats = stats;
    round.summary = summary;
    out.rounds.push_back(round);
    if (cfg.round_callback) {
      cfg.round_callback(out.rounds.back());
    }
    std::cout << "round " << (r + 1) << "/" << cfg.n_rounds
              << " h=" << summary.h
              << " ess=" << summary.particle_ess
              << " acceptance=" << summary.acceptance_rate
              << " wall_s=" << summary.round_wall_seconds
              << " post_mean=" << format_vector_brief(summary.posterior_mean)
              << "\n"
              << std::flush;
    if (cfg.min_acceptance > 0.0 &&
        std::isfinite(summary.acceptance_rate) &&
        summary.acceptance_rate < cfg.min_acceptance) {
      out.stop_reason = "acceptance";
      std::cout << "  [stop] acceptance " << summary.acceptance_rate
                << " < " << cfg.min_acceptance << "\n"
                << std::flush;
      break;
    }
    prev_particles = particles;
    prev_free_energy.resize(stats.size());
    for (std::size_t i = 0; i < stats.size(); ++i) {
      prev_free_energy[i] = stats[i].free_energy;
    }
    h = summary.h_next;
  }

  return out;
}

} // namespace abc
