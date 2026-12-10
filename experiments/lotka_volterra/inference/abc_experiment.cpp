#include "abc/neural_summary.hpp"
#include "abc/abc_smc.hpp"
#include "helpers.hpp"
#include "lv_common.hpp"
#include "sim/milstein_lv.hpp"
#include "utilities.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using util::splitmix64;

std::vector<double> load_observed_csv(const std::string &path,
                                      int n_intervals) {
  const std::size_t L_expected = static_cast<std::size_t>(n_intervals + 1);
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed-data CSV: " + path);
  }

  std::string line;
  std::getline(f, line); // header
  std::vector<double> prey;
  std::vector<double> pred;
  prey.reserve(L_expected);
  pred.reserve(L_expected);

  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    const std::size_t p0 = line.find(',');
    const std::size_t p1 =
        (p0 == std::string::npos) ? std::string::npos : line.find(',', p0 + 1);
    if (p0 == std::string::npos || p1 == std::string::npos) {
      throw std::runtime_error("Malformed observed-data CSV line: " + line);
    }
    const std::size_t p2 = line.find(',', p1 + 1);
    const double x1 = std::stod(line.substr(p0 + 1, p1 - p0 - 1));
    const double x2 = (p2 == std::string::npos)
                          ? std::stod(line.substr(p1 + 1))
                          : std::stod(line.substr(p1 + 1, p2 - p1 - 1));
    prey.push_back(x1);
    pred.push_back(x2);
  }

  if (prey.size() != L_expected || pred.size() != L_expected) {
    throw std::runtime_error(
        "Observed CSV has wrong number of rows. Expected " +
        std::to_string(L_expected) + ", got " + std::to_string(prey.size()) +
        ".");
  }

  std::vector<double> traj(2 * L_expected);
  for (std::size_t i = 0; i < L_expected; ++i) {
    traj[0 * L_expected + i] = prey[i];
    traj[1 * L_expected + i] = pred[i];
  }
  return traj;
}

void write_particles_csv(const std::string &path,
                         const abc::InferenceResult &result) {
  expu::ensure_parent_dir(path);

  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open particles CSV for writing: " +
                             path);
  }

  f << "round,particle,theta1,theta2,theta3,weight\n";
  for (std::size_t r = 0; r < result.rounds.size(); ++r) {
    const auto &round_particles = result.rounds[r].particles;
    for (std::size_t i = 0; i < round_particles.size(); ++i) {
      const auto &p = round_particles[i];
      f << r << "," << i << "," << p.inferred_parameters[0] << "," << p.inferred_parameters[1] << ","
        << p.inferred_parameters[2] << "," << p.weight << "\n";
    }
  }
}

void write_run_summary_csv(const std::string &path, const std::string &method,
                           const std::string &mode, int A, uint64_t seed,
                           int bank_size, int bank_threads,
                           const abc::InferenceResult &result,
                           const std::vector<double> &wmean) {
  expu::ensure_parent_dir(path);

  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open run-summary CSV for writing: " +
                             path);
  }

  f << "method,mode,A,seed,bank_size,bank_threads,likelihood_estimator,"
       "tolerance_distance,rounds_completed,total_sims,"
       "post_mean_theta1,post_mean_theta2,post_mean_theta3\n";
  f << method << "," << mode << "," << A << "," << seed << ","
    << bank_size << "," << bank_threads << "," << "indicator_bank_average"
    << "," << "mean_passing_bank_distance" << ","
    << result.rounds.size() << "," << result.total_simulations
    << "," << wmean[0] << "," << wmean[1] << "," << wmean[2] << "\n";
}

void write_round_metrics_csv(const std::string &path,
                             const abc::InferenceResult &result) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round metrics CSV for writing: " +
                             path);
  }
  f << "round,epsilon,time_seconds,n_simulations,n_accepted,acceptance,ess\n";
  for (std::size_t r = 0; r < result.rounds.size(); ++r) {
    const std::size_t n_acc = result.rounds[r].stats.size();
    const int n_sim = (r < result.rounds.size())
                          ? result.rounds[r].summary.round_simulations
                          : static_cast<int>(n_acc);
    const double acc = (r < result.rounds.size())
                           ? result.rounds[r].summary.acceptance_rate
                           : ((n_sim > 0) ? (double(n_acc) / double(n_sim))
                                          : 0.0);
    const double ess =
        (r < result.rounds.size()) ? result.rounds[r].summary.particle_ess : 0.0;
    f << r << "," << result.rounds[r].summary.threshold << "," << result.rounds[r].summary.round_wall_seconds
      << "," << n_sim << "," << n_acc << "," << acc << "," << ess << "\n";
  }
}


void write_round_checkpoint(const std::string &path, int round,
                            const std::vector<abc::Particle> &particles,
                            const std::vector<double> &distances) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round checkpoint: " + path);
  }
  f << "round,particle,theta1,theta2,theta3,weight,distance\n";
  for (std::size_t i = 0; i < particles.size(); ++i) {
    const auto &p = particles[i];
    f << round << "," << i << "," << p.inferred_parameters[0] << "," << p.inferred_parameters[1]
      << "," << p.inferred_parameters[2] << "," << p.weight << "," << distances[i]
      << "\n";
  }
}

void print_usage() {
  std::cerr
      << "Usage: abc_experiment --method <em|stranglt|ltlt|kickdriftkick|milstein> "
         "--observed_csv <path> --nn_model <path> "
         "[--A <int>] [--T <float>] [--obs_dt <float>] [--rounds <int>] "
         "[--particles <int>] [--seed <u64>] "
         "[--bank_size <int>] [--bank_threads <int>] "
         "[--proposal_cap_factor <int>] "
         "[--eps_quantile <float>] "
         "[--initial_epsilon <float>] "
         "[--levy_p <int>] [--results_dir <path>]\n";
}

// The summary network was trained on log1p of the (clipped, nonnegative)
// trajectory.
std::vector<double> preprocess_nn_input(const std::vector<double> &traj) {
  constexpr double clip_input_max = 1e20;
  std::vector<double> out(traj.size());
  for (std::size_t i = 0; i < traj.size(); ++i) {
    double v = traj[i];
    if (!std::isfinite(v) || v < 0.0) {
      v = 0.0;
    }
    if (v > clip_input_max) {
      v = clip_input_max;
    }
    out[i] = std::log1p(v);
  }
  return out;
}

} // namespace

int main(int argc, char **argv) {
  std::string method;
  int A = 1000;
  double total_time = 100.0;
  double obs_dt = 1.0;
  int max_rounds = 15;
  int n_particles = 1000;
  uint64_t seed = 42;
  int bank_size = 1;
  int bank_threads = 1;
  int proposal_cap_factor = 10000;
  double eps_quantile = 0.5;
  double initial_epsilon = std::numeric_limits<double>::infinity();
  int levy_p = 30;
  std::string observed_csv;
  std::string results_dir = "data/abc_results";
  std::string nn_model;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--method" && i + 1 < argc) {
      method = argv[++i];
    } else if (arg == "--A" && i + 1 < argc) {
      A = std::stoi(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--obs_dt" && i + 1 < argc) {
      obs_dt = std::stod(argv[++i]);
    } else if (arg == "--rounds" && i + 1 < argc) {
      max_rounds = std::stoi(argv[++i]);
    } else if (arg == "--particles" && i + 1 < argc) {
      n_particles = std::stoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--bank_size" && i + 1 < argc) {
      bank_size = std::stoi(argv[++i]);
    } else if (arg == "--bank_threads" && i + 1 < argc) {
      bank_threads = std::stoi(argv[++i]);
    } else if (arg == "--proposal_cap_factor" && i + 1 < argc) {
      proposal_cap_factor = std::stoi(argv[++i]);
    } else if (arg == "--eps_quantile" && i + 1 < argc) {
      eps_quantile = std::stod(argv[++i]);
    } else if (arg == "--initial_epsilon" && i + 1 < argc) {
      initial_epsilon = std::stod(argv[++i]);
    } else if (arg == "--levy_p" && i + 1 < argc) {
      levy_p = std::stoi(argv[++i]);
    } else if (arg == "--observed_csv" && i + 1 < argc) {
      observed_csv = argv[++i];
    } else if (arg == "--results_dir" && i + 1 < argc) {
      results_dir = argv[++i];
    } else if (arg == "--nn_model" && i + 1 < argc) {
      nn_model = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (method != "em" && method != "stranglt" && method != "ltlt" &&
      method != "kickdriftkick" && method != "milstein") {
    throw std::runtime_error(
        "method must be one of: em, stranglt, ltlt, kickdriftkick, milstein");
  }
  if (observed_csv.empty() || nn_model.empty()) {
    throw std::runtime_error("--observed_csv and --nn_model are required");
  }
  if (A <= 0) {
    throw std::runtime_error("A must be > 0");
  }
  if (bank_size <= 0 || bank_threads <= 0) {
    throw std::runtime_error("bank_size and bank_threads must be > 0");
  }
  if (proposal_cap_factor <= 0) {
    throw std::runtime_error("proposal_cap_factor must be > 0");
  }
  if (!(eps_quantile > 0.0 && eps_quantile < 1.0)) {
    throw std::runtime_error("eps_quantile must be in (0,1)");
  }
  if (levy_p <= 0) {
    throw std::runtime_error("levy_p must be > 0");
  }
  if (total_time <= 0.0 || obs_dt <= 0.0) {
    throw std::runtime_error("T and obs_dt must be > 0");
  }

  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  const std::array<double, 2> x0 = {100.0, 100.0};

  const std::vector<double> theta_true = {0.5, 0.0025, 0.3};

  std::function<std::vector<double>(const double *, uint64_t, int)>
      simulate_with_method;
  if (method == "em") {
    simulate_with_method = [&](const double *theta, uint64_t sim_seed,
                               int A_level) {
      return lv_common::simulate_em(theta, sim_seed, A_level, total_time, obs_dt, x0);
    };
  } else if (method == "milstein") {
    simulate_with_method = [&](const double *theta, uint64_t sim_seed,
                               int A_level) {
      return sim::solve_lv_milstein_full(theta, x0, total_time, obs_dt, A_level,
                                         sim_seed, levy_p);
    };
  } else if (method == "stranglt") {
    simulate_with_method = [&](const double *theta, uint64_t sim_seed,
                               int A_level) {
      return lv_common::simulate_stranglt(theta, sim_seed, A_level, total_time, obs_dt,
                                  x0);
    };
  } else if (method == "kickdriftkick") {
    simulate_with_method = [&](const double *theta, uint64_t sim_seed,
                               int A_level) {
      return lv_common::simulate_noise_drift_noise(theta, sim_seed, A_level, total_time,
                                       obs_dt, x0);
    };
  } else {
    simulate_with_method = [&](const double *theta, uint64_t sim_seed,
                               int A_level) {
      return lv_common::simulate_ltlt(theta, sim_seed, A_level, total_time, obs_dt,
                              x0);
    };
  }

  const auto traj_obs = load_observed_csv(observed_csv, n_intervals);

#ifndef USE_TORCH
  throw std::runtime_error(
      "abc_experiment requires building with -DUSE_TORCH=ON (libtorch)");
#else
  abc::NeuralSummary nn_summary;
  nn_summary.load(nn_model, 2, n_intervals + 1);
  auto summarize = [&](const std::vector<double> &traj) {
    return nn_summary(preprocess_nn_input(traj));
  };
  const auto s_obs = summarize(traj_obs);

  abc::ParamConfig config;
  config.parameter_template.resize(theta_true.size());
  for (std::size_t k = 0; k < theta_true.size(); ++k)
    config.parameter_template[k] = theta_true[k];
  config.inferred_indices = {0, 1, 2};
  config.prior = {
      abc::UniformPrior{0.1, 1.0},
      abc::UniformPrior{0.0005, 0.01},
      abc::UniformPrior{0.05, 0.8},
  };



  auto simulate = [&](const double *theta, uint64_t sim_seed) {
    return simulate_with_method(theta, sim_seed, A);
  };

  const std::string bank_suffix =
      (bank_size > 1) ? ("_P" + std::to_string(bank_size)) : "";
  const std::string mode = "nn"; // learned summaries
  const std::string run_tag = method + "_" + mode + "_A" + std::to_string(A) +
                              bank_suffix + "_seed" + std::to_string(seed);
  const std::string checkpoint_dir = results_dir + "/" + run_tag + "_checkpoints";
  auto on_round_end = [&](int round,
                          const std::vector<abc::Particle> &round_particles,
                          const std::vector<double> &round_distances) {
    write_round_checkpoint(checkpoint_dir + "/round_" +
                               std::to_string(round) + "_particles.csv",
                           round, round_particles, round_distances);
  };

  abc::ABCSMCConfig inference_settings;
  inference_settings.maximum_rounds = max_rounds;
  inference_settings.number_of_particles = n_particles;
  inference_settings.seed = splitmix64(seed ^ 0x1234ULL);
  inference_settings.max_attempts_per_particle = proposal_cap_factor;
  inference_settings.quantile = eps_quantile;
  inference_settings.minimum_acceptance_rate = 0.015;
  inference_settings.simulations_per_parameter = bank_size;
  inference_settings.number_of_threads = bank_threads;
  inference_settings.initial_threshold = initial_epsilon;
  inference_settings.round_callback = [&](const abc::RoundResult &round) {
    std::vector<double> distances;
    for (const auto &stats : round.stats) distances.push_back(std::sqrt(stats.mean_accepted_squared_distance));
    on_round_end(round.summary.round, round.particles, distances);
  };
  const auto result = abc::forward_abc_smc(config, s_obs, inference_settings, simulate, summarize, expu::euclidean_distance);

  const std::size_t last_round = result.rounds.size() - 1;
  const auto &post = result.rounds.back().particles;

  std::vector<double> wmean(3, 0.0);
  for (const auto &p : post) {
    for (int k = 0; k < 3; ++k) {
      wmean[k] += p.weight * p.inferred_parameters[k];
    }
  }

  const std::string particles_csv =
      results_dir + "/" + run_tag + "_particles.csv";
  const std::string summary_csv = results_dir + "/" + run_tag + "_summary.csv";
  const std::string rounds_csv = results_dir + "/" + run_tag + "_rounds.csv";
  write_particles_csv(particles_csv, result);
  write_run_summary_csv(summary_csv, method, mode, A, seed, bank_size,
                        bank_threads, result, wmean);
  write_round_metrics_csv(rounds_csv, result);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "method=" << method << " mode=" << mode << " A=" << A
            << " bank_size=" << bank_size
            << " bank_threads=" << bank_threads
            << " rounds_completed=" << (last_round + 1)
            << " total_sims=" << result.total_simulations << "\n";
  std::cout << "true_theta: [" << theta_true[0] << ", " << theta_true[1] << ", "
            << theta_true[2] << "]\n";
  std::cout << "posterior_weighted_mean: [" << wmean[0] << ", " << wmean[1]
            << ", " << wmean[2] << "]\n";
  std::cout << "observed_csv=" << observed_csv << "\n";
  std::cout << "saved_particles_csv=" << particles_csv << "\n";
  std::cout << "saved_summary_csv=" << summary_csv << "\n";
  std::cout << "saved_rounds_csv=" << rounds_csv << "\n";
  std::cout << "initial_proposal="
            << "prior"

            << " initial_epsilon=" << initial_epsilon
            << "\n";
  std::cout << "saved_checkpoints_dir=" << checkpoint_dir << "\n";
  std::cout << "proposal_cap_factor=" << proposal_cap_factor
            << " eps_quantile=" << eps_quantile << "\n";
  return 0;
#endif
}
