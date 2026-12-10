#include "abc/neural_summary.hpp"
#include "abc/abc_smc.hpp"
#include "nfkb_common.hpp"
#include "helpers.hpp"
#include "sim/models/nfkb.hpp"
#include "utilities.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using NF = sim::NFkB;
using nfkb_common::splitmix64;
constexpr int kObsDim = 11;

// Root-mean-square difference of the summaries.
double rms_distance(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) {
    throw std::runtime_error("rms_distance: size mismatch");
  }
  if (a.empty()) {
    return 0.0;
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double z = a[i] - b[i];
    sum += z * z;
  }
  return std::sqrt(sum / static_cast<double>(a.size()));
}


void write_particles_csv(const std::string &path,
                         const abc::InferenceResult &result,
                         const abc::ParamConfig &config) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open particles CSV for writing: " +
                             path);
  }
  f << "round,particle,TNFKB,kc1a,c5a,kbA20,dose,weight\n";
  for (std::size_t r = 0; r < result.rounds.size(); ++r) {
    const auto &round_particles = result.rounds[r].particles;
    for (std::size_t i = 0; i < round_particles.size(); ++i) {
      const auto &p = round_particles[i];
      Eigen::VectorXd full_parameters(config.parameter_template.size());
      config.fill_full(p.inferred_parameters, full_parameters);
      f << r << "," << i << "," << full_parameters[0] << "," << full_parameters[1] << ","
        << full_parameters[2] << "," << full_parameters[3] << "," << full_parameters[4] << ","
        << p.weight << "\n";
    }
  }
}

void write_round_particles_csv(const std::string &path, int round,
                               const std::vector<abc::Particle> &particles,
                               const abc::ParamConfig &config) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round particles CSV for writing: " +
                             path);
  }
  f << "round,particle,TNFKB,kc1a,c5a,kbA20,dose,weight\n";
  for (std::size_t i = 0; i < particles.size(); ++i) {
    const auto &p = particles[i];
    Eigen::VectorXd full_parameters(config.parameter_template.size());
    config.fill_full(p.inferred_parameters, full_parameters);
    f << round << "," << i << "," << full_parameters[0] << "," << full_parameters[1] << ","
      << full_parameters[2] << "," << full_parameters[3] << "," << full_parameters[4] << ","
      << p.weight << "\n";
  }
}

void append_round_progress_csv(const std::string &path, int round,
                               const std::vector<double> &distances) {
  const bool exists = static_cast<bool>(std::ifstream(path));
  expu::ensure_parent_dir(path);
  std::ofstream f(path, std::ios::app);
  if (!f) {
    throw std::runtime_error("Could not open round progress CSV for writing: " +
                             path);
  }
  if (!exists) {
    f << "round,n_accepted,dist_min,dist_q50,dist_mean,dist_max\n";
  }
  if (distances.empty()) {
    f << round << ",0,0,0,0,0\n";
    return;
  }
  double dmin = distances[0], dmax = distances[0], dsum = 0.0;
  for (double d : distances) {
    dmin = std::min(dmin, d);
    dmax = std::max(dmax, d);
    dsum += d;
  }
  const double dmean = dsum / static_cast<double>(distances.size());
  const double dq50 = util::quantile(distances, 0.5);
  f << round << "," << distances.size() << "," << dmin << "," << dq50 << ","
    << dmean << "," << dmax << "\n";
}

void write_run_summary_csv(const std::string &path, const std::string &method,
                           const std::string &mode,
                           const std::string &obs_mode, int A, double omega,
                           uint64_t seed, int bank_size, int bank_threads,
                           const abc::InferenceResult &result,
                           const std::vector<double> &wmean) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open run-summary CSV for writing: " +
                             path);
  }
  f << "method,mode,obs,A,omega,seed,bank_size,bank_threads,"
       "likelihood_estimator,tolerance_distance,rounds_completed,total_sims,"
       "post_mean_TNFKB,post_"
       "mean_kc1a,post_mean_c5a,post_mean_kbA20,post_mean_dose\n";
  f << method << "," << mode << "," << obs_mode << "," << A << "," << omega
    << "," << seed
    << "," << bank_size << "," << bank_threads
    << "," << "indicator_bank_average" << "," << "mean_passing_bank_distance"
    << "," << result.rounds.size() << ","
    << result.total_simulations << "," << wmean[0] << "," << wmean[1] << ","
    << wmean[2] << "," << wmean[3] << "," << wmean[4] << "\n";
}

void write_round_metrics_csv(const std::string &path,
                             const abc::InferenceResult &result) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round-metrics CSV for writing: " +
                             path);
  }
  f << "round,epsilon,epsilon_quantile,time_seconds,n_simulations,n_accepted,"
       "acceptance,ess\n";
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
    const double epsilon_quantile =
        result.quantile;
    f << r << "," << result.rounds[r].summary.threshold << "," << epsilon_quantile << ","
      << result.rounds[r].summary.round_wall_seconds
      << "," << n_sim << "," << n_acc << "," << acc << "," << ess << "\n";
  }
}

void print_usage() {
  std::cerr << "Usage: nfkb_abc_experiment --method <em|kickdriftkick> "
               "--observed_csv <path> --nn_model <path> "
               "[--A <int>] [--T <float>] [--n_obs <int>] [--omega <float>] "
               "[--rounds <int>] [--particles <int>] [--seed <u64>] "
               "[--bank_size <int>] [--bank_threads <int>] "
               "[--eps_quantile <float>] "
               "[--min_acceptance <float>] [--proposal_cap_factor <int>] "
               "[--initial_epsilon <float>] "
               "[--results_dir <path>] "
               "[--prior_kc1a_lo <float>] [--prior_kc1a_hi <float>] "
               "[--prior_c5a_lo <float>] [--prior_c5a_hi <float>] "
               "[--prior_kbA20_lo <float>] [--prior_kbA20_hi <float>] "
               "[--prior_dose_lo <float>] [--prior_dose_hi <float>]\n";
}

} // namespace

// NF-kB with species 0..10 observed exactly at n_obs times on [0,T] and
// learned summaries; infers (kc1a, c5a, kbA20, dose) with TNFKB fixed.
int main(int argc, char **argv) {
  std::string method;
  int A = 200;
  double total_time = 200.0;
  int n_obs = 41;
  double omega = NF::get_omega();
  int max_rounds = 15;
  int n_particles = 1000;
  uint64_t seed = 42ULL;
  int bank_size = 1;
  int bank_threads = 1;
  double eps_quantile = 0.5;
  double min_acceptance = 0.015;
  int proposal_cap_factor = 100;
  double initial_epsilon = std::numeric_limits<double>::infinity();
  std::string observed_csv;
  std::string results_dir = "data/nfkb_abc_results";
  std::string nn_model;

  // (TNFKB, kc1a, c5a, kbA20, dose); TNFKB is held at its true value.
  const std::vector<double> theta_true = {0.08, 0.074, 2.2e-5, 0.0018, 1.0};
  double prior_kc1a_lo = 0.01, prior_kc1a_hi = 0.3;
  double prior_c5a_lo = 1e-5, prior_c5a_hi = 4e-4;
  double prior_kbA20_lo = 0.0005, prior_kbA20_hi = 0.005;
  double prior_dose_lo = 0.3, prior_dose_hi = 1.8;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--method" && i + 1 < argc) {
      method = argv[++i];
    } else if (arg == "--A" && i + 1 < argc) {
      A = std::stoi(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--n_obs" && i + 1 < argc) {
      n_obs = std::stoi(argv[++i]);
    } else if (arg == "--omega" && i + 1 < argc) {
      omega = std::stod(argv[++i]);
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
    } else if (arg == "--eps_quantile" && i + 1 < argc) {
      eps_quantile = std::stod(argv[++i]);
    } else if (arg == "--min_acceptance" && i + 1 < argc) {
      min_acceptance = std::stod(argv[++i]);
    } else if (arg == "--proposal_cap_factor" && i + 1 < argc) {
      proposal_cap_factor = std::stoi(argv[++i]);
    } else if (arg == "--initial_epsilon" && i + 1 < argc) {
      initial_epsilon = std::stod(argv[++i]);
    } else if (arg == "--observed_csv" && i + 1 < argc) {
      observed_csv = argv[++i];
    } else if (arg == "--results_dir" && i + 1 < argc) {
      results_dir = argv[++i];
    } else if (arg == "--nn_model" && i + 1 < argc) {
      nn_model = argv[++i];
    } else if (arg == "--prior_kc1a_lo" && i + 1 < argc) {
      prior_kc1a_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_kc1a_hi" && i + 1 < argc) {
      prior_kc1a_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_c5a_lo" && i + 1 < argc) {
      prior_c5a_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_c5a_hi" && i + 1 < argc) {
      prior_c5a_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_kbA20_lo" && i + 1 < argc) {
      prior_kbA20_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_kbA20_hi" && i + 1 < argc) {
      prior_kbA20_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_dose_lo" && i + 1 < argc) {
      prior_dose_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_dose_hi" && i + 1 < argc) {
      prior_dose_hi = std::stod(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (method != "em" && method != "kickdriftkick") {
    throw std::runtime_error("method must be one of: em, kickdriftkick");
  }
  if (observed_csv.empty() || nn_model.empty()) {
    throw std::runtime_error("--observed_csv and --nn_model are required");
  }
  if (A <= 0 || max_rounds <= 0 || n_particles <= 0) {
    throw std::runtime_error("A, rounds, particles must be > 0");
  }
  if (bank_size <= 0 || bank_threads <= 0) {
    throw std::runtime_error("bank_size and bank_threads must be > 0");
  }
  if (!(total_time > 0.0) || n_obs < 2) {
    throw std::runtime_error("T must be > 0 and n_obs >= 2");
  }
  if (!(omega > 0.0)) {
    throw std::runtime_error("omega must be > 0");
  }
  if (!(eps_quantile > 0.0 && eps_quantile < 1.0)) {
    throw std::runtime_error("eps_quantile must satisfy 0 < q < 1");
  }
  if (!(min_acceptance >= 0.0)) {
    throw std::runtime_error("min_acceptance must be >= 0");
  }
  if (proposal_cap_factor <= 0) {
    throw std::runtime_error("proposal_cap_factor must be > 0");
  }
  const double obs_dt = total_time / static_cast<double>(n_obs - 1);
  NF::set_omega(omega);

  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  if (n_intervals + 1 != n_obs) {
    throw std::runtime_error("n_obs does not divide [0,T] evenly.");
  }
  const auto y_obs = nfkb_common::read_full11_observed_csv(observed_csv);
  if (y_obs.size() != static_cast<std::size_t>(kObsDim * n_obs)) {
    throw std::runtime_error("Observed CSV does not have n_obs rows");
  }
#ifndef USE_TORCH
  throw std::runtime_error(
      "nfkb_abc_experiment requires building with -DUSE_TORCH=ON (libtorch)");
#else
  abc::NeuralSummary nn_summary;
  nn_summary.load(nn_model, kObsDim, n_intervals + 1);

  abc::ParamConfig config;
  config.parameter_template.resize(theta_true.size());
  for (std::size_t k = 0; k < theta_true.size(); ++k)
    config.parameter_template[k] = theta_true[k];
  config.inferred_indices = {1, 2, 3, 4};
  config.prior = {
      abc::UniformPrior{prior_kc1a_lo, prior_kc1a_hi},
      abc::UniformPrior{prior_c5a_lo, prior_c5a_hi},
      abc::UniformPrior{prior_kbA20_lo, prior_kbA20_hi},
      abc::UniformPrior{prior_dose_lo, prior_dose_hi},
  };



  const auto simulate_path = (method == "em")
                                 ? &nfkb_common::simulate_em
                                 : &nfkb_common::simulate_noise_drift_noise;
  auto simulate = [&](const double *theta, uint64_t sim_seed) {
    return simulate_path(theta, sim_seed, A, total_time, obs_dt);
  };
  auto summary = [&](const std::vector<double> &y) { return nn_summary(y); };

  const auto s_obs = summary(y_obs);

  const std::string mode = "nn", obs_mode = "full11";
  const std::string bank_suffix =
      (bank_size > 1) ? ("_P" + std::to_string(bank_size)) : "";
  const std::string run_tag = "nfkb_" + method + "_" + mode + "_" + obs_mode +
                              "_A" + std::to_string(A) + bank_suffix +
                              "_seed" + std::to_string(seed);
  const std::string checkpoint_dir =
      results_dir + "/" + run_tag + "_checkpoints";
  const std::string checkpoint_progress_csv = checkpoint_dir + "/progress.csv";

  auto on_round_end = [&](int round, const std::vector<abc::Particle> &particles,
                          const std::vector<double> &distances) {
    const std::string round_particles_csv =
        checkpoint_dir + "/round_" + std::to_string(round) + "_particles.csv";
    write_round_particles_csv(round_particles_csv, round, particles, config);
    append_round_progress_csv(checkpoint_progress_csv, round, distances);
  };

  abc::ABCSMCConfig inference_settings;
  inference_settings.maximum_rounds = max_rounds;
  inference_settings.number_of_particles = n_particles;
  inference_settings.seed = splitmix64(seed ^ 0x6FA3191DULL);
  inference_settings.max_attempts_per_particle = proposal_cap_factor;
  inference_settings.quantile = eps_quantile;
  inference_settings.minimum_acceptance_rate = min_acceptance;
  inference_settings.simulations_per_parameter = bank_size;
  inference_settings.number_of_threads = bank_threads;
  inference_settings.initial_threshold = initial_epsilon;
  inference_settings.round_callback = [&](const abc::RoundResult &round) {
    std::vector<double> distances;
    for (const auto &stats : round.stats) distances.push_back(std::sqrt(stats.mean_accepted_squared_distance));
    on_round_end(round.summary.round, round.particles, distances);
  };
  const auto result = abc::forward_abc_smc(config, s_obs, inference_settings, simulate, summary, rms_distance);

  const auto &post = result.rounds.back().particles;
  std::vector<double> wmean(5, 0.0);
  Eigen::VectorXd full_parameters(config.parameter_template.size());
  for (const auto &p : post) {
    config.fill_full(p.inferred_parameters, full_parameters);
    for (int k = 0; k < 5; ++k) {
      wmean[k] += p.weight * full_parameters[k];
    }
  }

  const std::string particles_csv =
      results_dir + "/" + run_tag + "_particles.csv";
  const std::string summary_csv = results_dir + "/" + run_tag + "_summary.csv";
  const std::string rounds_csv = results_dir + "/" + run_tag + "_rounds.csv";
  write_particles_csv(particles_csv, result, config);
  write_run_summary_csv(summary_csv, method, mode, obs_mode, A, omega, seed,
                        bank_size, bank_threads, result,
                        wmean);
  write_round_metrics_csv(rounds_csv, result);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "method=" << method << " mode=" << mode << " obs=" << obs_mode
            << " A=" << A
            << " omega=" << omega
            << " bank_size=" << bank_size
            << " bank_threads=" << bank_threads
            << " rounds_completed=" << result.rounds.size()
            << " total_sims=" << result.total_simulations << "\n";
  std::cout << "posterior_weighted_mean=[TNFKB=" << wmean[0]
            << ", kc1a=" << wmean[1] << ", c5a=" << wmean[2]
            << ", kbA20=" << wmean[3] << ", dose=" << wmean[4] << "]\n";
  std::cout << "observed_csv=" << observed_csv << "\n";
  std::cout << "saved_particles_csv=" << particles_csv << "\n";
  std::cout << "saved_summary_csv=" << summary_csv << "\n";
  std::cout << "saved_rounds_csv=" << rounds_csv << "\n";
  std::cout << "saved_checkpoints_dir=" << checkpoint_dir << "\n";
  std::cout << "eps_quantile=" << eps_quantile

            << " min_acceptance=" << min_acceptance << "\n";
  std::cout << "initial_proposal="
            << "prior"

            << " initial_epsilon=" << initial_epsilon
            << " proposal_cap_factor=" << proposal_cap_factor << "\n";
  return 0;
#endif
}
