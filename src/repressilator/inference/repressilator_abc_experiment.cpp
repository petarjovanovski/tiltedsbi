#include "rep_common.hpp"
#include "abc/bank_abc_smc.hpp"
#include "exp/common.hpp"
#include "utilities.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using util::splitmix64;

// Observed CSV: t, the six observed species (yM1,yP1,yM2,yP2,yM3,yP3), then
// latent columns, which are ignored.
std::vector<double> load_observed_csv(const std::string &path,
                                      int n_intervals) {
  const std::size_t L_expected = static_cast<std::size_t>(n_intervals + 1);
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed-data CSV: " + path);
  }
  std::string line;
  std::getline(f, line);
  std::vector<std::vector<double>> cols(6);
  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    std::vector<std::size_t> p;
    p.push_back(line.find(','));
    while (p.back() != std::string::npos && p.size() < 7) {
      p.push_back(line.find(',', p.back() + 1));
    }
    if (p.size() < 7 || p[5] == std::string::npos) {
      throw std::runtime_error("Malformed observed CSV line: " + line);
    }
    for (int d = 0; d < 6; ++d) {
      cols[d].push_back(std::stod(line.substr(p[d] + 1, p[d + 1] - p[d] - 1)));
    }
  }
  for (const auto &c : cols) {
    if (c.size() != L_expected) {
      throw std::runtime_error("Observed CSV has wrong number of rows.");
    }
  }
  std::vector<double> y(6 * L_expected);
  for (int d = 0; d < 6; ++d) {
    for (std::size_t i = 0; i < L_expected; ++i) {
      y[d * L_expected + i] = cols[d][i];
    }
  }
  return y;
}

void write_particles_csv(const std::string &path,
                         const abc::ParamConfig &config,
                         const abc::ABCSMCResult &result) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open particles CSV for writing: " +
                             path);
  }
  f << "round,particle,alpha0,alpha,K,n,beta,gamma,weight\n";
  std::vector<double> theta_full;
  for (std::size_t r = 0; r < result.particles_by_round.size(); ++r) {
    const auto &round_particles = result.particles_by_round[r];
    for (std::size_t i = 0; i < round_particles.size(); ++i) {
      const auto &p = round_particles[i];
      config.fill_full(p.theta, theta_full);
      f << r << "," << i << "," << theta_full[0] << "," << theta_full[1] << ","
        << theta_full[2] << "," << theta_full[3] << "," << theta_full[4] << ","
        << theta_full[5] << "," << p.weight << "\n";
    }
  }
}

void write_run_summary_csv(const std::string &path, const std::string &method,
                           const std::string &mode,
                           const std::string &obs_mode,
                           const std::string &infer_mode, int A, uint64_t seed,
                           int bank_size, int bank_threads,
                           const abc::ABCSMCResult &result,
                           const std::vector<double> &wmean_full) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open run-summary CSV for writing: " +
                             path);
  }
  f << "method,mode,obs,infer,A,seed,bank_size,bank_threads,"
       "likelihood_estimator,tolerance_distance,rounds_completed,total_sims,"
       "post_mean_alpha0,"
       "post_mean_alpha,post_mean_K,post_mean_n,post_mean_beta,post_mean_"
       "gamma\n";
  f << method << "," << mode << "," << obs_mode << "," << infer_mode << ","
    << A << "," << seed << "," << bank_size << "," << bank_threads << ","
    << result.likelihood_estimator << "," << result.tolerance_distance << ","
    << result.particles_by_round.size() << "," << result.total_simulations << ","
    << wmean_full[0] << "," << wmean_full[1]
    << "," << wmean_full[2] << "," << wmean_full[3] << "," << wmean_full[4]
    << "," << wmean_full[5] << "\n";
}

void write_round_metrics_csv(const std::string &path,
                             const abc::ABCSMCResult &result) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round metrics CSV for writing: " +
                             path);
  }
  f << "round,epsilon,epsilon_quantile,time_seconds,n_simulations,n_accepted,"
       "acceptance,ess\n";
  for (std::size_t r = 0; r < result.particles_by_round.size(); ++r) {
    const std::size_t n_acc = result.distances_by_round[r].size();
    const int n_sim = (r < result.round_simulations.size())
                          ? result.round_simulations[r]
                          : static_cast<int>(n_acc);
    const double acc = (r < result.acceptance_rates.size())
                           ? result.acceptance_rates[r]
                           : ((n_sim > 0) ? (double(n_acc) / double(n_sim))
                                          : 0.0);
    const double ess =
        (r < result.ess_by_round.size()) ? result.ess_by_round[r] : 0.0;
    const double epsilon_quantile =
        (r < result.epsilon_quantiles_by_round.size())
            ? result.epsilon_quantiles_by_round[r]
            : std::numeric_limits<double>::quiet_NaN();
    f << r << "," << result.epsilons[r] << "," << epsilon_quantile << ","
      << result.round_times_seconds[r] << "," << n_sim << "," << n_acc << ","
      << acc << "," << ess << "\n";
  }
}

std::vector<double> parse_csv_doubles(const std::string &text) {
  std::vector<double> values;
  std::stringstream stream(text);
  std::string field;
  while (std::getline(stream, field, ',')) {
    if (field.empty()) {
      throw std::runtime_error("Empty value in comma-separated argument");
    }
    values.push_back(std::stod(field));
  }
  return values;
}

void write_round_checkpoint(const std::string &path, int round,
                            const abc::ParamConfig &config,
                            const std::vector<abc::Particle> &particles,
                            const std::vector<double> &distances) {
  expu::ensure_parent_dir(path);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open round checkpoint: " + path);
  }
  f << "round,particle,alpha0,alpha,K,n,beta,gamma,weight,distance\n";
  std::vector<double> theta_full;
  for (std::size_t i = 0; i < particles.size(); ++i) {
    const auto &p = particles[i];
    config.fill_full(p.theta, theta_full);
    f << round << "," << i << "," << theta_full[0] << "," << theta_full[1]
      << "," << theta_full[2] << "," << theta_full[3] << ","
      << theta_full[4] << "," << theta_full[5] << "," << p.weight << ","
      << distances[i] << "\n";
  }
}

void print_usage() {
  std::cerr
      << "Usage: repressilator_abc_experiment --method <em|split> "
         "--observed_csv <path> --nn_model <path> "
         "[--A <int>] [--T <float>] [--obs_dt <float>] [--rounds <int>] "
         "[--particles <int>] [--bank_size <int>] [--bank_threads <int>] "
         "[--proposal_cap_factor <int>] [--eps_quantile <float>] "
         "[--eps_quantile_after_switch <float>] "
         "[--eps_quantile_switch_acceptance <float>] "
         "[--eps_quantile_switch_min_round <int>] "
         "[--initial_particles_csv <path>] [--initial_epsilon <float>] "
         "[--initial_proposal_prior_mix <float>] "
         "[--initial_proposal_max_centers <int>] "
         "[--initial_box_lo <csv>] [--initial_box_hi <csv>] "
         "[--seed <u64>] [--results_dir <path>] "
         "[--alpha0 <float>] [--alpha <float>] [--K <float>] [--n <float>] "
         "[--beta <float>] [--gamma <float>] "
         "[--M10 <float>] [--P10 <float>] [--M20 <float>] [--P20 <float>] "
         "[--M30 <float>] [--P30 <float>] "
         "[--prior_alpha0_lo <float>] [--prior_alpha0_hi <float>] "
         "[--prior_alpha_lo <float>] [--prior_alpha_hi <float>] "
         "[--prior_n_lo <float>] [--prior_n_hi <float>] "
         "[--prior_beta_lo <float>] [--prior_beta_hi <float>]\n";
}

} // namespace

// Fully observed repressilator (all six species, no measurement noise) with
// learned summaries; infers (alpha0, alpha, n, beta) with K and gamma fixed.
int main(int argc, char **argv) {
  std::string method;
  int A = 1000;
  double total_time = 100.0;
  double obs_dt = 2.0;
  int max_rounds = 15;
  int n_particles = 1000;
  int bank_size = 1;
  int bank_threads = 1;
  int proposal_cap_factor = 10000;
  double eps_quantile = 0.5;
  double eps_quantile_after_switch =
      std::numeric_limits<double>::quiet_NaN();
  double eps_quantile_switch_acceptance = -1.0;
  int eps_quantile_switch_min_round = 0;
  std::string initial_particles_csv;
  double initial_epsilon = std::numeric_limits<double>::quiet_NaN();
  double initial_proposal_prior_mix = 0.05;
  int initial_proposal_max_centers = 2000;
  std::string initial_box_lo_raw;
  std::string initial_box_hi_raw;
  uint64_t seed = 42ULL;
  std::string observed_csv;
  std::string results_dir = "data/repressilator_abc_results";
  std::string nn_model;

  double alpha0 = 1.0, alpha = 1000.0, K = 20.0, n_h = 2.0, beta = 5.0,
         gamma = 1.0;
  double prior_alpha0_lo = 0.0, prior_alpha0_hi = 10.0;
  double prior_alpha_lo = 500.0, prior_alpha_hi = 2500.0;
  double prior_n_lo = 0.0, prior_n_hi = 10.0;
  double prior_beta_lo = 0.0, prior_beta_hi = 20.0;

  double M10 = 0.0, P10 = 40.0, M20 = 0.0, P20 = 20.0, M30 = 0.0, P30 = 60.0;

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
    } else if (arg == "--bank_size" && i + 1 < argc) {
      bank_size = std::stoi(argv[++i]);
    } else if (arg == "--bank_threads" && i + 1 < argc) {
      bank_threads = std::stoi(argv[++i]);
    } else if (arg == "--proposal_cap_factor" && i + 1 < argc) {
      proposal_cap_factor = std::stoi(argv[++i]);
    } else if (arg == "--eps_quantile" && i + 1 < argc) {
      eps_quantile = std::stod(argv[++i]);
    } else if (arg == "--eps_quantile_after_switch" && i + 1 < argc) {
      eps_quantile_after_switch = std::stod(argv[++i]);
    } else if (arg == "--eps_quantile_switch_acceptance" && i + 1 < argc) {
      eps_quantile_switch_acceptance = std::stod(argv[++i]);
    } else if (arg == "--eps_quantile_switch_min_round" && i + 1 < argc) {
      eps_quantile_switch_min_round = std::stoi(argv[++i]);
    } else if (arg == "--initial_particles_csv" && i + 1 < argc) {
      initial_particles_csv = argv[++i];
    } else if (arg == "--initial_epsilon" && i + 1 < argc) {
      initial_epsilon = std::stod(argv[++i]);
    } else if (arg == "--initial_proposal_prior_mix" && i + 1 < argc) {
      initial_proposal_prior_mix = std::stod(argv[++i]);
    } else if (arg == "--initial_proposal_max_centers" && i + 1 < argc) {
      initial_proposal_max_centers = std::stoi(argv[++i]);
    } else if (arg == "--initial_box_lo" && i + 1 < argc) {
      initial_box_lo_raw = argv[++i];
    } else if (arg == "--initial_box_hi" && i + 1 < argc) {
      initial_box_hi_raw = argv[++i];
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--observed_csv" && i + 1 < argc) {
      observed_csv = argv[++i];
    } else if (arg == "--results_dir" && i + 1 < argc) {
      results_dir = argv[++i];
    } else if (arg == "--nn_model" && i + 1 < argc) {
      nn_model = argv[++i];
    } else if (arg == "--alpha0" && i + 1 < argc) {
      alpha0 = std::stod(argv[++i]);
    } else if (arg == "--alpha" && i + 1 < argc) {
      alpha = std::stod(argv[++i]);
    } else if (arg == "--K" && i + 1 < argc) {
      K = std::stod(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_h = std::stod(argv[++i]);
    } else if (arg == "--beta" && i + 1 < argc) {
      beta = std::stod(argv[++i]);
    } else if (arg == "--gamma" && i + 1 < argc) {
      gamma = std::stod(argv[++i]);
    } else if (arg == "--M10" && i + 1 < argc) {
      M10 = std::stod(argv[++i]);
    } else if (arg == "--P10" && i + 1 < argc) {
      P10 = std::stod(argv[++i]);
    } else if (arg == "--M20" && i + 1 < argc) {
      M20 = std::stod(argv[++i]);
    } else if (arg == "--P20" && i + 1 < argc) {
      P20 = std::stod(argv[++i]);
    } else if (arg == "--M30" && i + 1 < argc) {
      M30 = std::stod(argv[++i]);
    } else if (arg == "--P30" && i + 1 < argc) {
      P30 = std::stod(argv[++i]);
    } else if (arg == "--prior_alpha0_lo" && i + 1 < argc) {
      prior_alpha0_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_alpha0_hi" && i + 1 < argc) {
      prior_alpha0_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_alpha_lo" && i + 1 < argc) {
      prior_alpha_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_alpha_hi" && i + 1 < argc) {
      prior_alpha_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_n_lo" && i + 1 < argc) {
      prior_n_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_n_hi" && i + 1 < argc) {
      prior_n_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_beta_lo" && i + 1 < argc) {
      prior_beta_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_beta_hi" && i + 1 < argc) {
      prior_beta_hi = std::stod(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (method != "em" && method != "split") {
    throw std::runtime_error("method must be one of: em, split");
  }
  if (observed_csv.empty() || nn_model.empty()) {
    throw std::runtime_error("--observed_csv and --nn_model are required");
  }
  if (A <= 0 || max_rounds <= 0 || n_particles <= 0 || bank_size <= 0 ||
      bank_threads <= 0) {
    throw std::runtime_error(
        "A, rounds, particles, bank_size, bank_threads must be > 0");
  }
  if (!(total_time > 0.0) || !(obs_dt > 0.0)) {
    throw std::runtime_error("T and obs_dt must be > 0");
  }
  if (proposal_cap_factor <= 0) {
    throw std::runtime_error("proposal_cap_factor must be > 0");
  }
  if (!(eps_quantile > 0.0 && eps_quantile < 1.0)) {
    throw std::runtime_error("eps_quantile must be in (0,1)");
  }
  if (!initial_particles_csv.empty() &&
      (!(initial_epsilon > 0.0) || !std::isfinite(initial_epsilon))) {
    throw std::runtime_error(
        "initial_epsilon must be finite and > 0 with initial_particles_csv");
  }
  if (!(initial_proposal_prior_mix > 0.0 &&
        initial_proposal_prior_mix <= 1.0)) {
    throw std::runtime_error("initial_proposal_prior_mix must be in (0,1]");
  }
  if (initial_proposal_max_centers <= 0) {
    throw std::runtime_error("initial_proposal_max_centers must be > 0");
  }
  if (initial_box_lo_raw.empty() != initial_box_hi_raw.empty()) {
    throw std::runtime_error(
        "--initial_box_lo and --initial_box_hi must be provided together");
  }
  if (!initial_particles_csv.empty() && !initial_box_lo_raw.empty()) {
    throw std::runtime_error(
        "Choose either --initial_particles_csv or an initial box");
  }

  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  const auto y_obs = load_observed_csv(observed_csv, n_intervals);
  const std::array<double, 6> x0 = {M10, P10, M20, P20, M30, P30};
#ifndef USE_TORCH
  throw std::runtime_error("repressilator_abc_experiment requires building "
                           "with -DUSE_TORCH=ON (libtorch)");
#else
  abc::NeuralSummary nn_summary;
  nn_summary.load(nn_model, 6, n_intervals + 1);

  abc::ParamConfig config;
  config.theta_fixed = {alpha0, alpha, K, n_h, beta, gamma};
  config.random_idx = {0, 1, 3, 4};
  config.prior = {
      abc::UniformPrior{prior_alpha0_lo, prior_alpha0_hi},
      abc::UniformPrior{prior_alpha_lo, prior_alpha_hi},
      abc::UniformPrior{prior_n_lo, prior_n_hi},
      abc::UniformPrior{prior_beta_lo, prior_beta_hi},
  };

  std::shared_ptr<const abc::LogitParticleCloudProposal> initial_proposal;
  if (!initial_particles_csv.empty()) {
    auto source_particles = abc::load_weighted_particle_cloud_csv(
        initial_particles_csv, {"alpha0", "alpha", "n", "beta"});
    initial_proposal = std::make_shared<abc::LogitParticleCloudProposal>(
        config, std::move(source_particles), initial_proposal_prior_mix,
        static_cast<std::size_t>(initial_proposal_max_centers));
  }

  std::vector<abc::UniformPrior> initial_box;
  if (!initial_box_lo_raw.empty()) {
    const auto lo = parse_csv_doubles(initial_box_lo_raw);
    const auto hi = parse_csv_doubles(initial_box_hi_raw);
    if (lo.size() != config.prior.size() || hi.size() != config.prior.size()) {
      throw std::runtime_error(
          "Repressilator initial box dimension must match inferred parameters");
    }
    for (std::size_t k = 0; k < lo.size(); ++k) {
      initial_box.push_back(abc::UniformPrior{lo[k], hi[k]});
    }
  }

  const auto latent_sim = (method == "em") ? &rep_common::simulate_em
                                           : &rep_common::simulate_split;
  auto simulate = [&](const double *theta, uint64_t sim_seed) {
    return latent_sim(theta, sim_seed, A, total_time, obs_dt, x0);
  };
  auto summary = [&](const std::vector<double> &y) { return nn_summary(y); };
  auto distance = [](const std::vector<double> &a,
                     const std::vector<double> &b) {
    return expu::euclidean_distance(a, b);
  };

  const auto s_obs = summary(y_obs);
  const std::string mode = "nn", obs_mode = "full", infer_mode = "full4";
  const std::string bank_suffix =
      (bank_size > 1) ? ("_P" + std::to_string(bank_size)) : "";
  const std::string run_tag = "repressilator_" + method + "_" + mode + "_" +
                              obs_mode + "_" + infer_mode + "_A" +
                              std::to_string(A) + bank_suffix + "_seed" +
                              std::to_string(seed);
  const std::string checkpoint_dir = results_dir + "/" + run_tag + "_checkpoints";
  auto on_round_end = [&](int round,
                          const std::vector<abc::Particle> &round_particles,
                          const std::vector<double> &round_distances) {
    write_round_checkpoint(checkpoint_dir + "/round_" +
                               std::to_string(round) + "_particles.csv",
                           round, config, round_particles, round_distances);
  };

  const auto result = abc::forward_bank_abc_smc(
      config, s_obs, simulate, summary, distance, max_rounds, n_particles,
      splitmix64(seed ^ 0x9C2B5A81ULL), proposal_cap_factor, on_round_end,
      eps_quantile, 0.015, bank_size, bank_threads, initial_proposal,
      initial_epsilon, initial_box, eps_quantile_after_switch,
      eps_quantile_switch_acceptance, eps_quantile_switch_min_round);

  const auto &post = result.particles_by_round.back();
  std::vector<double> theta_full(6, 0.0);
  std::vector<double> wmean_full(6, 0.0);
  for (const auto &p : post) {
    config.fill_full(p.theta, theta_full);
    for (int k = 0; k < 6; ++k) {
      wmean_full[k] += p.weight * theta_full[k];
    }
  }

  const std::string particles_csv =
      results_dir + "/" + run_tag + "_particles.csv";
  const std::string summary_csv = results_dir + "/" + run_tag + "_summary.csv";
  const std::string rounds_csv = results_dir + "/" + run_tag + "_rounds.csv";
  write_particles_csv(particles_csv, config, result);
  write_run_summary_csv(summary_csv, method, mode, obs_mode, infer_mode, A, seed,
                        bank_size, bank_threads, result, wmean_full);
  write_round_metrics_csv(rounds_csv, result);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "method=" << method << " mode=" << mode << " obs=" << obs_mode
            << " infer=" << infer_mode << " A=" << A
            << " bank_size=" << bank_size
            << " bank_threads=" << bank_threads
            << " rounds_completed=" << result.particles_by_round.size()
            << " total_sims=" << result.total_simulations << "\n";
  std::cout << "posterior_weighted_mean_full_theta=[alpha0=" << wmean_full[0]
            << ", alpha=" << wmean_full[1] << ", K=" << wmean_full[2]
            << ", n=" << wmean_full[3] << ", beta=" << wmean_full[4]
            << ", gamma=" << wmean_full[5] << "]\n";
  std::cout << "observed_csv=" << observed_csv << "\n";
  std::cout << "saved_particles_csv=" << particles_csv << "\n";
  std::cout << "saved_summary_csv=" << summary_csv << "\n";
  std::cout << "saved_checkpoints_dir=" << checkpoint_dir << "\n";
  std::cout << "proposal_cap_factor=" << proposal_cap_factor
            << " eps_quantile=" << eps_quantile
            << " eps_quantile_after_switch=" << eps_quantile_after_switch
            << " eps_quantile_switch_acceptance="
            << eps_quantile_switch_acceptance
            << " eps_quantile_switch_min_round="
            << eps_quantile_switch_min_round
            << " initial_proposal="
            << (initial_proposal
                    ? "logit_particle_cloud_prior_mixture"
                    : (initial_box.empty() ? "prior" : "uniform_box"))
            << " initial_particles_csv=" << initial_particles_csv
            << " initial_epsilon=" << initial_epsilon
            << " initial_prior_mix=" << initial_proposal_prior_mix << "\n";
  std::cout << "saved_rounds_csv=" << rounds_csv << "\n";
  return 0;
#endif
}
