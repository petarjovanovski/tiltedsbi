// Tilted and forward ABC-SMC for (alpha, n, beta) of the repressilator
// CLE (alpha0, K, gamma fixed). Only the three proteins are observed. Paths are
// simulated with Lamperti Strang splitting (ODE->SDE sub-steps) and
// summarised by a TorchScript network.
#include "rep_common.hpp"
#include "abc/abc_smc.hpp"
#include "abc/inference_output.hpp"
#include "abc/summary_io.hpp"
#include "abc/neural_summary.hpp"
#include "abc/param_config.hpp"

#ifdef USE_TORCH
#include <torch/torch.h>
#endif

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int calibration_bank_size = 50;

void print_usage() {
  std::cerr
      << "Usage: rep_guided_abc_smc --data-dir <path> [--calibration <path>] "
         "[--metadata <path>] [--out-dir <path>] "
         "[--threshold-rule <distance-median|rho-weighted-accepted-mean>] "
         "[--parameter-guidance] "
         "[--rounds <int>] [--particles <int>] "
         "[--P <int>] [--A <int>] [--T <float>] [--obs-dt <float>] "
         "[--K <float>] [--gamma <float>] [--alpha0-fixed <float>] "
         "[--x0 <6 floats>] [--prior-alpha-lo <float>] "
         "[--prior-alpha-hi <float>] [--prior-n-lo <float>] "
         "[--prior-n-hi <float>] [--prior-beta-lo <float>] "
         "[--prior-beta-hi <float>] [--seed <u64>] [--threads <int>] "
         "[--cap-factor <int>] [--min-acceptance <float>] [--h0 <float>]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  throw std::runtime_error(
      "rep_guided_abc_smc requires building with -DUSE_TORCH=ON");
#else
  std::string data_dir_raw;
  std::string threshold_rule_raw = "distance-median";
  bool parameter_guidance = false;
  int cap_factor = 50;
  double h0_override = -1.0;
  std::string calibration_raw;
  std::string metadata_raw;
  std::string out_dir_raw;
  int rounds = 50;
  int n_particles = 1000;
  int bank_size = 50;
  int A = 10;
  double total_time = 10.0;
  double obs_dt = 0.2;
  double min_acceptance = 0.015;
  const int obs_dim = 3;
  double K_fixed = 20.0;
  double gamma_fixed = 1.0;
  double alpha0_fixed = 1.0;
  std::array<double, 6> x0 = {0.0, 40.0, 0.0, 20.0, 0.0, 60.0};
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0)
    n_threads = 1;

  double prior_alpha_lo = 0.0, prior_alpha_hi = 10000.0;
  double prior_n_lo = 0.0, prior_n_hi = 40.0;
  double prior_beta_lo = 0.0, prior_beta_hi = 40.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--threshold-rule" && i + 1 < argc) {
      threshold_rule_raw = argv[++i];
    } else if (arg == "--parameter-guidance") {
      parameter_guidance = true;
    } else if (arg == "--calibration" && i + 1 < argc) {
      calibration_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--out-dir" && i + 1 < argc) {
      out_dir_raw = argv[++i];
    } else if (arg == "--rounds" && i + 1 < argc) {
      rounds = std::stoi(argv[++i]);
    } else if (arg == "--particles" && i + 1 < argc) {
      n_particles = std::stoi(argv[++i]);
    } else if (arg == "--P" && i + 1 < argc) {
      bank_size = std::stoi(argv[++i]);
    } else if (arg == "--A" && i + 1 < argc) {
      A = std::stoi(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--obs-dt" && i + 1 < argc) {
      obs_dt = std::stod(argv[++i]);
    } else if (arg == "--K" && i + 1 < argc) {
      K_fixed = std::stod(argv[++i]);
    } else if (arg == "--gamma" && i + 1 < argc) {
      gamma_fixed = std::stod(argv[++i]);
    } else if (arg == "--alpha0-fixed" && i + 1 < argc) {
      alpha0_fixed = std::stod(argv[++i]);
    } else if (arg == "--x0" && i + 6 < argc) {
      for (int k = 0; k < 6; ++k) x0[k] = std::stod(argv[++i]);
    } else if (arg == "--prior-alpha-lo" && i + 1 < argc) {
      prior_alpha_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-alpha-hi" && i + 1 < argc) {
      prior_alpha_hi = std::stod(argv[++i]);
    } else if (arg == "--prior-n-lo" && i + 1 < argc) {
      prior_n_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-n-hi" && i + 1 < argc) {
      prior_n_hi = std::stod(argv[++i]);
    } else if (arg == "--prior-beta-lo" && i + 1 < argc) {
      prior_beta_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-beta-hi" && i + 1 < argc) {
      prior_beta_hi = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      n_threads = std::stoi(argv[++i]);
    } else if (arg == "--min-acceptance" && i + 1 < argc) {
      min_acceptance = std::stod(argv[++i]);
    } else if (arg == "--h0" && i + 1 < argc) {
      h0_override = std::stod(argv[++i]);
    } else if (arg == "--cap-factor" && i + 1 < argc) {
      cap_factor = std::stoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (data_dir_raw.empty()) {
    print_usage();
    throw std::runtime_error("--data-dir is required");
  }
  if (threshold_rule_raw != "distance-median" &&
      threshold_rule_raw != "rho-weighted-accepted-mean")
    throw std::runtime_error(
        "--threshold-rule must be distance-median or rho-weighted-accepted-mean");
  if (n_threads <= 0)
    throw std::runtime_error("--threads must be > 0");
  if (min_acceptance < 0.0)
    throw std::runtime_error("--min-acceptance must be >= 0");


  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto metadata_path =
      metadata_raw.empty() ? (data_dir / "lightning" / "metadata.json")
                           : std::filesystem::path(metadata_raw);
  const auto calibration_dir =
      calibration_raw.empty()
          ? (data_dir / "gaussian_calibration" /
             ("tau_cached_P" + std::to_string(calibration_bank_size) + "_top0p5pct_iso"))
          : std::filesystem::path(calibration_raw);
  const auto out_dir =
      out_dir_raw.empty()
          ? (data_dir / ("rep_abc_smc_N" + std::to_string(n_particles) + "_R" +
                         std::to_string(rounds) + "_seed" +
                         std::to_string(seed)))
          : std::filesystem::path(out_dir_raw);

  const auto meta = abc::load_dataset_metadata(metadata_path);
  abc::CalibrationData cal = abc::load_calibration(calibration_dir);
  if (meta.data_length <= 0)
    throw std::runtime_error("metadata data_length must be > 0");

  abc::NeuralSummary summary;
  summary.load(meta.torchscript.string(), obs_dim, meta.data_length);

  // full_parameters = [alpha0, alpha, K, n, beta, gamma]; infer alpha, n, beta.
  abc::ParamConfig config;
  config.parameter_template.resize(6);
  config.parameter_template << alpha0_fixed, 0.0, K_fixed, 0.0, 0.0, gamma_fixed;
  config.inferred_indices = {1, 3, 4};
  config.prior = {
      abc::UniformPrior{prior_alpha_lo, prior_alpha_hi},
      abc::UniformPrior{prior_n_lo, prior_n_hi},
      abc::UniformPrior{prior_beta_lo, prior_beta_hi},
  };

  abc::ABCSMCConfig cfg;
  cfg.number_of_particles = n_particles;
  cfg.maximum_rounds = rounds;
  cfg.simulations_per_parameter = bank_size;
  cfg.number_of_threads = n_threads;
  cfg.observation_dimension = obs_dim;
  cfg.number_of_timepoints = meta.data_length;
  cfg.seed = seed;
  cfg.initial_threshold = (h0_override > 0.0) ? h0_override : cal.h0;
  cfg.tau_squared = cal.c_selected;
  cfg.max_attempts_per_particle = cap_factor;
  cfg.minimum_acceptance_rate = min_acceptance;
  cfg.threshold_rule = threshold_rule_raw == "rho-weighted-accepted-mean"
                           ? abc::ThresholdRule::TiltWeightedAcceptedDistance
                           : abc::ThresholdRule::MeanAcceptedDistance;
  cfg.parameter_guidance = parameter_guidance;

  auto simulate_path = [&](const Eigen::VectorXd &full_parameters,
                           std::uint64_t sim_seed) {
    return rep_common::proteins(rep_common::simulate_split(
        full_parameters.data(), sim_seed, A, total_time, obs_dt, x0));
  };
  auto summarize_batch = [&](abc::TrajectoryBatch x) {
    abc::preprocess_paths(x, meta.log_input, meta.clip_input_max);
    return abc::summarize_paths(summary, x);
  };

  std::filesystem::create_directories(out_dir);
  const std::vector<std::string> param_names = {"alpha", "n", "beta"};
  cfg.round_callback = [&](const abc::RoundResult &round) {
    abc::write_round_files(out_dir, round, param_names, bank_size);
  };

  const auto result =
      (cfg.parameter_guidance ? abc::tilted_abc_smc(config, cal, cfg, simulate_path, summarize_batch) : abc::forward_abc_smc(config, cal, cfg, simulate_path, summarize_batch));
  if (result.rounds.empty())
    throw std::runtime_error("No valid ABC-SMC rounds completed");
  abc::write_round_summary_csv(out_dir / "round_summary.csv", result,
                               param_names);

  const auto &last = result.rounds.back().summary;
  double total_round_wall_seconds = 0.0;
  for (const auto &round : result.rounds) {
    if (std::isfinite(round.summary.round_wall_seconds)) {
      total_round_wall_seconds += round.summary.round_wall_seconds;
    }
  }
  {
    std::ofstream f(out_dir / "summary.json");
    if (!f)
      throw std::runtime_error("Could not open summary.json");
    f << "{\n";
    f << "  \"method\": \"split\",\n";
    f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
    f << "  \"calibration\": \"" << calibration_dir.string() << "\",\n";
    f << "  \"rounds\": " << result.rounds.size() << ",\n";
    f << "  \"bank_size\": " << bank_size << ",\n";
    f << "  \"n_particles\": " << n_particles << ",\n";
    f << "  \"A\": " << A << ",\n";
    f << "  \"T\": " << total_time << ",\n";
    f << "  \"obs_dt\": " << obs_dt << ",\n";
    f << "  \"h0\": " << cfg.initial_threshold << ",\n";
    f << "  \"c_selected\": " << cal.c_selected << ",\n";
    f << "  \"threshold_rule\": \"" << threshold_rule_raw << "\",\n";
    f << "  \"parameter_guidance\": " << (parameter_guidance ? 1 : 0) << ",\n";
    f << "  \"cap_factor\": " << cap_factor << ",\n";
    f << "  \"min_acceptance\": " << min_acceptance << ",\n";
    f << "  \"stop_reason\": \"" << result.stop_reason << "\",\n";
    f << "  \"incomplete_round_proposals\": "
      << result.incomplete_round_proposals << ",\n";
    f << "  \"incomplete_round_accepted\": "
      << result.incomplete_round_accepted << ",\n";
    f << "  \"total_round_wall_seconds\": " << total_round_wall_seconds << ",\n";
    f << "  \"cumulative_simulations\": " << last.cumulative_simulations << ",\n";
    f << "  \"final_threshold\": " << last.threshold << ",\n";
    f << "  \"final_particle_ess\": " << last.particle_ess << ",\n";
    f << "  \"final_mean_alpha\": " << last.posterior_mean[0] << ",\n";
    f << "  \"final_mean_n\": " << last.posterior_mean[1] << ",\n";
    f << "  \"final_mean_beta\": " << last.posterior_mean[2] << "\n";
    f << "}\n";
  }

  std::cout << "saved_results_dir=" << out_dir << "\n";
  std::cout << "final_particle_ess=" << last.particle_ess << "\n";
  std::cout << "final_mean=[" << last.posterior_mean[0] << ", "
            << last.posterior_mean[1] << ", " << last.posterior_mean[2]
            << "]\n";
  return 0;
#endif
}
