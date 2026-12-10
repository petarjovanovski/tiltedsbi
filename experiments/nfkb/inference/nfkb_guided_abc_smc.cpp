// Tilted and forward bank ABC-SMC for (kc1a, c5a, kbA20, dose) of the NF-kB
// CLE (TNFKB fixed), observing the first 11 state coordinates. Paths are
// simulated with NDN splitting or Euler-Maruyama and summarised by a
// TorchScript network.
#include "abc/abc_smc.hpp"
#include "abc/inference_output.hpp"
#include "abc/summary_io.hpp"
#include "abc/neural_summary.hpp"
#include "abc/param_config.hpp"
#include "nfkb_common.hpp"
#include "utilities.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void print_usage() {
  std::cerr
      << "Usage: nfkb_guided_abc_smc --data-dir <path> [--calibration <path>] "
         "[--metadata <path>] [--obs-csv <path>] [--out-dir <path>] "
         "[--threshold-rule <distance-median|rho-weighted-accepted-mean>] "
         "[--parameter-guidance] [--rounds <int>] [--particles <int>] "
         "[--simulator <ndn|em>] "
         "[--P <int>] [--A <int>] [--T <float>] [--obs-dt <float>] "
         "[--omega <float>] [--seed <u64>] [--threads <int>] "
         "[--cap-factor <int>] [--min-acceptance <float>] [--h0 <float>] "
         "[--prior-kc1a-lo <float>] [--prior-kc1a-hi <float>] "
         "[--prior-c5a-lo <float>] [--prior-c5a-hi <float>] "
         "[--prior-kbA20-lo <float>] [--prior-kbA20-hi <float>] "
         "[--prior-dose-lo <float>] [--prior-dose-hi <float>]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  throw std::runtime_error(
      "nfkb_guided_abc_smc requires building with -DUSE_TORCH=ON");
#else
  std::string data_dir_raw;
  std::string simulator = "ndn";
  std::string threshold_rule_raw = "distance-median";
  bool parameter_guidance = false;
  int cap_factor = 100;
  double h0_override = -1.0;
  std::string calibration_raw;
  std::string metadata_raw;
  std::string obs_csv_raw;
  std::string out_dir_raw;
  int rounds = 15;
  int n_particles = 1000;
  int bank_size = 50;
  int A = 40;
  double total_time = 200.0;
  double obs_dt = 5.0;
  double omega = 10000.0;
  double min_acceptance = 0.015;
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) {
    n_threads = 4;
  }
  n_threads = std::min(n_threads, 4);
  double prior_kc1a_lo = 0.01;
  double prior_kc1a_hi = 1.0;
  double prior_c5a_lo = 1e-5;
  double prior_c5a_hi = 6e-4;
  double prior_kbA20_lo = 5e-4;
  double prior_kbA20_hi = 8e-3;
  double prior_dose_lo = 0.1;
  double prior_dose_hi = 3.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--simulator" && i + 1 < argc) {
      simulator = argv[++i];
    } else if (arg == "--threshold-rule" && i + 1 < argc) {
      threshold_rule_raw = argv[++i];
    } else if (arg == "--parameter-guidance") {
      parameter_guidance = true;
    } else if (arg == "--calibration" && i + 1 < argc) {
      calibration_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--obs-csv" && i + 1 < argc) {
      obs_csv_raw = argv[++i];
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
    } else if (arg == "--omega" && i + 1 < argc) {
      omega = std::stod(argv[++i]);
    } else if (arg == "--min-acceptance" && i + 1 < argc) {
      min_acceptance = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      n_threads = std::stoi(argv[++i]);
    } else if (arg == "--cap-factor" && i + 1 < argc) {
      cap_factor = std::stoi(argv[++i]);
    } else if (arg == "--h0" && i + 1 < argc) {
      h0_override = std::stod(argv[++i]);
    } else if (arg == "--prior-kc1a-lo" && i + 1 < argc) {
      prior_kc1a_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-kc1a-hi" && i + 1 < argc) {
      prior_kc1a_hi = std::stod(argv[++i]);
    } else if (arg == "--prior-c5a-lo" && i + 1 < argc) {
      prior_c5a_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-c5a-hi" && i + 1 < argc) {
      prior_c5a_hi = std::stod(argv[++i]);
    } else if (arg == "--prior-kbA20-lo" && i + 1 < argc) {
      prior_kbA20_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-kbA20-hi" && i + 1 < argc) {
      prior_kbA20_hi = std::stod(argv[++i]);
    } else if (arg == "--prior-dose-lo" && i + 1 < argc) {
      prior_dose_lo = std::stod(argv[++i]);
    } else if (arg == "--prior-dose-hi" && i + 1 < argc) {
      prior_dose_hi = std::stod(argv[++i]);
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
  if (simulator != "ndn" && simulator != "em") {
    throw std::runtime_error("--simulator must be ndn or em");
  }
  if (simulator == "em" && calibration_raw.empty()) {
    throw std::runtime_error("--simulator em requires an explicit --calibration");
  }
  if (threshold_rule_raw != "distance-median" &&
      threshold_rule_raw != "rho-weighted-accepted-mean") {
    throw std::runtime_error(
        "--threshold-rule must be distance-median or rho-weighted-accepted-mean");
  }
  if (n_particles <= 0 || rounds <= 0 || bank_size <= 0) {
    throw std::runtime_error("--particles, --rounds, and --P must be > 0");
  }
  if (!(prior_kc1a_lo < prior_kc1a_hi) ||
      !(prior_c5a_lo < prior_c5a_hi) ||
      !(prior_kbA20_lo < prior_kbA20_hi) ||
      !(prior_dose_lo < prior_dose_hi)) {
    throw std::runtime_error("Invalid prior bounds");
  }
  if (n_threads <= 0 || !(omega > 0.0) || min_acceptance < 0.0) {
    throw std::runtime_error("Invalid threads, omega, or minimum acceptance");
  }

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto metadata_path =
      metadata_raw.empty() ? (data_dir / "lightning" / "metadata.json")
                           : std::filesystem::path(metadata_raw);
  const auto obs_csv =
      obs_csv_raw.empty()
          ? (data_dir / "nfkb_full11_observed_nobs41.csv")
                          : std::filesystem::path(obs_csv_raw);
  constexpr int calibration_simulations_per_parameter = 50;
  const auto calibration_dir =
      calibration_raw.empty()
          ? (data_dir / "gaussian_calibration" /
             ("tau_cached_P" + std::to_string(calibration_simulations_per_parameter) +
              "_top500_medianR0p5"))
          : std::filesystem::path(calibration_raw);
  const auto out_dir =
      out_dir_raw.empty() ? (data_dir / "nfkb_guided_abc_smc")
                          : std::filesystem::path(out_dir_raw);

  const auto meta = abc::load_dataset_metadata(metadata_path);
  abc::CalibrationData cal = abc::load_calibration(calibration_dir);
  const int obs_dim = (meta.obs_dim > 0) ? meta.obs_dim : 11;
  if (obs_dim != 11 || meta.param_dim != 4) {
    throw std::runtime_error(
        "nfkb_guided_abc_smc expects fixed-TNFKB full11 metadata");
  }
  if (meta.data_length <= 0) {
    throw std::runtime_error(
        "nfkb_guided_abc_smc requires metadata data_length > 0");
  }
  abc::NeuralSummary summary;
  summary.load(meta.torchscript.string(), obs_dim, meta.data_length);

  abc::ParamConfig config;
  config.parameter_template.resize(5);
  config.parameter_template << 0.08, 0.074, 2.2e-5, 0.0018, 1.0;
  config.inferred_indices = {1, 2, 3, 4};
  config.prior = {
      abc::UniformPrior{prior_kc1a_lo, prior_kc1a_hi},
      abc::UniformPrior{prior_c5a_lo, prior_c5a_hi},
      abc::UniformPrior{prior_kbA20_lo, prior_kbA20_hi},
      abc::UniformPrior{prior_dose_lo, prior_dose_hi},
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

  nfkb_common::NF::set_omega(omega);
  const auto simulate = simulator == "em" ? nfkb_common::simulate_em
                                         : nfkb_common::simulate_noise_drift_noise;
  auto simulate_path = [&](const Eigen::VectorXd &full_parameters,
                           std::uint64_t sim_seed) {
    return simulate(full_parameters.data(), sim_seed, A, total_time, obs_dt);
  };
  auto summarize_batch = [&](abc::TrajectoryBatch x) {
    abc::preprocess_paths(x, meta.log_input, meta.clip_input_max);
    return abc::summarize_paths(summary, x);
  };

  std::filesystem::create_directories(out_dir);
  const std::vector<std::string> param_names = {
      "kc1a", "c5a", "kbA20", "dose"};
  cfg.round_callback = [&](const abc::RoundResult &round) {
    abc::write_round_files(out_dir, round, param_names, bank_size);
  };

  const auto result =
      (cfg.parameter_guidance ? abc::tilted_abc_smc(config, cal, cfg, simulate_path, summarize_batch) : abc::forward_abc_smc(config, cal, cfg, simulate_path, summarize_batch));
  if (result.rounds.empty()) {
    throw std::runtime_error("No valid ABC-SMC rounds completed");
  }
  abc::write_round_summary_csv(out_dir / "round_summary.csv", result,
                               param_names);

  const auto &last = result.rounds.back().summary;
  double total_round_wall_seconds = 0.0;
  for (const auto &round : result.rounds) {
    total_round_wall_seconds += round.summary.round_wall_seconds;
  }
  const std::uint64_t attempted_cumulative_simulations =
      last.cumulative_simulations +
      result.incomplete_round_simulations;
  std::ofstream f(out_dir / "summary.json");
  f << "{\n";
  f << "  \"model\": \"nfkb_full11_fixed_TNFKB\",\n";
  f << "  \"simulator\": \"" << simulator << "\",\n";
  f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
  f << "  \"metadata\": \"" << metadata_path.string() << "\",\n";
  f << "  \"obs_csv\": \"" << obs_csv.string() << "\",\n";
  f << "  \"calibration\": \"" << calibration_dir.string() << "\",\n";
  f << "  \"rounds\": " << result.rounds.size() << ",\n";
  f << "  \"bank_size\": " << bank_size << ",\n";
  f << "  \"n_particles\": " << n_particles << ",\n";
  f << "  \"threshold_rule\": \"" << threshold_rule_raw << "\",\n";
  f << "  \"parameter_guidance\": " << (parameter_guidance ? 1 : 0) << ",\n";
  f << "  \"cap_factor\": " << cap_factor << ",\n";
  f << "  \"min_acceptance\": " << min_acceptance << ",\n";
  f << "  \"A\": " << A << ",\n";
  f << "  \"T\": " << total_time << ",\n";
  f << "  \"obs_dt\": " << obs_dt << ",\n";
  f << "  \"omega\": " << omega << ",\n";
  f << "  \"prior_kc1a\": [" << prior_kc1a_lo << ", " << prior_kc1a_hi
    << "],\n";
  f << "  \"prior_c5a\": [" << prior_c5a_lo << ", " << prior_c5a_hi
    << "],\n";
  f << "  \"prior_kbA20\": [" << prior_kbA20_lo << ", " << prior_kbA20_hi
    << "],\n";
  f << "  \"prior_dose\": [" << prior_dose_lo << ", " << prior_dose_hi
    << "],\n";
  f << "  \"c_selected\": " << cal.c_selected << ",\n";
  f << "  \"h0\": " << cfg.initial_threshold << ",\n";
  f << "  \"stop_reason\": \"" << result.stop_reason << "\",\n";
  f << "  \"incomplete_round_proposals\": "
    << result.incomplete_round_proposals << ",\n";
  f << "  \"incomplete_round_accepted\": "
    << result.incomplete_round_accepted << ",\n";
  f << "  \"incomplete_round_wall_seconds\": "
    << result.incomplete_round_wall_seconds << ",\n";
  f << "  \"total_round_wall_seconds\": " << total_round_wall_seconds
    << ",\n";
  f << "  \"cumulative_simulations\": " << last.cumulative_simulations << ",\n";
  f << "  \"attempted_cumulative_simulations\": " << attempted_cumulative_simulations
    << ",\n";
  f << "  \"final_threshold\": " << last.threshold << ",\n";
  f << "  \"final_next_threshold\": " << last.next_threshold << ",\n";
  f << "  \"final_particle_ess\": " << last.particle_ess << ",\n";
  for (std::size_t i = 0; i < param_names.size(); ++i) {
    f << "  \"final_mean_" << param_names[i] << "\": "
      << last.posterior_mean[i] << ",\n";
  }
  for (std::size_t i = 0; i < param_names.size(); ++i) {
    f << "  \"final_sd_" << param_names[i] << "\": "
      << last.posterior_sd[i]
      << ((i + 1 < param_names.size()) ? ",\n" : "\n");
  }
  f << "}\n";

  std::cout << "saved_results_dir=" << out_dir << "\n";
  std::cout << "final_particle_ess=" << last.particle_ess << "\n";
  for (std::size_t i = 0; i < param_names.size(); ++i) {
    std::cout << "final_mean_" << param_names[i] << "="
              << last.posterior_mean[i] << "\n";
  }
  return 0;
#endif
}
