// ABC-SMC for (gNa, gK) of the stochastic Hodgkin--Huxley model with
// seven hand-written voltage summaries (inferential-stability experiments).
#include "utilities.hpp"
#include "abc/abc_smc.hpp"
#include "abc/inference_output.hpp"
#include "abc/summary_io.hpp"
#include "sim/hh_solver.hpp"
#include "sim/models/hodgkin_huxley.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using HH = sim::HodgkinHuxley;

using util::splitmix64;

std::vector<double> simulate_hh(const std::string &solver, const double *theta,
                                const std::array<double, HH::dim> &x0,
                                double total_time, double dt,
                                std::uint64_t seed) {
  if (solver == "em") {
    return sim::simulate_hh_em_path(theta, x0, total_time, dt, seed).trajectory;
  }
  if (solver == "ls") {
    return sim::simulate_hh_ls_path(theta, x0, total_time, dt, seed).trajectory;
  }
  if (solver == "lt") {
    return sim::simulate_hh_lt_path(theta, x0, total_time, dt, seed).trajectory;
  }
  if (solver == "milstein") {
    return sim::simulate_hh_milstein_path(theta, x0, total_time, dt, seed).trajectory;
  }
  throw std::runtime_error("solver must be one of: em, ls, lt, milstein");
}

Eigen::MatrixXd summarize_hh_batch(abc::TrajectoryBatch x,
                               const sim::HHVoltageSummaryConfig &sum_cfg,
                               int n_threads) {
  if (x.d != HH::dim) {
    throw std::runtime_error("summarize_hh_batch: obs_dim mismatch");
  }
  Eigen::MatrixXd out(x.n, 7);
  const int n_workers = std::max(1, std::min(n_threads, static_cast<int>(x.n)));
  std::atomic<int> next_i{0};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));
  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      std::vector<double> traj(x.d * x.l, 0.0);
      while (true) {
        const int i = next_i.fetch_add(1, std::memory_order_relaxed);
        if (i >= static_cast<int>(x.n)) {
          break;
        }
        const std::size_t base =
            static_cast<std::size_t>(i) * x.d * x.l;
        for (std::size_t j = 0; j < traj.size(); ++j) {
          traj[j] = static_cast<double>(x.data[base + j]);
        }
        const auto summary = sim::hh_voltage_summary(traj, HH::dim, sum_cfg);
        for (std::size_t j = 0; j < summary.size(); ++j) {
          out(static_cast<std::size_t>(i), j) = summary[j];
        }
      }
    });
  }
  for (auto &th : workers) {
    th.join();
  }
  return out;
}

void print_usage() {
  std::cerr
      << "Usage: hh_guided_abc_smc --data-dir <path> [--calibration <path>] "
         "[--metadata <path>] [--solver <em|ls|lt|milstein>] "
         "[--dt <float>] [--rounds <int>] [--particles <int>] "
         "[--P <int>] [--seed <u64>] [--threads <int>] "
         "[--proposal-cap-factor <int>] [--min-acceptance <float>] "
         "[--initial-tolerance <float>] "
         "[--out-dir <path>]\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string data_dir_raw;
  std::string calibration_raw;
  std::string metadata_raw;
  std::string out_dir_raw;
  std::string solver_raw;
  double dt_override = abc::nan();
  int rounds = 40;
  int n_particles = 5000;
  int bank_size = 50;
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  int proposal_cap_factor = 100;
  double min_acceptance = 0.015;
  double initial_tolerance = abc::nan();

  if (n_threads <= 0) {
    n_threads = 1;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--calibration" && i + 1 < argc) {
      calibration_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--solver" && i + 1 < argc) {
      solver_raw = argv[++i];
    } else if (arg == "--dt" && i + 1 < argc) {
      dt_override = std::stod(argv[++i]);
    } else if (arg == "--rounds" && i + 1 < argc) {
      rounds = std::stoi(argv[++i]);
    } else if (arg == "--particles" && i + 1 < argc) {
      n_particles = std::stoi(argv[++i]);
    } else if (arg == "--P" && i + 1 < argc) {
      bank_size = std::stoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      n_threads = std::stoi(argv[++i]);
    } else if (arg == "--proposal-cap-factor" && i + 1 < argc) {
      proposal_cap_factor = std::stoi(argv[++i]);
    } else if (arg == "--min-acceptance" && i + 1 < argc) {
      min_acceptance = std::stod(argv[++i]);
    } else if (arg == "--initial-tolerance" && i + 1 < argc) {
      initial_tolerance = std::stod(argv[++i]);
    } else if (arg == "--out-dir" && i + 1 < argc) {
      out_dir_raw = argv[++i];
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
  if (rounds <= 0 || n_particles <= 0 || bank_size <= 0) {
    throw std::runtime_error("--rounds, --particles, and --P must be > 0");
  }
  if (n_threads <= 0) {
    throw std::runtime_error("--threads must be > 0");
  }
  if (proposal_cap_factor <= 0) {
    throw std::runtime_error("--proposal-cap-factor must be > 0");
  }
  if (!(min_acceptance >= 0.0 && min_acceptance <= 1.0)) {
    throw std::runtime_error("--min-acceptance must be in [0, 1]");
  }
  if (std::isfinite(initial_tolerance) && !(initial_tolerance > 0.0)) {
    throw std::runtime_error("--initial-tolerance must be > 0");
  }

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto metadata_path =
      metadata_raw.empty() ? (data_dir / "summary_metadata.json")
                           : std::filesystem::path(metadata_raw);
  const auto calibration_dir =
      calibration_raw.empty() ? (data_dir / "gaussian_calibration")
                              : std::filesystem::path(calibration_raw);
  const auto meta_text = abc::read_text_file(metadata_path);
  abc::CalibrationData cal = abc::load_calibration(calibration_dir);

  const double meta_dt = abc::json_number(meta_text, "dt", abc::nan());
  const double dt = std::isfinite(dt_override) ? dt_override : meta_dt;
  const double total_time = abc::json_number(meta_text, "T", abc::nan());
  const double gL_fixed = abc::json_number(meta_text, "gL_fixed", abc::nan());
  const double prior_gNa_lo = abc::json_number(meta_text, "prior_gNa_lo", abc::nan());
  const double prior_gNa_hi = abc::json_number(meta_text, "prior_gNa_hi", abc::nan());
  const double prior_gK_lo = abc::json_number(meta_text, "prior_gK_lo", abc::nan());
  const double prior_gK_hi = abc::json_number(meta_text, "prior_gK_hi", abc::nan());
  const double Nm = abc::json_number(meta_text, "Nm", abc::nan());
  const double Nh = abc::json_number(meta_text, "Nh", abc::nan());
  const double Nn = abc::json_number(meta_text, "Nn", abc::nan());
  const double spike_threshold = abc::json_number(meta_text, "spike_threshold", 0.0);
  const double rest_threshold = abc::json_number(meta_text, "rest_threshold", -50.0);
  const std::string solver =
      solver_raw.empty() ? abc::json_string(meta_text, "solver", "ls")
                         : solver_raw;
  if (solver != "em" && solver != "ls" && solver != "lt" &&
      solver != "milstein") {
    throw std::runtime_error("solver must be one of: em, ls, lt, milstein");
  }
  const int param_dim =
      static_cast<int>(abc::json_number(meta_text, "param_dim", 2.0));
  if (!(dt > 0.0) || !(total_time > 0.0) || !(gL_fixed > 0.0)) {
    throw std::runtime_error("Invalid HH metadata: missing dt/T/gL_fixed");
  }
  if (!(prior_gNa_hi > prior_gNa_lo) || !(prior_gK_hi > prior_gK_lo)) {
    throw std::runtime_error("Invalid HH metadata: bad prior bounds");
  }
  if (!(Nm > 0.0) || !(Nh > 0.0) || !(Nn > 0.0)) {
    throw std::runtime_error("Invalid HH metadata: missing noise levels");
  }
  if (param_dim != 2) {
    throw std::runtime_error("hh_guided_abc_smc expects param_dim=2");
  }
  if (cal.summary_dim != 7) {
    throw std::runtime_error("hh_guided_abc_smc expects summary_dim=7");
  }
  std::array<double, HH::dim> x0 = {-65.0, 0.05, 0.6, 0.32};
  const auto x0_json = abc::json_number_array(meta_text, "x0");
  if (x0_json.size() == HH::dim) {
    for (std::size_t j = 0; j < HH::dim; ++j) {
      x0[j] = x0_json[j];
    }
  }
  HH::set_noise_levels(Nm, Nh, Nn);
  sim::HHVoltageSummaryConfig sum_cfg;

  sum_cfg.spike_threshold = spike_threshold;
  sum_cfg.rest_threshold = rest_threshold;

  abc::ParamConfig config;
  config.parameter_template.resize(3);
  config.parameter_template << 50.0, 5.0, gL_fixed;
  config.inferred_indices = {0, 1};
  config.prior = {
      abc::UniformPrior{prior_gNa_lo, prior_gNa_hi},
      abc::UniformPrior{prior_gK_lo, prior_gK_hi},
  };


  abc::ABCSMCConfig cfg;
  cfg.number_of_particles = n_particles;
  cfg.maximum_rounds = rounds;
  cfg.simulations_per_parameter = bank_size;
  cfg.number_of_threads = n_threads;
  cfg.observation_dimension = HH::dim;
  cfg.number_of_timepoints = static_cast<int>(sim::hh_time_grid(total_time, dt).size());
  cfg.seed = splitmix64(seed ^ 0x4848414243ULL);
  cfg.initial_threshold = std::isfinite(initial_tolerance) ? initial_tolerance : cal.h0;
  cfg.tau_squared = cal.c_selected;
  cfg.max_attempts_per_particle = proposal_cap_factor;
  cfg.minimum_acceptance_rate = min_acceptance;

  const auto out_dir =
      out_dir_raw.empty() ? (data_dir / "abc_smc")
                          : std::filesystem::path(out_dir_raw);

  std::filesystem::create_directories(out_dir);
  const std::vector<std::string> param_names = {"gNa", "gK"};
  cfg.round_callback = [&](const abc::RoundResult &round) {
    abc::write_round_files(out_dir, round, param_names, bank_size);
  };

  auto simulate_path = [&](const Eigen::VectorXd &full_parameters,
                           std::uint64_t sim_seed) {
    return simulate_hh(solver, full_parameters.data(), x0, total_time, dt, sim_seed);
  };
  auto summarize_batch = [&](abc::TrajectoryBatch x) {
    return summarize_hh_batch(std::move(x), sum_cfg, n_threads);
  };

  const auto result =
      (cfg.parameter_guidance ? abc::tilted_abc_smc(config, cal, cfg, simulate_path, summarize_batch) : abc::forward_abc_smc(config, cal, cfg, simulate_path, summarize_batch));
  if (result.rounds.empty()) {
    throw std::runtime_error("No valid ABC-SMC rounds completed");
  }
  abc::write_round_summary_csv(out_dir / "round_summary.csv", result,
                               param_names);

  const auto &last = result.rounds.back().summary;
  std::ofstream f(out_dir / "summary.json");
  if (!f) {
    throw std::runtime_error("Could not open summary.json for writing");
  }
  f << "{\n";
  f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
  f << "  \"metadata\": \"" << metadata_path.string() << "\",\n";
  f << "  \"calibration\": \"" << calibration_dir.string() << "\",\n";
  f << "  \"solver\": \"" << solver << "\",\n";
  f << "  \"dt\": " << dt << ",\n";
  f << "  \"metadata_dt\": " << meta_dt << ",\n";
  f << "  \"T\": " << total_time << ",\n";
  f << "  \"rounds\": " << result.rounds.size() << ",\n";
  f << "  \"bank_size\": " << bank_size << ",\n";
  f << "  \"likelihood_estimator\": \"indicator_bank_average\",\n";
  f << "  \"proposal_cap_factor\": " << proposal_cap_factor << ",\n";
  f << "  \"min_acceptance\": " << cfg.minimum_acceptance_rate << ",\n";
  f << "  \"stop_reason\": \"" << result.stop_reason << "\",\n";
  f << "  \"incomplete_round_proposals\": "
    << result.incomplete_round_proposals << ",\n";
  f << "  \"incomplete_round_accepted\": "
    << result.incomplete_round_accepted << ",\n";
  f << "  \"n_particles\": " << n_particles << ",\n";
  f << "  \"threads\": " << n_threads << ",\n";
  f << "  \"calibrated_h0\": " << cal.h0 << ",\n";
  f << "  \"h0\": " << cfg.initial_threshold << ",\n";
  f << "  \"initial_proposal\": \""
    << "prior"
    << "\",\n";
  f << "  \"final_threshold\": " << last.threshold << ",\n";
  f << "  \"final_next_threshold\": " << last.next_threshold << ",\n";
  f << "  \"final_particle_ess\": " << last.particle_ess << ",\n";
  f << "  \"final_mean_gNa\": " << last.posterior_mean[0] << ",\n";
  f << "  \"final_mean_gK\": " << last.posterior_mean[1] << ",\n";
  f << "  \"final_sd_gNa\": " << last.posterior_sd[0] << ",\n";
  f << "  \"final_sd_gK\": " << last.posterior_sd[1] << "\n";
  f << "}\n";

  std::cout << "saved_results_dir=" << out_dir << "\n";
  std::cout << "final_particle_ess=" << last.particle_ess << "\n";
  std::cout << "final_mean_gNa=" << last.posterior_mean[0] << "\n";
  std::cout << "final_mean_gK=" << last.posterior_mean[1] << "\n";
  std::cout << "initial_tolerance=" << cfg.initial_threshold << "\n";
  std::cout << "initial_proposal="
            << "prior"
            << "\n";
  return 0;
}
