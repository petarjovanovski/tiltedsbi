// Bank ABC-SMC for (gNa, gK) of the stochastic Hodgkin--Huxley model with
// seven hand-written voltage summaries (inferential-stability experiments).
#include "utilities.hpp"
#include "abc/bank_abc_smc.hpp"
#include "abc/bank_output.hpp"
#include "abc/gaussian_calibration.hpp"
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
    return sim::simulate_hh_em_path(theta, x0, total_time, dt, seed).traj;
  }
  if (solver == "ls") {
    return sim::simulate_hh_ls_path(theta, x0, total_time, dt, seed).traj;
  }
  if (solver == "lt") {
    return sim::simulate_hh_lt_path(theta, x0, total_time, dt, seed).traj;
  }
  if (solver == "milstein") {
    return sim::simulate_hh_milstein_path(theta, x0, total_time, dt, seed).traj;
  }
  throw std::runtime_error("solver must be one of: em, ls, lt, milstein");
}

abc::Matrix summarize_hh_batch(abc::Tensor3f x,
                               const sim::HHVoltageSummaryConfig &sum_cfg,
                               int n_threads) {
  if (x.d != HH::dim) {
    throw std::runtime_error("summarize_hh_batch: obs_dim mismatch");
  }
  abc::Matrix out(x.n, 7, 0.0);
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
         "[--initial-proposal-gNa-lo <float>] "
         "[--initial-proposal-gNa-hi <float>] "
         "[--initial-proposal-gK-lo <float>] "
         "[--initial-proposal-gK-hi <float>] "
         "[--initial-proposal-prior-mix <float>] "
         "[--initial-particles-csv <path>] "
         "[--initial-proposal-max-centers <int>] "
         "[--eval-batch <int>] [--out-dir <path>]\n";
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
  int eval_batch_size = 500;
  int proposal_cap_factor = 100;
  double min_acceptance = 0.015;
  double initial_tolerance = abc::nan();
  double initial_gNa_lo = abc::nan();
  double initial_gNa_hi = abc::nan();
  double initial_gK_lo = abc::nan();
  double initial_gK_hi = abc::nan();
  double initial_prior_mix = 0.05;
  std::string initial_particles_csv_raw;
  int initial_proposal_max_centers = 2000;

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
    } else if (arg == "--initial-proposal-gNa-lo" && i + 1 < argc) {
      initial_gNa_lo = std::stod(argv[++i]);
    } else if (arg == "--initial-proposal-gNa-hi" && i + 1 < argc) {
      initial_gNa_hi = std::stod(argv[++i]);
    } else if (arg == "--initial-proposal-gK-lo" && i + 1 < argc) {
      initial_gK_lo = std::stod(argv[++i]);
    } else if (arg == "--initial-proposal-gK-hi" && i + 1 < argc) {
      initial_gK_hi = std::stod(argv[++i]);
    } else if (arg == "--initial-proposal-prior-mix" && i + 1 < argc) {
      initial_prior_mix = std::stod(argv[++i]);
    } else if (arg == "--initial-particles-csv" && i + 1 < argc) {
      initial_particles_csv_raw = argv[++i];
    } else if (arg == "--initial-proposal-max-centers" && i + 1 < argc) {
      initial_proposal_max_centers = std::stoi(argv[++i]);
    } else if (arg == "--eval-batch" && i + 1 < argc) {
      eval_batch_size = std::stoi(argv[++i]);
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
  if (n_threads <= 0 || eval_batch_size <= 0) {
    throw std::runtime_error("--threads and --eval-batch must be > 0");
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
  if (!(initial_prior_mix >= 0.0 && initial_prior_mix <= 1.0)) {
    throw std::runtime_error("--initial-proposal-prior-mix must be in [0, 1]");
  }
  if (initial_proposal_max_centers <= 0) {
    throw std::runtime_error("--initial-proposal-max-centers must be > 0");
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
  double summary_dt = abc::json_number(meta_text, "summary_dt", dt);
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
  if (!(summary_dt > 0.0)) {
    summary_dt = dt;
  }
  if (cal.summary_dim != 7) {
    throw std::runtime_error("hh_guided_abc_smc expects summary_dim=7");
  }
  const bool initial_box_proposal =
      std::isfinite(initial_gNa_lo) || std::isfinite(initial_gNa_hi) ||
      std::isfinite(initial_gK_lo) || std::isfinite(initial_gK_hi);
  if (initial_box_proposal &&
      !(std::isfinite(initial_gNa_lo) && std::isfinite(initial_gNa_hi) &&
        std::isfinite(initial_gK_lo) && std::isfinite(initial_gK_hi))) {
    throw std::runtime_error(
        "All four initial-proposal bounds must be provided together");
  }
  if (initial_box_proposal &&
      (!(initial_gNa_hi > initial_gNa_lo) ||
       !(initial_gK_hi > initial_gK_lo) ||
       initial_gNa_lo < prior_gNa_lo || initial_gNa_hi > prior_gNa_hi ||
       initial_gK_lo < prior_gK_lo || initial_gK_hi > prior_gK_hi)) {
    throw std::runtime_error(
        "Initial-proposal bounds must lie inside the full prior");
  }
  if (initial_box_proposal && !initial_particles_csv_raw.empty()) {
    throw std::runtime_error(
        "Choose either initial proposal bounds or --initial-particles-csv");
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
  sum_cfg.dt = summary_dt;
  sum_cfg.spike_threshold = spike_threshold;
  sum_cfg.rest_threshold = rest_threshold;

  abc::ParamConfig config;
  config.theta_fixed = {50.0, 5.0, gL_fixed};
  config.random_idx = {0, 1};
  config.prior = {
      abc::UniformPrior{prior_gNa_lo, prior_gNa_hi},
      abc::UniformPrior{prior_gK_lo, prior_gK_hi},
  };

  std::shared_ptr<const abc::LogitParticleCloudProposal> initial_cloud;
  if (!initial_particles_csv_raw.empty()) {
    auto source_particles = abc::load_weighted_particle_cloud_csv(
        initial_particles_csv_raw, {"gNa", "gK"});
    initial_cloud = std::make_shared<abc::LogitParticleCloudProposal>(
        config, std::move(source_particles), initial_prior_mix,
        static_cast<std::size_t>(initial_proposal_max_centers));
  }

  abc::BankABCSMCConfig cfg;
  cfg.n_particles = n_particles;
  cfg.n_rounds = rounds;
  cfg.bank_size = bank_size;
  cfg.n_threads = n_threads;
  cfg.eval_batch_size = eval_batch_size;
  cfg.obs_dim = HH::dim;
  cfg.data_length = static_cast<int>(sim::hh_time_grid(total_time, dt).size());
  cfg.seed = splitmix64(seed ^ 0x4848414243ULL);
  cfg.h0 = std::isfinite(initial_tolerance) ? initial_tolerance : cal.h0;
  cfg.c_selected = cal.c_selected;
  cfg.cap_factor = proposal_cap_factor;
  cfg.min_acceptance = min_acceptance;
  if (initial_box_proposal) {
    cfg.initial_proposal_box = {
        abc::UniformPrior{initial_gNa_lo, initial_gNa_hi},
        abc::UniformPrior{initial_gK_lo, initial_gK_hi},
    };
    cfg.initial_proposal_prior_mix = initial_prior_mix;
  }
  cfg.initial_particle_proposal = initial_cloud;

  const auto out_dir =
      out_dir_raw.empty() ? (data_dir / "abc_smc")
                          : std::filesystem::path(out_dir_raw);

  std::filesystem::create_directories(out_dir);
  const std::vector<std::string> param_names = {"gNa", "gK"};
  cfg.round_callback = [&](const abc::BankRoundResult &round) {
    abc::write_round_files(out_dir, round, param_names, bank_size);
  };

  auto simulate_path = [&](const std::vector<double> &theta_full,
                           std::uint64_t sim_seed) {
    return simulate_hh(solver, theta_full.data(), x0, total_time, dt, sim_seed);
  };
  auto summarize_batch = [&](abc::Tensor3f x) {
    return summarize_hh_batch(std::move(x), sum_cfg, n_threads);
  };

  const auto result =
      abc::guided_abc_smc(config, cal, cfg, simulate_path, summarize_batch);
  if (result.rounds.empty()) {
    throw std::runtime_error("No valid ABC-SMC rounds completed");
  }
  abc::write_round_summary_csv(out_dir / "round_summary.csv", result,
                               param_names, bank_size);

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
  f << "  \"min_acceptance\": " << cfg.min_acceptance << ",\n";
  f << "  \"stop_reason\": \"" << result.stop_reason << "\",\n";
  f << "  \"incomplete_round_proposals\": "
    << result.incomplete_round_proposals << ",\n";
  f << "  \"incomplete_round_accepted\": "
    << result.incomplete_round_accepted << ",\n";
  f << "  \"n_particles\": " << n_particles << ",\n";
  f << "  \"threads\": " << n_threads << ",\n";
  f << "  \"eval_batch_size\": " << eval_batch_size << ",\n";
  f << "  \"calibrated_h0\": " << cal.h0 << ",\n";
  f << "  \"h0\": " << cfg.h0 << ",\n";
  f << "  \"initial_proposal\": \""
    << (initial_cloud ? "logit_particle_cloud_prior_mixture"
                      : (initial_box_proposal ? "uniform_box_prior_mixture"
                                              : "prior"))
    << "\",\n";
  f << "  \"initial_proposal_prior_mix\": " << initial_prior_mix << ",\n";
  if (initial_cloud) {
    f << "  \"initial_particles_csv\": \"" << initial_particles_csv_raw
      << "\",\n";
    f << "  \"initial_proposal_centers\": " << initial_cloud->center_count()
      << ",\n";
  }
  if (initial_box_proposal) {
    f << "  \"initial_proposal_gNa\": [" << initial_gNa_lo << ", "
      << initial_gNa_hi << "],\n";
    f << "  \"initial_proposal_gK\": [" << initial_gK_lo << ", "
      << initial_gK_hi << "],\n";
  }
  f << "  \"final_h\": " << last.h << ",\n";
  f << "  \"final_h_next\": " << last.h_next << ",\n";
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
  std::cout << "initial_tolerance=" << cfg.h0 << "\n";
  std::cout << "initial_proposal="
            << (initial_cloud ? "logit_particle_cloud_prior_mixture"
                              : (initial_box_proposal
                                     ? "uniform_box_prior_mixture"
                                     : "prior"))
            << "\n";
  return 0;
}
