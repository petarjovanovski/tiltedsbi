#include "utilities.hpp"
#include "abc/neural_summary.hpp"
#include "abc/gaussian_calibration.hpp"
#include "abc/tau_cached_calibration.hpp"
#include "lv_common.hpp"
#include "sim/lv_observation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using util::splitmix64;

void print_usage() {
  std::cerr
      << "Usage: lv_calibrate_tau_cached --data-dir <path> "
         "[--calibration <path>] [--prior-csv <path>] [--theta-csv <path>] "
         "[--metadata <path>] [--obs-csv <path>] "
         "[--P <int>] [--A <int>] [--T <float>] [--obs_dt <float>] "
         "[--sigma-obs <float>] [--seed <u64>] "
         "[--theta1 <float>] [--theta3 <float>] [--x0_prey <float>] "
         "[--x0_predator <float>] [--rho-good <float>] "
         "[--elite-frac <float>] [--elite-max <int>] [--threads <int>] "
         "[--tau <float>] [--out-dir <path>]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  throw std::runtime_error(
      "lv_calibrate_tau_cached requires building with -DUSE_TORCH=ON");
#else
  std::string data_dir_raw;
  std::string calibration_raw;
  std::string prior_csv_raw;
  std::string theta_csv_raw;
  std::string metadata_raw;
  std::string obs_csv_raw;
  std::string out_dir_raw;
  int P = 50;
  int A = 10;
  double total_time = 50.0;
  double obs_dt = 1.0;
  double sigma_obs = 0.0;
  std::uint64_t seed = 42ULL;
  double theta1 = 0.5;
  double theta3 = 0.3;
  double x0_prey = 100.0;
  double x0_predator = 100.0;
  double rho_good = 0.5;
  double elite_frac = 0.01;
  double tau_fixed = -1.0;
  int elite_max = 0;
  int threads = static_cast<int>(std::thread::hardware_concurrency());
  if (threads <= 0) {
    threads = 4;
  }
  threads = std::min(threads, 4);

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--calibration" && i + 1 < argc) {
      calibration_raw = argv[++i];
    } else if (arg == "--prior-csv" && i + 1 < argc) {
      prior_csv_raw = argv[++i];
    } else if (arg == "--theta-csv" && i + 1 < argc) {
      theta_csv_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--obs-csv" && i + 1 < argc) {
      obs_csv_raw = argv[++i];
    } else if (arg == "--out-dir" && i + 1 < argc) {
      out_dir_raw = argv[++i];
    } else if (arg == "--P" && i + 1 < argc) {
      P = std::stoi(argv[++i]);
    } else if (arg == "--A" && i + 1 < argc) {
      A = std::stoi(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--obs_dt" && i + 1 < argc) {
      obs_dt = std::stod(argv[++i]);
    } else if (arg == "--sigma-obs" && i + 1 < argc) {
      sigma_obs = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--theta1" && i + 1 < argc) {
      theta1 = std::stod(argv[++i]);
    } else if (arg == "--theta3" && i + 1 < argc) {
      theta3 = std::stod(argv[++i]);
    } else if (arg == "--x0_prey" && i + 1 < argc) {
      x0_prey = std::stod(argv[++i]);
    } else if (arg == "--x0_predator" && i + 1 < argc) {
      x0_predator = std::stod(argv[++i]);
    } else if (arg == "--rho-good" && i + 1 < argc) {
      rho_good = std::stod(argv[++i]);
    } else if (arg == "--elite-frac" && i + 1 < argc) {
      elite_frac = std::stod(argv[++i]);
    } else if (arg == "--elite-max" && i + 1 < argc) {
      elite_max = std::stoi(argv[++i]);
    } else if (arg == "--tau" && i + 1 < argc) {
      tau_fixed = std::stod(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      threads = std::stoi(argv[++i]);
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
  if (!(rho_good > 0.0 && rho_good <= 1.0)) {
    throw std::runtime_error("--rho-good must satisfy 0 < x <= 1");
  }
  if (!(elite_frac > 0.0 && elite_frac <= 1.0)) {
    throw std::runtime_error("--elite-frac must satisfy 0 < x <= 1");
  }
  if (P <= 0 || A <= 0 || threads <= 0) {
    throw std::runtime_error("--P, --A, --threads must be > 0");
  }
  if (sigma_obs < 0.0) {
    throw std::runtime_error("--sigma-obs must be >= 0");
  }

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto calibration_dir = calibration_raw.empty()
                                   ? (data_dir / "gaussian_calibration")
                                   : std::filesystem::path(calibration_raw);
  const auto prior_csv = prior_csv_raw.empty()
                             ? (calibration_dir / "prior_diagnostics.csv")
                             : std::filesystem::path(prior_csv_raw);
  const auto metadata_path = metadata_raw.empty()
                                 ? (data_dir / "lightning" / "metadata.json")
                                 : std::filesystem::path(metadata_raw);
  const auto obs_csv = obs_csv_raw.empty() ? (data_dir / "lv_observed.csv")
                                           : std::filesystem::path(obs_csv_raw);

  const auto meta = abc::load_lv_metadata(metadata_path);
  const int param_dim = 1; // theta2
  if (meta.param_dim > 0 && meta.param_dim != param_dim) {
    throw std::runtime_error("metadata param_dim must be 1 (theta2)");
  }
  std::vector<std::string> param_names;
  const auto theta_rows =
      theta_csv_raw.empty()
          ? abc::read_prior_elite(prior_csv, elite_frac, elite_max, param_dim,
                                  &param_names)
          : abc::read_theta_csv_leading_columns(
                std::filesystem::path(theta_csv_raw), param_dim, &param_names);
  abc::CalibrationData cal = abc::load_calibration(calibration_dir);
  const auto out_dir =
      out_dir_raw.empty()
          ? (calibration_dir / ("tau_cached_P" + std::to_string(P) + "_N" +
                                std::to_string(theta_rows.size())))
          : std::filesystem::path(out_dir_raw);
  std::filesystem::create_directories(out_dir);

  const std::array<double, 2> x0 = {x0_prey, x0_predator};
  std::vector<abc::CachedTauBank> banks(theta_rows.size());
  std::atomic<int> next_idx{0};
  std::atomic<int> completed{0};
  const int n_workers =
      std::max(1, std::min(threads, static_cast<int>(theta_rows.size())));
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));

  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&, w]() {
      abc::NeuralSummary summary;
      summary.load(meta.torchscript.string(), 2, meta.data_length);
      while (true) {
        const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (i >= static_cast<int>(theta_rows.size())) {
          break;
        }
        const auto &theta_row = theta_rows[static_cast<std::size_t>(i)];
        const std::vector<double> theta = {theta1, theta_row[0], theta3};
        abc::Tensor3f bank_x;
        bank_x.n = static_cast<std::size_t>(P);
        bank_x.d = 2;
        bank_x.l = static_cast<std::size_t>(meta.data_length);
        bank_x.data.assign(bank_x.n * bank_x.d * bank_x.l, 0.0f);
        for (int j = 0; j < P; ++j) {
          const std::uint64_t sim_seed =
              splitmix64(seed + 1000003ULL * i + j);
          const auto latent = lv_common::simulate_stranglt(theta.data(), sim_seed, A,
                                                   total_time, obs_dt, x0);
          const auto traj =
              sim::observe_lv_full(latent, sigma_obs, sim_seed);
          const std::size_t base =
              static_cast<std::size_t>(j) * bank_x.d * bank_x.l;
          for (std::size_t t = 0; t < bank_x.l; ++t) {
            bank_x.data[base + t] = static_cast<float>(traj[t]);
            bank_x.data[base + bank_x.l + t] =
                static_cast<float>(traj[bank_x.l + t]);
          }
        }
        abc::preprocess_paths(bank_x, meta.log_input, meta.clip_input_max);
        const abc::Matrix s_bank = abc::summarize_paths(summary, bank_x);
        const abc::Matrix z_bank =
            abc::whiten_rows(s_bank, cal.mu_ref, cal.chol);
        banks[static_cast<std::size_t>(i)].theta =
            theta_rows[static_cast<std::size_t>(i)];
        banks[static_cast<std::size_t>(i)].q =
            abc::mahal_q_rows(z_bank, cal.z_obs, cal.R_inv);
        double rb = 0.0;
        for (double q : banks[static_cast<std::size_t>(i)].q) {
          rb += std::exp(-0.5 * q / (cal.h0 * cal.h0));
        }
        banks[static_cast<std::size_t>(i)].rb_score =
            rb / static_cast<double>(P);
        const int c = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((c % 100) == 0 || c == static_cast<int>(theta_rows.size())) {
          std::cout << "cached_banks " << c << " / " << theta_rows.size()
                    << "\n"
                    << std::flush;
        }
      }
    });
  }
  for (auto &th : workers) {
    th.join();
  }

  const auto &cached_banks = banks;
  const double ess_threshold = rho_good * static_cast<double>(P);
  double tau_lo = abc::nan();
  double tau_hi = abc::nan();
  const double tau_selected = tau_fixed > 0.0
                                  ? tau_fixed
                                  : abc::find_tau_root(cached_banks,
                                                       ess_threshold, tau_lo,
                                                       tau_hi);
  if (tau_fixed > 0.0) {
    tau_lo = tau_fixed * 0.5;
    tau_hi = tau_fixed * 2.0;
  }
  const auto tau_selected_summary =
      abc::summarize_tau(cached_banks, tau_selected);
  // Isotropic guide in the whitened summary space.
  cal.guide_R = cal.R;
  cal.guide_R_inv = cal.R_inv;
  abc::write_matrix_csv(out_dir / "guide_R.csv", cal.guide_R);
  abc::write_cached_q_csv(out_dir / "cached_q.csv", cached_banks, param_names);
  abc::write_per_theta_tau_csv(out_dir / "per_theta_tau.csv", cached_banks,
                               param_names, tau_selected);
  abc::write_tau_curve_csv(out_dir / "tau_curve.csv", cached_banks,
                           ess_threshold, tau_lo, tau_hi);
  {
    std::ofstream f(out_dir / "tau_selected.txt");
    if (!f) {
      throw std::runtime_error("Could not open tau_selected.txt for writing");
    }
    f << tau_selected << "\n";
  }

  cal.c_selected = tau_selected;
  abc::save_calibration(out_dir, cal, {tau_selected}, data_dir.string(),
                        meta.torchscript.string(), metadata_path.string(),
                        meta.x_bin.string(), meta.theta_bin.string(),
                        obs_csv.string());

  {
    std::ofstream f(out_dir / "tau_summary.json");
    if (!f) {
      throw std::runtime_error("Could not open tau_summary.json for writing");
    }
    f << "{\n";
    f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
    f << "  \"model\": \"lv\",\n";
    f << "  \"theta_mode\": \"theta2\",\n";
    f << "  \"method\": \"stranglt\",\n";
    f << "  \"A\": " << A << ",\n";
    f << "  \"T\": " << total_time << ",\n";
    f << "  \"obs_dt\": " << obs_dt << ",\n";
    f << "  \"sigma_obs\": " << sigma_obs << ",\n";
    f << "  \"theta1_fixed\": " << theta1 << ",\n";
    f << "  \"theta3_fixed\": " << theta3 << ",\n";
    f << "  \"calibration_dir\": \"" << calibration_dir.string() << "\",\n";
    f << "  \"prior_csv\": \"" << prior_csv.string() << "\",\n";
    if (!theta_csv_raw.empty()) {
      f << "  \"theta_csv\": \"" << theta_csv_raw << "\",\n";
    }
    f << "  \"n_theta\": " << theta_rows.size() << ",\n";
    f << "  \"P\": " << P << ",\n";
    f << "  \"h0\": " << cal.h0 << ",\n";
    f << "  \"rho_good\": " << rho_good << ",\n";
    f << "  \"ess_threshold\": " << ess_threshold << ",\n";
    f << "  \"ess_rule\": \"median\",\n";
    f << "  \"elite_frac\": " << elite_frac << ",\n";
    f << "  \"elite_max\": " << elite_max << ",\n";
    f << "  \"threads\": " << n_workers << ",\n";
    f << "  \"guide_shape_mode\": \""
      << "isotropic" << "\",\n";
    f << "  \"tau_lo\": " << tau_lo << ",\n";
    f << "  \"tau_hi\": " << tau_hi << ",\n";
    f << "  \"tau_squared_internal\": " << tau_selected << ",\n";
    f << "  \"tau_selected\": " << tau_selected << ",\n";
    f << "  \"tau_paper\": " << std::sqrt(tau_selected) << ",\n";
    f << "  \"guide_R\": [";
    for (std::size_t i = 0; i < cal.guide_R.rows; ++i) {
      if (i) {
        f << ", ";
      }
      f << "[";
      for (std::size_t j = 0; j < cal.guide_R.cols; ++j) {
        if (j) {
          f << ", ";
        }
        f << cal.guide_R(i, j);
      }
      f << "]";
    }
    f << "],\n";
    f << "  \"q10_ess_at_tau\": " << tau_selected_summary.q10_ess << ",\n";
    f << "  \"median_ess_at_tau\": " << tau_selected_summary.median_ess
      << ",\n";
    f << "  \"q10_r_p_at_tau\": "
      << (tau_selected_summary.q10_ess / static_cast<double>(P)) << ",\n";
    f << "  \"median_r_p_at_tau\": "
      << (tau_selected_summary.median_ess / static_cast<double>(P)) << ",\n";
    f << "  \"median_free_energy_at_tau\": "
      << tau_selected_summary.median_free_energy << ",\n";
    f << "  \"median_max_rho_at_tau\": " << tau_selected_summary.median_max_rho
      << "\n";
    f << "}\n";
  }

  std::cout << "saved_tau_dir=\"" << out_dir.string() << "\"\n";
  std::cout << "tau_squared_internal=" << tau_selected << "\n";
  std::cout << "tau_selected=" << tau_selected << "\n";
  std::cout << "tau_paper=" << std::sqrt(tau_selected) << "\n";
  std::cout << "n_theta=" << theta_rows.size() << "\n";
  return 0;
#endif
}
