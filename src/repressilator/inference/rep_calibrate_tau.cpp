#include "rep_common.hpp"
#include "utilities.hpp"
#include "abc/gaussian_calibration.hpp"
#include "abc/tau_cached_calibration.hpp"

#ifdef USE_TORCH
#include <torch/torch.h>
#endif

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
      << "Usage: rep_calibrate_tau --data-dir <path> "
         "[--calibration <path>] [--prior-csv <path>] [--metadata <path>] "
         "[--P <int>] [--A <int>] [--T <float>] [--obs-dt <float>] "
         "[--K <float>] [--gamma <float>] [--x0 <M1 P1 M2 P2 M3 P3>] "
         "[--seed <u64>] [--rho-good <float>] [--elite-frac <float>] "
         "[--elite-max <int>] [--threads <int>] [--out-dir <path>]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  throw std::runtime_error(
      "rep_calibrate_tau requires building with -DUSE_TORCH=ON");
#else
  std::string data_dir_raw;
  std::string calibration_raw;
  std::string prior_csv_raw;
  std::string metadata_raw;
  std::string out_dir_raw;
  int P = 50;
  int A = 10;
  double total_time = 10.0;
  double obs_dt = 0.2;
  constexpr int obs_dim = 3; // proteins P1, P2, P3
  double K_fixed = 20.0;
  double gamma_fixed = 1.0;
  std::array<double, 6> x0 = {0.0, 40.0, 0.0, 20.0, 0.0, 60.0};
  std::uint64_t seed = 42ULL;
  double rho_good = 0.5;
  double elite_frac = 0.005;
  int elite_max = 0;
  int threads = static_cast<int>(std::thread::hardware_concurrency());
  if (threads <= 0)
    threads = 1;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--calibration" && i + 1 < argc) {
      calibration_raw = argv[++i];
    } else if (arg == "--prior-csv" && i + 1 < argc) {
      prior_csv_raw = argv[++i];
    } else if (arg == "--metadata" && i + 1 < argc) {
      metadata_raw = argv[++i];
    } else if (arg == "--P" && i + 1 < argc) {
      P = std::stoi(argv[++i]);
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
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--rho-good" && i + 1 < argc) {
      rho_good = std::stod(argv[++i]);
    } else if (arg == "--elite-frac" && i + 1 < argc) {
      elite_frac = std::stod(argv[++i]);
    } else if (arg == "--elite-max" && i + 1 < argc) {
      elite_max = std::stoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      threads = std::stoi(argv[++i]);
    } else if (arg == "--out-dir" && i + 1 < argc) {
      out_dir_raw = argv[++i];
    } else if (arg == "--x0" && i + 6 < argc) {
      for (int k = 0; k < 6; ++k) x0[k] = std::stod(argv[++i]);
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
  if (!(rho_good > 0.0 && rho_good <= 1.0))
    throw std::runtime_error("--rho-good must satisfy 0 < x <= 1");
  if (!(elite_frac > 0.0 && elite_frac <= 1.0))
    throw std::runtime_error("--elite-frac must satisfy 0 < x <= 1");
  if (P <= 0 || A <= 0 || threads <= 0)
    throw std::runtime_error("--P, --A, --threads must be > 0");

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto calibration_dir =
      calibration_raw.empty() ? (data_dir / "gaussian_calibration")
                              : std::filesystem::path(calibration_raw);
  const auto prior_csv =
      prior_csv_raw.empty() ? (calibration_dir / "prior_diagnostics.csv")
                            : std::filesystem::path(prior_csv_raw);
  const auto metadata_path =
      metadata_raw.empty() ? (data_dir / "lightning" / "metadata.json")
                           : std::filesystem::path(metadata_raw);

  const auto meta = abc::load_dataset_metadata(metadata_path);
  // theta = (alpha, n, beta); alpha0 = 1, K and gamma fixed.
  constexpr int param_dim = 3;
  if (meta.param_dim != param_dim || meta.obs_dim != obs_dim) {
    throw std::runtime_error("Expected metadata with param_dim 3, obs_dim 3");
  }

  const auto theta_rows = abc::read_prior_elite(prior_csv, elite_frac,
                                                elite_max, param_dim, nullptr);
  abc::CalibrationData cal = abc::load_calibration(calibration_dir);

  const auto out_dir =
      out_dir_raw.empty()
          ? (calibration_dir /
             ("tau_cached_P" + std::to_string(P) + "_top0p5pct_iso"))
          : std::filesystem::path(out_dir_raw);
  std::filesystem::create_directories(out_dir);



  const std::size_t n_theta = theta_rows.size();
  const std::size_t n_sims  = n_theta * static_cast<std::size_t>(P);
  const std::size_t dl      = static_cast<std::size_t>(obs_dim) *
                               static_cast<std::size_t>(meta.data_length);

  const int n_workers =
      std::max(1, std::min(threads, static_cast<int>(n_theta)));

  // Phase 1: simulate all trajectories in parallel into one big buffer.
  abc::Tensor3f big_x;
  big_x.n = n_sims;
  big_x.d = static_cast<std::size_t>(obs_dim);
  big_x.l = static_cast<std::size_t>(meta.data_length);
  big_x.data.assign(n_sims * dl, 0.0f);

  {
    std::atomic<int> next_idx{0};
    std::atomic<int> completed{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_workers));
    for (int w = 0; w < n_workers; ++w) {
      workers.emplace_back([&]() {
        while (true) {
          const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (i >= static_cast<int>(n_theta)) break;
          const auto &row = theta_rows[static_cast<std::size_t>(i)];
          const double theta_full[6] = {1.0,     row[0], K_fixed,
                                        row[1],  row[2], gamma_fixed};
          for (int j = 0; j < P; ++j) {
            const std::uint64_t sim_seed =
                splitmix64(seed + 1000003ULL * static_cast<std::uint64_t>(i) +
                           static_cast<std::uint64_t>(j));
            const auto y = rep_common::proteins(rep_common::simulate_split(
                theta_full, sim_seed, A, total_time, obs_dt, x0));
            const std::size_t base =
                (static_cast<std::size_t>(i) * static_cast<std::size_t>(P) +
                 static_cast<std::size_t>(j)) * dl;
            for (std::size_t k = 0; k < dl; ++k)
              big_x.data[base + k] = static_cast<float>(y[k]);
          }
          const int c = completed.fetch_add(1, std::memory_order_relaxed) + 1;
          if ((c % 100) == 0 || c == static_cast<int>(n_theta))
            std::cout << "simulated " << c << " / " << n_theta
                      << "\n" << std::flush;
        }
      });
    }
    for (auto &th : workers) th.join();
  }

  // Phase 2: single batched network pass.
  std::cout << "running network on " << n_sims << " trajectories...\n" << std::flush;
  abc::preprocess_paths(big_x, meta.log_input, meta.clip_input_max);
  abc::NeuralSummary summary;
  summary.load(meta.torchscript.string(), obs_dim, meta.data_length);
  const abc::Matrix s_all = abc::summarize_paths(summary, big_x);
  std::cout << "network done\n" << std::flush;

  // Phase 3: compute scores per theta.
  std::vector<abc::CachedTauBank> banks(n_theta);
  for (std::size_t i = 0; i < n_theta; ++i) {
    // Extract rows [i*P .. (i+1)*P) from s_all.
    abc::Matrix s_bank;
    s_bank.rows = static_cast<std::size_t>(P);
    s_bank.cols = s_all.cols;
    s_bank.data.assign(
        s_all.data.begin() + static_cast<std::ptrdiff_t>(i) * P * s_all.cols,
        s_all.data.begin() + static_cast<std::ptrdiff_t>(i + 1) * P * s_all.cols);
    const abc::Matrix z_bank = abc::whiten_rows(s_bank, cal.mu_ref, cal.chol);
    banks[i].theta = theta_rows[i];
    banks[i].q = abc::euclidean_q_rows(z_bank, cal.z_obs);
    double rb = 0.0;
    for (double q : banks[i].q)
      rb += std::exp(-0.5 * q / (cal.h0 * cal.h0));
    banks[i].rb_score = rb / static_cast<double>(P);
  }

  const double ess_threshold = rho_good * static_cast<double>(P);
  double tau_lo = abc::nan();
  double tau_hi = abc::nan();
  const double tau_selected =
      abc::find_tau_root(banks, ess_threshold, tau_lo, tau_hi);
  const auto tau_summary = abc::summarize_tau(banks, tau_selected);

  cal.guide_R = cal.R;
  cal.guide_R_inv = cal.R_inv;
  cal.c_selected = tau_selected;

  const std::vector<std::string> param_names = {"alpha", "n", "beta"};
  abc::write_cached_q_csv(out_dir / "cached_q.csv", banks, param_names);
  abc::write_per_theta_tau_csv(out_dir / "per_theta_tau.csv", banks,
                               param_names, tau_selected);
  abc::write_tau_curve_csv(out_dir / "tau_curve.csv", banks, ess_threshold,
                           tau_lo, tau_hi);
  abc::write_matrix_csv(out_dir / "guide_R.csv", cal.guide_R);
  {
    std::ofstream f(out_dir / "tau_selected.txt");
    if (!f)
      throw std::runtime_error("Could not open tau_selected.txt");
    f << tau_selected << "\n";
  }

  abc::save_calibration(out_dir, cal, {tau_selected}, data_dir.string(),
                        meta.torchscript.string(), metadata_path.string(),
                        meta.x_bin.string(), meta.theta_bin.string(), "");

  {
    std::ofstream f(out_dir / "tau_summary.json");
    if (!f)
      throw std::runtime_error("Could not open tau_summary.json");
    f << "{\n";
    f << "  \"workflow\": \"rep_tau_cached_isotropic\",\n";
    f << "  \"method\": \"split\",\n";
    f << "  \"data_dir\": \"" << data_dir.string() << "\",\n";
    f << "  \"calibration_dir\": \"" << calibration_dir.string() << "\",\n";
    f << "  \"prior_csv\": \"" << prior_csv.string() << "\",\n";
    f << "  \"n_theta\": " << theta_rows.size() << ",\n";
    f << "  \"P\": " << P << ",\n";
    f << "  \"A\": " << A << ",\n";
    f << "  \"T\": " << total_time << ",\n";
    f << "  \"obs_dt\": " << obs_dt << ",\n";
    f << "  \"h0\": " << cal.h0 << ",\n";
    f << "  \"rho_good\": " << rho_good << ",\n";
    f << "  \"ess_threshold\": " << ess_threshold << ",\n";
    f << "  \"ess_rule\": \"median\",\n";
    f << "  \"elite_frac\": " << elite_frac << ",\n";
    f << "  \"elite_max\": " << elite_max << ",\n";
    f << "  \"n_elite_used\": " << theta_rows.size() << ",\n";
    f << "  \"seed\": " << seed << ",\n";
    f << "  \"threads\": " << n_workers << ",\n";
    f << "  \"tau_lo\": " << tau_lo << ",\n";
    f << "  \"tau_hi\": " << tau_hi << ",\n";
    f << "  \"tau_squared_internal\": " << tau_selected << ",\n";
    f << "  \"tau_selected\": " << tau_selected << ",\n";
    f << "  \"tau_paper\": " << std::sqrt(tau_selected) << ",\n";
    f << "  \"q10_ess_at_tau\": " << tau_summary.q10_ess << ",\n";
    f << "  \"median_ess_at_tau\": " << tau_summary.median_ess << ",\n";
    f << "  \"q10_r_p_at_tau\": "
      << (tau_summary.q10_ess / static_cast<double>(P)) << ",\n";
    f << "  \"median_r_p_at_tau\": "
      << (tau_summary.median_ess / static_cast<double>(P)) << ",\n";
    f << "  \"median_free_energy_at_tau\": " << tau_summary.median_free_energy
      << ",\n";
    f << "  \"median_max_rho_at_tau\": " << tau_summary.median_max_rho << "\n";
    f << "}\n";
  }

  std::cout << "saved_tau_dir=\"" << out_dir.string() << "\"\n";
  std::cout << "tau_selected=" << tau_selected << "\n";
  std::cout << "n_theta=" << theta_rows.size() << "\n";
  return 0;
#endif
}
