#include "abc/neural_summary.hpp"
#include "abc/bank_abc_smc.hpp"
#include "abc/gaussian_calibration.hpp"
#include "abc/tau_cached_calibration.hpp"
#include "nfkb_common.hpp"

#include <algorithm>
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

void print_usage() {
  std::cerr
      << "Usage: nfkb_calibrate_tau --data-dir <path> "
         "[--calibration <path>] [--prior-csv <path>] "
         "[--out-dir <path>] [--P <int>] [--A <int>] [--T <float>] "
         "[--obs-dt <float>] [--omega <float>] [--seed <u64>] "
         "[--elite-max <int>] [--rho-good <float>] [--threads <int>]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  throw std::runtime_error(
      "nfkb_calibrate_tau requires building with -DUSE_TORCH=ON");
#else
  std::string data_dir_raw;
  std::string calibration_raw;
  std::string prior_csv_raw;
  std::string out_dir_raw;
  int bank_size = 50;
  int A = 40;
  double total_time = 200.0;
  double obs_dt = 5.0;
  double omega = 10000.0;
  std::uint64_t seed = 4203ULL;
  int elite_max = 500;
  double rho_good = 0.5;
  int threads = static_cast<int>(std::thread::hardware_concurrency());
  if (threads <= 0) {
    threads = 1;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--data-dir" && i + 1 < argc) {
      data_dir_raw = argv[++i];
    } else if (arg == "--calibration" && i + 1 < argc) {
      calibration_raw = argv[++i];
    } else if (arg == "--prior-csv" && i + 1 < argc) {
      prior_csv_raw = argv[++i];
    } else if (arg == "--out-dir" && i + 1 < argc) {
      out_dir_raw = argv[++i];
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
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--elite-max" && i + 1 < argc) {
      elite_max = std::stoi(argv[++i]);
    } else if (arg == "--rho-good" && i + 1 < argc) {
      rho_good = std::stod(argv[++i]);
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
    throw std::runtime_error("--data-dir is required");
  }
  if (bank_size <= 0 || A <= 0 || elite_max <= 0 || threads <= 0 ||
      !(total_time > 0.0) || !(obs_dt > 0.0) || !(omega > 0.0) ||
      !(rho_good > 0.0 && rho_good <= 1.0)) {
    throw std::runtime_error("Invalid calibration arguments");
  }

  const auto data_dir = std::filesystem::path(data_dir_raw);
  const auto calibration_dir =
      calibration_raw.empty() ? data_dir / "gaussian_calibration"
                              : std::filesystem::path(calibration_raw);
  const auto metadata_path = data_dir / "lightning" / "metadata.json";
  const auto prior_csv =
      prior_csv_raw.empty() ? calibration_dir / "prior_diagnostics.csv"
                            : std::filesystem::path(prior_csv_raw);
  const auto out_dir =
      out_dir_raw.empty()
          ? calibration_dir / ("tau_cached_P" + std::to_string(bank_size) +
                               "_top" + std::to_string(elite_max) +
                               "_medianR0p5")
          : std::filesystem::path(out_dir_raw);

  const auto meta = abc::load_dataset_metadata(metadata_path);
  if (meta.param_dim != 4 || meta.obs_dim != 11 || meta.data_length <= 0) {
    throw std::runtime_error("Expected fixed-TNFKB full11 metadata");
  }
  std::vector<std::string> param_names;
  const auto theta_rows =
      abc::read_prior_elite(prior_csv, 1.0, elite_max, 4, &param_names);
  if (static_cast<int>(theta_rows.size()) != elite_max) {
    throw std::runtime_error("Did not load the requested elite count");
  }
  abc::CalibrationData cal = abc::load_calibration(calibration_dir);
  std::filesystem::create_directories(out_dir);
  nfkb_common::NF::set_omega(omega);

  const std::size_t n_theta = theta_rows.size();
  const std::size_t n_sims = n_theta * static_cast<std::size_t>(bank_size);
  const std::size_t path_size = 11 * static_cast<std::size_t>(meta.data_length);
  abc::Tensor3f paths;
  paths.n = n_sims;
  paths.d = 11;
  paths.l = static_cast<std::size_t>(meta.data_length);
  paths.data.assign(n_sims * path_size, 0.0f);

  std::atomic<int> next_index{0};
  std::atomic<int> completed{0};
  const int n_workers =
      std::max(1, std::min(threads, static_cast<int>(n_theta)));
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));
  for (int worker = 0; worker < n_workers; ++worker) {
    workers.emplace_back([&]() {
      while (true) {
        const int i = next_index.fetch_add(1, std::memory_order_relaxed);
        if (i >= static_cast<int>(n_theta)) {
          break;
        }
        const auto &row = theta_rows[static_cast<std::size_t>(i)];
        const double theta[5] = {0.08, row[0], row[1], row[2], row[3]};
        for (int j = 0; j < bank_size; ++j) {
          const auto trajectory = nfkb_common::simulate_kickdriftkick(
              theta,
              nfkb_common::splitmix64(
                  seed + 1000003ULL * static_cast<std::uint64_t>(i) +
                  static_cast<std::uint64_t>(j)),
              A, total_time, obs_dt);
          const std::size_t base =
              (static_cast<std::size_t>(i) *
                   static_cast<std::size_t>(bank_size) +
               static_cast<std::size_t>(j)) *
              path_size;
          for (std::size_t k = 0; k < path_size; ++k) {
            paths.data[base + k] = static_cast<float>(trajectory[k]);
          }
        }
        const int done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        if (done % 50 == 0 || done == static_cast<int>(n_theta)) {
          std::cout << "cached banks " << done << " / " << n_theta << "\n"
                    << std::flush;
        }
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }

  abc::preprocess_paths(paths, meta.log_input, meta.clip_input_max);
  abc::NeuralSummary summary;
  summary.load(meta.torchscript.string(), 11, meta.data_length);
  const abc::Matrix summarized = abc::summarize_paths(summary, paths);

  std::vector<abc::CachedTauBank> banks(n_theta);
  for (std::size_t i = 0; i < n_theta; ++i) {
    const abc::Matrix summary_bank = abc::row_block(
        summarized, i * static_cast<std::size_t>(bank_size),
        static_cast<std::size_t>(bank_size));
    const abc::Matrix whitened =
        abc::whiten_rows(summary_bank, cal.mu_ref, cal.chol);
    banks[i].theta = theta_rows[i];
    banks[i].q = abc::euclidean_q_rows(whitened, cal.z_obs);
    double rb_score = 0.0;
    for (double q : banks[i].q) {
      rb_score += std::exp(-0.5 * q / (cal.h0 * cal.h0));
    }
    banks[i].rb_score = rb_score / static_cast<double>(bank_size);
  }

  const double ess_threshold = rho_good * static_cast<double>(bank_size);
  double tau_lo = abc::nan();
  double tau_hi = abc::nan();
  const double tau_selected =
      abc::find_tau_root(banks, ess_threshold, tau_lo, tau_hi);
  const auto tau_summary = abc::summarize_tau(banks, tau_selected);

  cal.guide_R = cal.R;
  cal.guide_R_inv = cal.R_inv;
  cal.c_selected = tau_selected;
  abc::write_cached_q_csv(out_dir / "cached_q.csv", banks, param_names);
  abc::write_per_theta_tau_csv(out_dir / "per_theta_tau.csv", banks,
                               param_names, tau_selected);
  abc::write_tau_curve_csv(out_dir / "tau_curve.csv", banks, ess_threshold,
                           tau_lo, tau_hi);
  abc::write_matrix_csv(out_dir / "guide_R.csv", cal.guide_R);
  {
    std::ofstream output(out_dir / "tau_selected.txt");
    output << tau_selected << "\n";
  }
  abc::save_calibration(out_dir, cal, {tau_selected}, data_dir.string(),
                        meta.torchscript.string(), metadata_path.string(),
                        meta.x_bin.string(), meta.theta_bin.string(), "");

  {
    std::ofstream output(out_dir / "tau_summary.json");
    output << "{\n"
           << "  \"workflow\": \"nfkb_tau_cached_isotropic\",\n"
           << "  \"simulator\": \"ndn\",\n"
           << "  \"A\": " << A << ",\n"
           << "  \"T\": " << total_time << ",\n"
           << "  \"obs_dt\": " << obs_dt << ",\n"
           << "  \"omega\": " << omega << ",\n"
           << "  \"n_theta\": " << n_theta << ",\n"
           << "  \"n_elite_used\": " << theta_rows.size() << ",\n"
           << "  \"P\": " << bank_size << ",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"elite_max\": " << elite_max << ",\n"
           << "  \"rho_good\": " << rho_good << ",\n"
           << "  \"ess_rule\": \"median\",\n"
           << "  \"tau_squared_internal\": " << tau_selected << ",\n"
           << "  \"tau_paper\": " << std::sqrt(tau_selected) << ",\n"
           << "  \"median_ess_at_tau\": " << tau_summary.median_ess
           << ",\n"
           << "  \"median_r_p_at_tau\": "
           << tau_summary.median_ess / static_cast<double>(bank_size) << ",\n"
           << "  \"q10_r_p_at_tau\": "
           << tau_summary.q10_ess / static_cast<double>(bank_size) << ",\n"
           << "  \"median_free_energy_at_tau\": "
           << tau_summary.median_free_energy << "\n"
           << "}\n";
  }

  std::cout << "saved_tau_dir=" << out_dir << "\n";
  std::cout << "tau_squared_internal=" << tau_selected << "\n";
  std::cout << "tau_paper=" << std::sqrt(tau_selected) << "\n";
  return 0;
#endif
}
