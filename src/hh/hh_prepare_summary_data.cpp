#include "utilities.hpp"
#include "sim/hh_solver.hpp"
#include "sim/models/hodgkin_huxley.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using HH = sim::HodgkinHuxley;

struct ObservedVoltage {
  std::vector<double> t;
  std::vector<double> v;
};

using util::splitmix64;

ObservedVoltage load_observed_voltage_csv(const std::string &path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed-data CSV: " + path);
  }

  std::string line;
  std::getline(f, line); // header
  ObservedVoltage out;
  out.t.reserve(4096);
  out.v.reserve(4096);

  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    const std::size_t p0 = line.find(',');
    if (p0 == std::string::npos) {
      throw std::runtime_error("Malformed observed-data CSV line: " + line);
    }
    const std::size_t p1 = line.find(',', p0 + 1);
    const std::string tstr = line.substr(0, p0);
    const std::string vstr = (p1 == std::string::npos)
                                 ? line.substr(p0 + 1)
                                 : line.substr(p0 + 1, p1 - p0 - 1);
    out.t.push_back(std::stod(tstr));
    out.v.push_back(std::stod(vstr));
  }

  if (out.v.empty()) {
    throw std::runtime_error("Observed CSV contains no data rows: " + path);
  }
  return out;
}

double estimate_dt_from_timestamps(const std::vector<double> &t) {
  if (t.size() < 2) {
    return 0.0;
  }
  const double dt0 = t[1] - t[0];
  if (!(dt0 > 0.0)) {
    return 0.0;
  }
  for (std::size_t i = 2; i < t.size(); ++i) {
    const double dti = t[i] - t[i - 1];
    if (std::fabs(dti - dt0) > 1e-8) {
      return dt0;
    }
  }
  return dt0;
}

std::vector<double> simulate_hh(const std::string &solver, const double *theta,
                                const std::array<double, HH::dim> &x0,
                                double total_time, double dt,
                                std::uint64_t seed) {
  if (solver == "em") {
    return sim::simulate_hh_em_path(theta, x0, total_time, dt, seed).traj;
  }
  if (solver == "lt") {
    return sim::simulate_hh_lt_path(theta, x0, total_time, dt, seed).traj;
  }
  if (solver == "milstein") {
    return sim::simulate_hh_milstein_path(theta, x0, total_time, dt, seed).traj;
  }
  if (solver == "ls") {
    return sim::simulate_hh_ls_path(theta, x0, total_time, dt, seed).traj;
  }
  throw std::runtime_error("solver must be one of: em, ls, lt, milstein");
}

void write_table_bin(const std::filesystem::path &path,
                     const std::vector<float> &data, std::uint64_t n,
                     std::uint64_t p) {
  const auto parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Could not open table bin for writing: " +
                             path.string());
  }
  const std::uint64_t hdr[2] = {n, p};
  f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
  f.write(reinterpret_cast<const char *>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(float)));
}

void write_observed_summary_csv(const std::filesystem::path &path,
                                const std::vector<double> &summary) {
  static const char *kNames[] = {
      "spike_count", "rest_mean", "rest_std", "mean_v",
      "std_v",       "skew_v",    "kurt_v",
  };
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed summary CSV for writing: " +
                             path.string());
  }
  f << "name,value\n";
  for (std::size_t i = 0; i < summary.size(); ++i) {
    const char *name = (i < (sizeof(kNames) / sizeof(kNames[0]))) ? kNames[i]
                                                                  : "summary";
    f << name << "," << summary[i] << "\n";
  }
}

void write_metadata_json(const std::filesystem::path &path,
                         const std::filesystem::path &observed_csv,
                         const std::filesystem::path &theta_bin,
                         const std::filesystem::path &summary_bin,
                         const std::filesystem::path &observed_summary_csv,
                         const std::array<double, HH::dim> &x0,
                         const std::string &solver, double dt, double total_time,
                         std::uint64_t seed, int n_prior, double gL_fixed,
                         double prior_gNa_lo, double prior_gNa_hi,
                         double prior_gK_lo, double prior_gK_hi, double Nm,
                         double Nh, double Nn, double spike_threshold,
                         double rest_threshold, double obs_dt_summary,
                         int n_threads) {
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open metadata JSON for writing: " +
                             path.string());
  }
  f << "{\n";
  f << "  \"workflow\": \"hh_gaussian_summary_bank\",\n";
  f << "  \"observed_csv\": \"" << observed_csv.string() << "\",\n";
  f << "  \"theta_bin\": \"" << theta_bin.string() << "\",\n";
  f << "  \"summary_bin\": \"" << summary_bin.string() << "\",\n";
  f << "  \"observed_summary_csv\": \"" << observed_summary_csv.string()
    << "\",\n";
  f << "  \"solver\": \"" << solver << "\",\n";
  f << "  \"dt\": " << dt << ",\n";
  f << "  \"T\": " << total_time << ",\n";
  f << "  \"seed\": " << seed << ",\n";
  f << "  \"N_prior\": " << n_prior << ",\n";
  f << "  \"threads\": " << n_threads << ",\n";
  f << "  \"param_dim\": 2,\n";
  f << "  \"param_names\": [\"gNa\", \"gK\"],\n";
  f << "  \"summary_dim\": 7,\n";
  f << "  \"x0\": [" << x0[0] << ", " << x0[1] << ", " << x0[2] << ", "
    << x0[3] << "],\n";
  f << "  \"gL_fixed\": " << gL_fixed << ",\n";
  f << "  \"prior_gNa_lo\": " << prior_gNa_lo << ",\n";
  f << "  \"prior_gNa_hi\": " << prior_gNa_hi << ",\n";
  f << "  \"prior_gK_lo\": " << prior_gK_lo << ",\n";
  f << "  \"prior_gK_hi\": " << prior_gK_hi << ",\n";
  f << "  \"Nm\": " << Nm << ",\n";
  f << "  \"Nh\": " << Nh << ",\n";
  f << "  \"Nn\": " << Nn << ",\n";
  f << "  \"spike_threshold\": " << spike_threshold << ",\n";
  f << "  \"rest_threshold\": " << rest_threshold << ",\n";
  f << "  \"summary_dt\": " << obs_dt_summary << ",\n";
  f << "  \"summary_names\": [\n";
  f << "    \"spike_count\",\n";
  f << "    \"rest_mean\",\n";
  f << "    \"rest_std\",\n";
  f << "    \"mean_v\",\n";
  f << "    \"std_v\",\n";
  f << "    \"skew_v\",\n";
  f << "    \"kurt_v\"\n";
  f << "  ],\n";
  f << "  \"bin_format\": \"uint64 n, uint64 dim, float32 payload row-major\"\n";
  f << "}\n";
}

void print_usage() {
  std::cerr
      << "Usage: hh_prepare_summary_data [--solver <em|ls|lt|milstein>] "
         "[--dt <float>] [--T <float>] [--N_prior <int>] [--seed <u64>] "
         "[--threads <int>] [--observed_csv <path>] [--out_dir <path>] "
         "[--gL <float>] [--prior_gNa_lo <float>] [--prior_gNa_hi <float>] "
         "[--prior_gK_lo <float>] [--prior_gK_hi <float>] "
         "[--Nm <float>] [--Nh <float>] [--Nn <float>] "
         "[--spike_threshold <float>] [--rest_threshold <float>]\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string solver = "ls";
  double dt = 0.1;
  double total_time = 150.0;
  int n_prior = 200000;
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) {
    n_threads = 1;
  }
  std::string observed_csv =
      "data/hh_noisy_traj_href/hh_observed_ls_T150_href0p0009765625_N200_seed42.csv";
  std::string out_dir =
      "data/hh_abc_noisy_obs_T150_combined_allh_multiseed20_all4/"
      "gaussian_summary_bank_ls_h0p1_T150_N200k";
  double gL_fixed = 0.3;
  double prior_gNa_lo = 0.5;
  double prior_gNa_hi = 80.0;
  double prior_gK_lo = 1e-4;
  double prior_gK_hi = 15.0;
  double Nm = 200.0;
  double Nh = 200.0;
  double Nn = 200.0;
  double spike_threshold = 0.0;
  double rest_threshold = -50.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--solver" && i + 1 < argc) {
      solver = argv[++i];
    } else if (arg == "--dt" && i + 1 < argc) {
      dt = std::stod(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--N_prior" && i + 1 < argc) {
      n_prior = std::stoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      n_threads = std::stoi(argv[++i]);
    } else if (arg == "--observed_csv" && i + 1 < argc) {
      observed_csv = argv[++i];
    } else if (arg == "--out_dir" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--gL" && i + 1 < argc) {
      gL_fixed = std::stod(argv[++i]);
    } else if (arg == "--prior_gNa_lo" && i + 1 < argc) {
      prior_gNa_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_gNa_hi" && i + 1 < argc) {
      prior_gNa_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_gK_lo" && i + 1 < argc) {
      prior_gK_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_gK_hi" && i + 1 < argc) {
      prior_gK_hi = std::stod(argv[++i]);
    } else if (arg == "--Nm" && i + 1 < argc) {
      Nm = std::stod(argv[++i]);
    } else if (arg == "--Nh" && i + 1 < argc) {
      Nh = std::stod(argv[++i]);
    } else if (arg == "--Nn" && i + 1 < argc) {
      Nn = std::stod(argv[++i]);
    } else if (arg == "--spike_threshold" && i + 1 < argc) {
      spike_threshold = std::stod(argv[++i]);
    } else if (arg == "--rest_threshold" && i + 1 < argc) {
      rest_threshold = std::stod(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (solver != "em" && solver != "ls" && solver != "lt" &&
      solver != "milstein") {
    throw std::runtime_error("solver must be one of: em, ls, lt, milstein");
  }
  if (!(dt > 0.0)) {
    throw std::runtime_error("dt must be > 0");
  }
  if (!(total_time > 0.0)) {
    throw std::runtime_error("T must be > 0");
  }
  if (n_prior <= 0) {
    throw std::runtime_error("N_prior must be > 0");
  }
  if (n_threads <= 0) {
    throw std::runtime_error("threads must be > 0");
  }
  if (!(prior_gNa_hi > prior_gNa_lo) || !(prior_gK_hi > prior_gK_lo)) {
    throw std::runtime_error("Invalid prior bounds");
  }
  if (!(Nm > 0.0) || !(Nh > 0.0) || !(Nn > 0.0)) {
    throw std::runtime_error("Nm, Nh, Nn must be > 0");
  }

  HH::set_noise_levels(Nm, Nh, Nn);
  const std::array<double, HH::dim> x0 = {-65.0, 0.05, 0.6, 0.32};
  const auto obs = load_observed_voltage_csv(observed_csv);
  const double obs_dt_est = estimate_dt_from_timestamps(obs.t);
  sim::HHVoltageSummaryConfig sum_cfg;
  sum_cfg.dt = (obs_dt_est > 0.0) ? obs_dt_est : dt;
  sum_cfg.spike_threshold = spike_threshold;
  sum_cfg.rest_threshold = rest_threshold;
  const auto observed_summary =
      sim::hh_voltage_summary_from_voltage(obs.v, sum_cfg);

  const std::filesystem::path out_path(out_dir);
  std::filesystem::create_directories(out_path);
  const auto theta_bin =
      out_path / ("prior_theta_N" + std::to_string(n_prior) + "_P2.bin");
  const auto summary_bin =
      out_path / ("prior_summary_N" + std::to_string(n_prior) + "_S7.bin");
  const auto observed_summary_csv = out_path / "observed_summary.csv";
  const auto metadata_json = out_path / "summary_metadata.json";

  std::vector<float> theta_data(static_cast<std::size_t>(n_prior) * 2ULL, 0.0f);
  std::vector<float> summary_data(static_cast<std::size_t>(n_prior) * 7ULL,
                                  0.0f);

  const int n_workers = std::max(1, std::min(n_threads, n_prior));
  std::atomic<int> next_idx{0};
  std::atomic<int> completed{0};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));

  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      while (true) {
        const int n = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (n >= n_prior) {
          break;
        }
        const std::uint64_t base_seed =
            splitmix64(seed + 1000003ULL * static_cast<std::uint64_t>(n));
        std::mt19937_64 gen(base_seed);
        std::uniform_real_distribution<double> u_gNa(prior_gNa_lo,
                                                     prior_gNa_hi);
        std::uniform_real_distribution<double> u_gK(prior_gK_lo, prior_gK_hi);
        const double gNa = u_gNa(gen);
        const double gK = u_gK(gen);
        const double theta[3] = {gNa, gK, gL_fixed};
        const auto traj =
            simulate_hh(solver, theta, x0, total_time, dt, splitmix64(base_seed ^ 0xA57C0DEULL));
        const auto summary = sim::hh_voltage_summary(traj, HH::dim, sum_cfg);

        theta_data[static_cast<std::size_t>(2 * n + 0)] =
            static_cast<float>(gNa);
        theta_data[static_cast<std::size_t>(2 * n + 1)] =
            static_cast<float>(gK);
        for (std::size_t j = 0; j < summary.size(); ++j) {
          summary_data[static_cast<std::size_t>(7 * n) + j] =
              static_cast<float>(summary[j]);
        }

        const int c = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((c % 1000) == 0 || c == n_prior) {
          std::cout << "generated " << c << " / " << n_prior << "\n";
        }
      }
    });
  }
  for (auto &th : workers) {
    th.join();
  }

  write_table_bin(theta_bin, theta_data, static_cast<std::uint64_t>(n_prior),
                  2ULL);
  write_table_bin(summary_bin, summary_data, static_cast<std::uint64_t>(n_prior),
                  7ULL);
  write_observed_summary_csv(observed_summary_csv, observed_summary);
  write_metadata_json(metadata_json, std::filesystem::path(observed_csv),
                      theta_bin, summary_bin, observed_summary_csv, x0, solver,
                      dt, total_time, seed, n_prior, gL_fixed, prior_gNa_lo,
                      prior_gNa_hi, prior_gK_lo, prior_gK_hi, Nm, Nh, Nn,
                      spike_threshold, rest_threshold, sum_cfg.dt, n_threads);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "saved_theta_bin=" << theta_bin << "\n";
  std::cout << "saved_summary_bin=" << summary_bin << "\n";
  std::cout << "saved_observed_summary_csv=" << observed_summary_csv << "\n";
  std::cout << "saved_metadata_json=" << metadata_json << "\n";
  std::cout << "solver=" << solver << " dt=" << dt << " T=" << total_time
            << " N_prior=" << n_prior << "\n";
  std::cout << "prior_gNa=[" << prior_gNa_lo << ", " << prior_gNa_hi
            << "] prior_gK=[" << prior_gK_lo << ", " << prior_gK_hi << "]\n";
  std::cout << "noise_levels=[Nm=" << Nm << ", Nh=" << Nh << ", Nn=" << Nn
            << "]\n";
  return 0;
}
