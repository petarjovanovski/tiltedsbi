#include "lv_common.hpp"
#include "sim/observation.hpp"
#include "utilities.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using util::splitmix64;

std::vector<double> simulate_lv(const std::string &method, const double *theta,
                                std::uint64_t seed, int A, double total_time,
                                double obs_dt,
                                const std::array<double, 2> &x0) {
  if (method == "em") {
    return lv_common::simulate_em(theta, seed, A, total_time, obs_dt, x0);
  }
  return lv_common::simulate_stranglt(theta, seed, A, total_time, obs_dt, x0);
}

std::vector<double> observe_traj(const std::vector<double> &traj,
                                 double sigma_obs, std::uint64_t seed) {
  return sim::observe_trajectory(traj, 2, {0, 1}, sigma_obs, util::splitmix64(seed ^ 0xBC1D2A64ULL));
}

void write_observed_csv(const std::string &path, const std::vector<double> &y,
                        const std::vector<double> &x, int n_intervals,
                        double obs_dt) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed CSV: " + path);
  }
  f << "t,y_prey,y_predator,prey,predator\n";
  for (std::size_t i = 0; i < L; ++i) {
    f << (obs_dt * static_cast<double>(i)) << "," << y[0 * L + i] << ","
      << y[1 * L + i] << "," << x[0 * L + i] << "," << x[1 * L + i] << "\n";
  }
}

void write_prior_tensor_bin(const std::string &x_path, const std::string &th_path,
                            const std::vector<float> &x,
                            const std::vector<float> &theta, std::uint64_t N,
                            std::uint64_t obs_dim, std::uint64_t L,
                            std::uint64_t n_theta) {
  const auto parent_x = std::filesystem::path(x_path).parent_path();
  if (!parent_x.empty()) {
    std::filesystem::create_directories(parent_x);
  }
  const auto parent_th = std::filesystem::path(th_path).parent_path();
  if (!parent_th.empty()) {
    std::filesystem::create_directories(parent_th);
  }

  {
    std::ofstream f(x_path, std::ios::binary);
    if (!f) {
      throw std::runtime_error("Could not open x bin: " + x_path);
    }
    const std::uint64_t hdr[3] = {N, obs_dim, L};
    f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char *>(x.data()),
            static_cast<std::streamsize>(x.size() * sizeof(float)));
  }
  {
    std::ofstream f(th_path, std::ios::binary);
    if (!f) {
      throw std::runtime_error("Could not open theta bin: " + th_path);
    }
    const std::uint64_t hdr[2] = {N, n_theta};
    f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char *>(theta.data()),
            static_cast<std::streamsize>(theta.size() * sizeof(float)));
  }
}

void print_usage() {
  std::cerr << "Usage: lv_prepare_data --method <em|stranglt> "
               "[--A_ref <int>] [--A_prior <int>] [--N_prior <int>] "
               "[--T <float>] [--obs_dt <float>] [--seed <u64>] "
               "[--threads <int>] [--sigma_obs <float>] "
               "[--out_dir <path>] [--theta_mode <full|theta2>] "
               "[--prior_theta{1,2,3}_{lo,hi} <float>] "
               "[--theta{1,2,3} <float>] [--x0_prey <float>] "
               "[--x0_predator <float>]\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string method;
  int A_ref = 1000;
  int A_prior = 1000;
  int N_prior = 200000;
  double total_time = 100.0;
  double obs_dt = 1.0;
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) {
    n_threads = 1;
  }
  double sigma_obs = 0.0;
  std::string out_dir = "data/lv_nn_lamperti_Aref1000_N200k";
  std::string theta_mode = "full";

  double prior_theta1_lo = 0.1, prior_theta1_hi = 1.0;
  double prior_theta2_lo = 0.0005, prior_theta2_hi = 0.01;
  double prior_theta3_lo = 0.05, prior_theta3_hi = 0.8;

  double theta1_true = 0.5, theta2_true = 0.0025, theta3_true = 0.3;
  double x0_prey = 100.0, x0_predator = 100.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--method" && i + 1 < argc) {
      method = argv[++i];
    } else if (arg == "--A_ref" && i + 1 < argc) {
      A_ref = std::stoi(argv[++i]);
    } else if (arg == "--A_prior" && i + 1 < argc) {
      A_prior = std::stoi(argv[++i]);
    } else if (arg == "--N_prior" && i + 1 < argc) {
      N_prior = std::stoi(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--obs_dt" && i + 1 < argc) {
      obs_dt = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      n_threads = std::stoi(argv[++i]);
    } else if (arg == "--sigma_obs" && i + 1 < argc) {
      sigma_obs = std::stod(argv[++i]);
    } else if (arg == "--out_dir" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--theta_mode" && i + 1 < argc) {
      theta_mode = argv[++i];
    } else if (arg == "--prior_theta1_lo" && i + 1 < argc) {
      prior_theta1_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_theta1_hi" && i + 1 < argc) {
      prior_theta1_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_theta2_lo" && i + 1 < argc) {
      prior_theta2_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_theta2_hi" && i + 1 < argc) {
      prior_theta2_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_theta3_lo" && i + 1 < argc) {
      prior_theta3_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_theta3_hi" && i + 1 < argc) {
      prior_theta3_hi = std::stod(argv[++i]);
    } else if (arg == "--theta1" && i + 1 < argc) {
      theta1_true = std::stod(argv[++i]);
    } else if (arg == "--theta2" && i + 1 < argc) {
      theta2_true = std::stod(argv[++i]);
    } else if (arg == "--theta3" && i + 1 < argc) {
      theta3_true = std::stod(argv[++i]);
    } else if (arg == "--x0_prey" && i + 1 < argc) {
      x0_prey = std::stod(argv[++i]);
    } else if (arg == "--x0_predator" && i + 1 < argc) {
      x0_predator = std::stod(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (method != "em" && method != "stranglt") {
    throw std::runtime_error("method must be one of: em, stranglt");
  }
  if (theta_mode != "full" && theta_mode != "theta2") {
    throw std::runtime_error("theta_mode must be one of: full, theta2");
  }
  if (A_ref <= 0 || A_prior <= 0 || N_prior <= 0 || n_threads <= 0 ||
      total_time <= 0.0 || obs_dt <= 0.0 || sigma_obs < 0.0) {
    throw std::runtime_error("Invalid positive argument.");
  }
  if (!(prior_theta1_lo < prior_theta1_hi) ||
      !(prior_theta2_lo < prior_theta2_hi) ||
      !(prior_theta3_lo < prior_theta3_hi)) {
    throw std::runtime_error("Invalid prior bounds.");
  }

  const auto x0 = std::array<double, 2>{x0_prey, x0_predator};
  const double theta_true[3] = {theta1_true, theta2_true, theta3_true};
  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);

  const std::string observed_csv = out_dir + "/lv_observed.csv";
  const auto latent_obs = simulate_lv(method, theta_true, seed + 1ULL, A_ref,
                                      total_time, obs_dt, x0);
  const auto y_obs = observe_traj(latent_obs, sigma_obs, seed + 1ULL);
  write_observed_csv(observed_csv, y_obs, latent_obs, n_intervals, obs_dt);

  std::vector<float> x_data(static_cast<std::size_t>(N_prior) * 2ULL * L);
  const std::size_t n_theta = (theta_mode == "theta2") ? 1ULL : 3ULL;
  std::vector<float> theta_data(static_cast<std::size_t>(N_prior) * n_theta);

  const int n_workers = std::max(1, std::min(n_threads, N_prior));
  std::atomic<int> next_idx{0};
  std::atomic<int> completed{0};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));

  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      std::uniform_real_distribution<double> u1(prior_theta1_lo,
                                                prior_theta1_hi);
      std::uniform_real_distribution<double> u2(prior_theta2_lo,
                                                prior_theta2_hi);
      std::uniform_real_distribution<double> u3(prior_theta3_lo,
                                                prior_theta3_hi);
      while (true) {
        const int n = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (n >= N_prior) {
          break;
        }
        const std::uint64_t base_seed =
            splitmix64(seed + 2ULL + static_cast<std::uint64_t>(n));
        std::mt19937_64 gen(base_seed);
        double th[3];
        if (theta_mode == "theta2") {
          th[0] = theta1_true;
          th[1] = u2(gen);
          th[2] = theta3_true;
        } else {
          th[0] = u1(gen);
          th[1] = u2(gen);
          th[2] = u3(gen);
        }
        const auto latent =
            simulate_lv(method, th, splitmix64(base_seed ^ 0x9BU), A_prior,
                        total_time, obs_dt, x0);
        const auto y =
            observe_traj(latent, sigma_obs, splitmix64(base_seed ^ 0xA57C0DEULL));

        if (theta_mode == "theta2") {
          theta_data[static_cast<std::size_t>(n)] = static_cast<float>(th[1]);
        } else {
          theta_data[static_cast<std::size_t>(3 * n + 0)] =
              static_cast<float>(th[0]);
          theta_data[static_cast<std::size_t>(3 * n + 1)] =
              static_cast<float>(th[1]);
          theta_data[static_cast<std::size_t>(3 * n + 2)] =
              static_cast<float>(th[2]);
        }

        const std::size_t base = static_cast<std::size_t>(n) * 2ULL * L;
        for (std::size_t t = 0; t < L; ++t) {
          x_data[base + t] = static_cast<float>(y[0 * L + t]);
          x_data[base + L + t] = static_cast<float>(y[1 * L + t]);
        }

        const int c = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((c % 1000) == 0 || c == N_prior) {
          std::cout << "generated " << c << " / " << N_prior << "\n"
                    << std::flush;
        }
      }
    });
  }
  for (auto &th : workers) {
    th.join();
  }

  const std::string x_bin = out_dir + "/prior_x_N" + std::to_string(N_prior) +
                            "_D2_T" + std::to_string(n_intervals + 1) + ".bin";
  const std::string theta_bin = out_dir + "/prior_theta_N" +
                                std::to_string(N_prior) + "_P" +
                                std::to_string(n_theta) + ".bin";
  write_prior_tensor_bin(x_bin, theta_bin, x_data, theta_data,
                         static_cast<std::uint64_t>(N_prior), 2ULL,
                         static_cast<std::uint64_t>(n_intervals + 1), n_theta);

  std::cout << "saved_observed_csv=" << observed_csv << "\n";
  std::cout << "saved_x_bin=" << x_bin << "\n";
  std::cout << "saved_theta_bin=" << theta_bin << "\n";
  std::cout << "method=" << method << " A_ref=" << A_ref
            << " A_prior=" << A_prior << " N_prior=" << N_prior
            << " theta_mode=" << theta_mode
            << " sigma_obs=" << sigma_obs << "\n";
  return 0;
}
