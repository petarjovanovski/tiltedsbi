#include "rep_common.hpp"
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

// Columns t, yM1..yP3 (observed), M1..P3 (latent); identical here because
// there is no measurement noise.
void write_observed_csv(const std::string &path, const std::vector<double> &x,
                        int n_intervals, double obs_dt) {
  const std::vector<double> &y = x;
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);
  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed CSV: " + path);
  }

  f << "t,yM1,yP1,yM2,yP2,yM3,yP3,M1,P1,M2,P2,M3,P3\n";
  for (std::size_t i = 0; i < L; ++i) {
    f << (obs_dt * static_cast<double>(i)) << "," << y[0 * L + i] << ","
      << y[1 * L + i] << "," << y[2 * L + i] << "," << y[3 * L + i] << ","
      << y[4 * L + i] << "," << y[5 * L + i] << "," << x[0 * L + i] << ","
      << x[1 * L + i] << "," << x[2 * L + i] << "," << x[3 * L + i] << ","
      << x[4 * L + i] << "," << x[5 * L + i] << "\n";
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
  std::cerr << "Usage: repressilator_prepare_data "
               "[--A_ref <int>] [--A_prior <int>] [--N_prior <int>] "
               "[--T <float>] [--obs_dt <float>] [--seed <u64>] "
               "[--threads <int>] [--out_dir <path>] "
               "[--alpha0 <float>] [--alpha <float>] [--K <float>] "
               "[--n <float>] [--beta <float>] [--gamma <float>] "
               "[--M10 <float>] [--P10 <float>] [--M20 <float>] "
               "[--P20 <float>] [--M30 <float>] [--P30 <float>] "
               "[--prior_alpha0_lo <float>] [--prior_alpha0_hi <float>] "
               "[--prior_alpha_lo <float>] [--prior_alpha_hi <float>] "
               "[--prior_n_lo <float>] [--prior_n_hi <float>] "
               "[--prior_beta_lo <float>] [--prior_beta_hi <float>]\n";
}

} // namespace

// Fully observed repressilator without measurement noise, simulated with
// Euler--Maruyama: observed data at A_ref and a training set over
// (alpha0, alpha, n, beta) at A_prior, with K and gamma fixed.
int main(int argc, char **argv) {
  int A_ref = 1000;
  int A_prior = 500;
  int N_prior = 100000;
  double total_time = 100.0;
  double obs_dt = 2.0;
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) {
    n_threads = 1;
  }
  std::string out_dir = "data/repressilator_nn";

  double prior_alpha0_lo = 0.0, prior_alpha0_hi = 10.0;
  double prior_alpha_lo = 500.0, prior_alpha_hi = 2500.0;
  double prior_n_lo = 0.0, prior_n_hi = 10.0;
  double prior_beta_lo = 0.0, prior_beta_hi = 20.0;

  double alpha0_true = 1.0, alpha_true = 1000.0, K_fixed = 20.0, n_true = 2.0,
         beta_true = 5.0, gamma_fixed = 1.0;
  double M10 = 0.0, P10 = 40.0, M20 = 0.0, P20 = 20.0, M30 = 0.0, P30 = 60.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--A_ref" && i + 1 < argc) {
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
    } else if (arg == "--out_dir" && i + 1 < argc) {
      out_dir = argv[++i];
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
    } else if (arg == "--alpha0" && i + 1 < argc) {
      alpha0_true = std::stod(argv[++i]);
    } else if (arg == "--alpha" && i + 1 < argc) {
      alpha_true = std::stod(argv[++i]);
    } else if (arg == "--K" && i + 1 < argc) {
      K_fixed = std::stod(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_true = std::stod(argv[++i]);
    } else if (arg == "--beta" && i + 1 < argc) {
      beta_true = std::stod(argv[++i]);
    } else if (arg == "--gamma" && i + 1 < argc) {
      gamma_fixed = std::stod(argv[++i]);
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
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (A_ref <= 0 || A_prior <= 0 || N_prior <= 0 || n_threads <= 0) {
    throw std::runtime_error("A_ref, A_prior, N_prior, threads must be > 0");
  }
  if (!(total_time > 0.0) || !(obs_dt > 0.0)) {
    throw std::runtime_error("T and obs_dt must be > 0");
  }
  if (!(prior_alpha0_lo < prior_alpha0_hi) || !(prior_alpha_lo < prior_alpha_hi) ||
      !(prior_n_lo < prior_n_hi) || !(prior_beta_lo < prior_beta_hi)) {
    throw std::runtime_error("Invalid prior bounds.");
  }

  const auto x0 = std::array<double, 6>{M10, P10, M20, P20, M30, P30};
  const double theta_true[6] = {alpha0_true, alpha_true, K_fixed,
                                n_true,     beta_true,  gamma_fixed};
  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  const int obs_dim = 6;
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);

  const std::string observed_csv =
      out_dir + "/repressilator_observed_full_Aref" +
      std::to_string(A_ref) + ".csv";
  const auto latent_obs = rep_common::simulate_em(
      theta_true, seed + 1ULL, A_ref, total_time, obs_dt, x0);
  write_observed_csv(observed_csv, latent_obs, n_intervals, obs_dt);

  std::vector<float> x_data(static_cast<std::size_t>(N_prior) *
                            static_cast<std::size_t>(obs_dim) * L);
  const int n_theta = 4;
  std::vector<float> theta_data(static_cast<std::size_t>(N_prior) *
                                static_cast<std::size_t>(n_theta));

  const int n_workers = std::max(1, std::min(n_threads, N_prior));
  std::atomic<int> next_idx{0};
  std::atomic<int> completed{0};
  std::cout << "starting prior generation: N_prior=" << N_prior
            << " obs_dim=" << obs_dim << " L=" << (n_intervals + 1)
            << " threads=" << n_workers << "\n"
            << std::flush;

  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));

  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      std::uniform_real_distribution<double> u_alpha0(prior_alpha0_lo,
                                                      prior_alpha0_hi);
      std::uniform_real_distribution<double> u_alpha(prior_alpha_lo,
                                                     prior_alpha_hi);
      std::uniform_real_distribution<double> u_n(prior_n_lo, prior_n_hi);
      std::uniform_real_distribution<double> u_beta(prior_beta_lo,
                                                    prior_beta_hi);

      while (true) {
        const int n = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (n >= N_prior) {
          break;
        }
        const std::uint64_t base_seed =
            splitmix64(seed + 2ULL + static_cast<std::uint64_t>(n));
        std::mt19937_64 gen(base_seed);

        const double alpha0_draw = u_alpha0(gen);
        const double alpha_draw = u_alpha(gen);
        const double n_draw = u_n(gen);
        const double beta_draw = u_beta(gen);
        const double full_parameters[6] = {alpha0_draw, alpha_draw, K_fixed,
                                      n_draw,      beta_draw,  gamma_fixed};
        theta_data[static_cast<std::size_t>(4 * n + 0)] =
            static_cast<float>(alpha0_draw);
        theta_data[static_cast<std::size_t>(4 * n + 1)] =
            static_cast<float>(alpha_draw);
        theta_data[static_cast<std::size_t>(4 * n + 2)] =
            static_cast<float>(n_draw);
        theta_data[static_cast<std::size_t>(4 * n + 3)] =
            static_cast<float>(beta_draw);

        const auto y = rep_common::simulate_em(
            full_parameters, splitmix64(base_seed ^ 0x9BU), A_prior, total_time,
            obs_dt, x0);

        const std::size_t base =
            static_cast<std::size_t>(n) * static_cast<std::size_t>(obs_dim) * L;
        for (int d = 0; d < obs_dim; ++d) {
          for (std::size_t t = 0; t < L; ++t) {
            x_data[base + static_cast<std::size_t>(d) * L + t] =
                static_cast<float>(y[static_cast<std::size_t>(d) * L + t]);
          }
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
                            "_D" + std::to_string(obs_dim) + "_T" +
                            std::to_string(n_intervals + 1) + ".bin";
  const std::string theta_bin =
      out_dir + "/prior_theta_N" + std::to_string(N_prior) + "_P" +
      std::to_string(n_theta) + ".bin";
  write_prior_tensor_bin(x_bin, theta_bin, x_data, theta_data,
                         static_cast<std::uint64_t>(N_prior),
                         static_cast<std::uint64_t>(obs_dim),
                         static_cast<std::uint64_t>(n_intervals + 1),
                         static_cast<std::uint64_t>(n_theta));

  std::cout << "saved_observed_csv=" << observed_csv << "\n";
  std::cout << "saved_x_bin=" << x_bin << "\n";
  std::cout << "saved_theta_bin=" << theta_bin << "\n";
  std::cout << "method=em obs=full infer=full4 A_ref=" << A_ref
            << " A_prior=" << A_prior << " N_prior=" << N_prior << "\n";
  return 0;
}
