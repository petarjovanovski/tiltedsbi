#include "nfkb_common.hpp"
#include "sim/models/nfkb.hpp"
#include "utilities.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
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

using NF = sim::NFkB;
using nfkb_common::splitmix64;
constexpr int kObsDim = 11;

// Columns t, y0..y10, x0..x10 (y and x are identical: no measurement noise).
void write_observed_full_csv(const std::string &path,
                             const std::vector<double> &traj,
                             int n_intervals, double obs_dt) {
  constexpr int obs_dim = kObsDim;
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);
  if (traj.size() != obs_dim * L) {
    throw std::runtime_error("write_observed_full_csv: trajectory mismatch");
  }

  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open observed CSV: " + path);
  }
  f << "t";
  for (int d = 0; d < obs_dim; ++d) {
    f << ",y" << d;
  }
  for (int d = 0; d < obs_dim; ++d) {
    f << ",x" << d;
  }
  f << "\n";

  for (std::size_t t = 0; t < L; ++t) {
    f << (obs_dt * static_cast<double>(t));
    for (int d = 0; d < obs_dim; ++d) {
      const double x = traj[d * L + t];
      f << "," << x;
    }
    for (int d = 0; d < obs_dim; ++d) {
      const double x = traj[d * L + t];
      f << "," << x;
    }
    f << "\n";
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
  std::cerr
      << "Usage: nfkb_prepare_full11_data --method <em|kickdriftkick> "
         "[--A_ref <int>] [--A_prior <int>] [--N_prior <int>] [--T <float>] "
         "[--n_obs <int>] [--omega <float>] "
         "[--seed <u64>] [--threads <int>] [--out_dir <path>] "
         "[--prior_kc1a_lo <float>] [--prior_kc1a_hi <float>] "
         "[--prior_c5a_lo <float>] [--prior_c5a_hi <float>] "
         "[--prior_kbA20_lo <float>] [--prior_kbA20_hi <float>] "
         "[--prior_dose_lo <float>] [--prior_dose_hi <float>]\n";
}

} // namespace

// Observed data (species 0..10 at n_obs times, simulated at A_ref) and a
// prior training set for the summary network: theta = (kc1a, c5a, kbA20,
// dose) with TNFKB fixed at its true value, simulated at A_prior.
int main(int argc, char **argv) {
  int A_ref = 10000;
  int A_prior = 200;
  int N_prior = 100000;
  std::string method;
  double total_time = 200.0;
  int n_obs = 41;
  double omega = NF::get_omega();
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) {
    n_threads = 1;
  }
  std::string out_dir = "data/nfkb_full11_nn";
  double prior_kc1a_lo = 0.01;
  double prior_kc1a_hi = 0.3;
  double prior_c5a_lo = 1e-5;
  double prior_c5a_hi = 4e-4;
  double prior_kbA20_lo = 0.0005;
  double prior_kbA20_hi = 0.005;
  double prior_dose_lo = 0.3;
  double prior_dose_hi = 1.8;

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
    } else if (arg == "--n_obs" && i + 1 < argc) {
      n_obs = std::stoi(argv[++i]);
    } else if (arg == "--omega" && i + 1 < argc) {
      omega = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--threads" && i + 1 < argc) {
      n_threads = std::stoi(argv[++i]);
    } else if (arg == "--out_dir" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--prior_kc1a_lo" && i + 1 < argc) {
      prior_kc1a_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_kc1a_hi" && i + 1 < argc) {
      prior_kc1a_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_c5a_lo" && i + 1 < argc) {
      prior_c5a_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_c5a_hi" && i + 1 < argc) {
      prior_c5a_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_kbA20_lo" && i + 1 < argc) {
      prior_kbA20_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_kbA20_hi" && i + 1 < argc) {
      prior_kbA20_hi = std::stod(argv[++i]);
    } else if (arg == "--prior_dose_lo" && i + 1 < argc) {
      prior_dose_lo = std::stod(argv[++i]);
    } else if (arg == "--prior_dose_hi" && i + 1 < argc) {
      prior_dose_hi = std::stod(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (A_ref <= 0 || A_prior <= 0 || N_prior < 0 || n_obs < 2 ||
      n_threads <= 0 ||
      !(total_time > 0.0) || !(omega > 0.0)) {
    throw std::runtime_error("Invalid args.");
  }
  if (!(prior_kc1a_lo < prior_kc1a_hi) ||
      !(prior_c5a_lo < prior_c5a_hi) || !(prior_kbA20_lo < prior_kbA20_hi) ||
      !(prior_dose_lo < prior_dose_hi)) {
    throw std::runtime_error("Invalid prior bounds.");
  }
  if (method != "em" && method != "kickdriftkick") {
    throw std::runtime_error("method must be one of: em, kickdriftkick");
  }
  const auto simulate = (method == "em") ? &nfkb_common::simulate_em
                                         : &nfkb_common::simulate_noise_drift_noise;
  constexpr int obs_dim = kObsDim;

  NF::set_omega(omega);
  const double obs_dt = total_time / static_cast<double>(n_obs - 1);
  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  if (n_intervals + 1 != n_obs) {
    throw std::runtime_error("n_obs does not divide [0,T] evenly.");
  }

  const double theta_true[5] = {0.08, 0.074, 2.2e-5, 0.0018, 1.0};

  const std::string observed_csv = out_dir + "/nfkb_full11_observed_nobs" +
                                   std::to_string(n_obs) + ".csv";
  const auto obs_traj =
      simulate(theta_true, seed + 1ULL, A_ref, total_time, obs_dt);
  write_observed_full_csv(observed_csv, obs_traj, n_intervals, obs_dt);

  std::vector<float> x_data;
  std::vector<float> theta_data;
  const std::size_t L = static_cast<std::size_t>(n_obs);
  const std::uint64_t theta_dim = 4ULL;
  x_data.resize(static_cast<std::size_t>(N_prior) *
                static_cast<std::size_t>(obs_dim) * L);
  theta_data.resize(static_cast<std::size_t>(N_prior) * theta_dim);

  const int n_workers = std::max(1, std::min(n_threads, std::max(1, N_prior)));
  std::atomic<int> next_idx{0};
  std::atomic<int> completed{0};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));
  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      std::uniform_real_distribution<double> u_kc1a(prior_kc1a_lo,
                                                    prior_kc1a_hi);
      std::uniform_real_distribution<double> u_c5a(prior_c5a_lo, prior_c5a_hi);
      std::uniform_real_distribution<double> u_kbA20(prior_kbA20_lo,
                                                     prior_kbA20_hi);
      std::uniform_real_distribution<double> u_dose(prior_dose_lo,
                                                    prior_dose_hi);
      while (true) {
        const int n = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (n >= N_prior) {
          break;
        }
        const std::uint64_t base_seed =
            splitmix64(seed + 2ULL + static_cast<std::uint64_t>(n));
        std::mt19937_64 gen(base_seed);
        double th[5] = {theta_true[0], u_kc1a(gen), u_c5a(gen), u_kbA20(gen),
                        u_dose(gen)};
        const auto traj =
            simulate(th, splitmix64(base_seed ^ 0xA57C0DEULL), A_prior,
                     total_time, obs_dt);

        for (int k = 0; k < 4; ++k) {
          theta_data[static_cast<std::size_t>(n) * theta_dim +
                     static_cast<std::size_t>(k)] =
              static_cast<float>(th[k + 1]);
        }

        for (int d = 0; d < obs_dim; ++d) {
          for (std::size_t t = 0; t < L; ++t) {
            const std::size_t idx =
                (static_cast<std::size_t>(n) * static_cast<std::size_t>(obs_dim) +
                 static_cast<std::size_t>(d)) *
                    L +
                t;
            x_data[idx] =
                static_cast<float>(traj[static_cast<std::size_t>(d) * L + t]);
          }
        }

        const int done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        if (done % 1000 == 0 || done == N_prior) {
          std::cerr << "[nfkb_prepare_full11_data] generated " << done << "/"
                    << N_prior << " samples\n";
        }
      }
    });
  }
  for (auto &th : workers) {
    th.join();
  }

  const std::string x_bin = out_dir + "/prior_x_N" + std::to_string(N_prior) +
                            "_D" + std::to_string(obs_dim) + "_T" +
                            std::to_string(n_obs) + ".bin";
  const std::string th_bin =
      out_dir + "/prior_theta_N" + std::to_string(N_prior) + "_P" +
      std::to_string(theta_dim) + ".bin";
  write_prior_tensor_bin(x_bin, th_bin, x_data, theta_data,
                         static_cast<std::uint64_t>(N_prior),
                         static_cast<std::uint64_t>(obs_dim),
                         static_cast<std::uint64_t>(n_obs), theta_dim);

  std::cout << "saved_observed_csv=" << observed_csv << "\n";
  std::cout << "saved_prior_x_bin=" << x_bin << "\n";
  std::cout << "saved_prior_theta_bin=" << th_bin << "\n";
  std::cout << "shape_x=(" << N_prior << "," << obs_dim << "," << n_obs
            << ")\n";
  std::cout << "shape_theta=(" << N_prior << "," << theta_dim << ")\n";
  std::cout << "A_ref=" << A_ref << " A_prior=" << A_prior
            << " obs_dt=" << obs_dt << " omega=" << omega
            << " method=" << method << " threads=" << n_workers << "\n";
  std::cout << "prior_bounds=[kc1a:" << prior_kc1a_lo << "," << prior_kc1a_hi
            << " c5a:" << prior_c5a_lo << "," << prior_c5a_hi
            << " kbA20:" << prior_kbA20_lo << "," << prior_kbA20_hi
            << " dose:" << prior_dose_lo << "," << prior_dose_hi << "]\n";
  return 0;
}
