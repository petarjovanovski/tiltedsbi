// Prior-predictive data generator for the repressilator K=20 experiment.
// Fixed: alpha0=1, K=20, gamma=1.  Free: alpha, n, beta (PARAM_DIM=3).
// Observations: proteins (P1,P2,P3) + Gaussian noise.
// Defaults: T=10, obs_dt=0.2, A=10, sigma_obs=5, N=300000,
//           x0=[0,40,0,20,0,60], prior alpha~U(100,5000), n~U(1,10), beta~U(1,20).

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

static constexpr int PARAM_DIM = 3; // alpha, n, beta
static constexpr double ALPHA0_FIXED = 1.0;
static constexpr double K_FIXED      = 20.0;
static constexpr double GAMMA_FIXED  = 1.0;

using util::splitmix64;

// Returns [3*L]: P1, P2, P3 with noise, row-major.
std::vector<double> observe_proteins(const std::vector<double> &traj,
                                     double sigma_obs, std::uint64_t seed) {
  const std::size_t L = traj.size() / 6;
  std::mt19937_64 gen(splitmix64(seed ^ 0x8A4F9B3DULL));
  std::normal_distribution<double> norm(0.0, sigma_obs);
  std::vector<double> y(3 * L);
  for (std::size_t t = 0; t < L; ++t) {
    y[0 * L + t] = traj[1 * L + t] + norm(gen);
    y[1 * L + t] = traj[3 * L + t] + norm(gen);
    y[2 * L + t] = traj[5 * L + t] + norm(gen);
  }
  return y;
}

void write_observed_csv(const std::filesystem::path &path,
                        const std::vector<double> &y_obs,
                        const std::vector<double> &latent,
                        int n_intervals, double obs_dt) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot open: " + path.string());
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);
  f << "t,yP1,yP2,yP3,M1,P1,M2,P2,M3,P3\n";
  for (std::size_t t = 0; t < L; ++t) {
    f << obs_dt * static_cast<double>(t);
    for (int d = 0; d < 3; ++d) f << "," << y_obs[static_cast<std::size_t>(d) * L + t];
    for (int k = 0; k < 6; ++k) f << "," << latent[static_cast<std::size_t>(k) * L + t];
    f << "\n";
  }
}

void write_x_bin(const std::filesystem::path &path,
                 const std::vector<float> &data,
                 std::uint64_t N, std::uint64_t D, std::uint64_t L) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open: " + path.string());
  const std::uint64_t hdr[3] = {N, D, L};
  f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
  f.write(reinterpret_cast<const char *>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(float)));
}

void write_theta_bin(const std::filesystem::path &path,
                     const std::vector<float> &data,
                     std::uint64_t N, std::uint64_t P) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open: " + path.string());
  const std::uint64_t hdr[2] = {N, P};
  f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
  f.write(reinterpret_cast<const char *>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(float)));
}

void write_metadata_json(const std::filesystem::path &path,
                         const std::filesystem::path &observed_csv,
                         const std::filesystem::path &x_bin,
                         const std::filesystem::path &theta_bin,
                         int A, double obs_dt, double total_time,
                         std::uint64_t seed, int N_prior, int n_threads,
                         double sigma_obs,
                         double prior_alpha_lo, double prior_alpha_hi,
                         double prior_n_lo,     double prior_n_hi,
                         double prior_beta_lo,  double prior_beta_hi,
                         const std::array<double, 6> &x0, int n_intervals) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot open: " + path.string());
  f << "{\n";
  f << "  \"workflow\": \"rep_gaussian_abc_K20\",\n";
  f << "  \"observed_csv\": \""  << observed_csv.string() << "\",\n";
  f << "  \"x_bin\": \""         << x_bin.string()        << "\",\n";
  f << "  \"theta_bin\": \""     << theta_bin.string()    << "\",\n";
  f << "  \"solver\": \"split\",\n";
  f << "  \"A\": "               << A          << ",\n";
  f << "  \"obs_dt\": "          << obs_dt     << ",\n";
  f << "  \"T\": "               << total_time << ",\n";
  f << "  \"n_timepoints\": "    << (n_intervals + 1) << ",\n";
  f << "  \"seed\": "            << seed       << ",\n";
  f << "  \"N_prior\": "         << N_prior    << ",\n";
  f << "  \"threads\": "         << n_threads  << ",\n";
  f << "  \"obs_dim\": 3,\n";
  f << "  \"param_dim\": "       << PARAM_DIM  << ",\n";
  f << "  \"param_names\": [\"alpha\", \"n\", \"beta\"],\n";
  f << "  \"sigma_obs\": "       << sigma_obs  << ",\n";
  f << "  \"alpha0_fixed\": "    << ALPHA0_FIXED << ",\n";
  f << "  \"K_fixed\": "         << K_FIXED    << ",\n";
  f << "  \"gamma_fixed\": "     << GAMMA_FIXED << ",\n";
  f << "  \"prior_alpha_lo\": "  << prior_alpha_lo << ",\n";
  f << "  \"prior_alpha_hi\": "  << prior_alpha_hi << ",\n";
  f << "  \"prior_n_lo\": "      << prior_n_lo     << ",\n";
  f << "  \"prior_n_hi\": "      << prior_n_hi     << ",\n";
  f << "  \"prior_beta_lo\": "   << prior_beta_lo  << ",\n";
  f << "  \"prior_beta_hi\": "   << prior_beta_hi  << ",\n";
  f << "  \"x0\": [" << x0[0] << "," << x0[1] << "," << x0[2] << ","
    << x0[3] << "," << x0[4] << "," << x0[5] << "],\n";
  f << "  \"bin_format\": \"header uint64[N,D,L] then float32 row-major\"\n";
  f << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  int A = 10;
  int N_prior = 300000;
  double total_time = 10.0;
  double obs_dt = 0.2;
  std::uint64_t seed = 42ULL;
  int n_threads = static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) n_threads = 1;
  double sigma_obs = 5.0;
  std::string out_dir = "data/rep_partial_K20_A10_T10_N300k";

  double M10 = 0.0, P10 = 40.0, M20 = 0.0, P20 = 20.0, M30 = 0.0, P30 = 60.0;

  // True parameters for observed data
  double alpha_true = 1000.0, n_true = 2.0, beta_true = 5.0;

  // Prior bounds
  double prior_alpha_lo = 100.0, prior_alpha_hi = 5000.0;
  double prior_n_lo     = 1.0,   prior_n_hi     = 10.0;
  double prior_beta_lo  = 1.0,   prior_beta_hi  = 20.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if      (arg == "--A"             && i+1<argc) { A             = std::stoi(argv[++i]); }
    else if (arg == "--N_prior"       && i+1<argc) { N_prior       = std::stoi(argv[++i]); }
    else if (arg == "--T"             && i+1<argc) { total_time    = std::stod(argv[++i]); }
    else if (arg == "--obs_dt"        && i+1<argc) { obs_dt        = std::stod(argv[++i]); }
    else if (arg == "--seed"          && i+1<argc) { seed          = std::stoull(argv[++i]); }
    else if (arg == "--threads"       && i+1<argc) { n_threads     = std::stoi(argv[++i]); }
    else if (arg == "--sigma_obs"     && i+1<argc) { sigma_obs     = std::stod(argv[++i]); }
    else if (arg == "--out_dir"       && i+1<argc) { out_dir       = argv[++i]; }
    else if (arg == "--alpha"         && i+1<argc) { alpha_true    = std::stod(argv[++i]); }
    else if (arg == "--n"             && i+1<argc) { n_true        = std::stod(argv[++i]); }
    else if (arg == "--beta"          && i+1<argc) { beta_true     = std::stod(argv[++i]); }
    else if (arg == "--M10"           && i+1<argc) { M10           = std::stod(argv[++i]); }
    else if (arg == "--P10"           && i+1<argc) { P10           = std::stod(argv[++i]); }
    else if (arg == "--M20"           && i+1<argc) { M20           = std::stod(argv[++i]); }
    else if (arg == "--P20"           && i+1<argc) { P20           = std::stod(argv[++i]); }
    else if (arg == "--M30"           && i+1<argc) { M30           = std::stod(argv[++i]); }
    else if (arg == "--P30"           && i+1<argc) { P30           = std::stod(argv[++i]); }
    else if (arg == "--prior_alpha_lo"&& i+1<argc) { prior_alpha_lo= std::stod(argv[++i]); }
    else if (arg == "--prior_alpha_hi"&& i+1<argc) { prior_alpha_hi= std::stod(argv[++i]); }
    else if (arg == "--prior_n_lo"    && i+1<argc) { prior_n_lo    = std::stod(argv[++i]); }
    else if (arg == "--prior_n_hi"    && i+1<argc) { prior_n_hi    = std::stod(argv[++i]); }
    else if (arg == "--prior_beta_lo" && i+1<argc) { prior_beta_lo = std::stod(argv[++i]); }
    else if (arg == "--prior_beta_hi" && i+1<argc) { prior_beta_hi = std::stod(argv[++i]); }
    else { std::cerr << "Unknown argument: " << arg << "\n"; return 1; }
  }

  const std::array<double, 6> x0 = {M10, P10, M20, P20, M30, P30};
  const int n_intervals = util::compute_n_intervals(total_time, obs_dt);
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);

  std::filesystem::create_directories(out_dir);

  // Observed data at true parameters
  const double theta_obs[6] = {ALPHA0_FIXED, alpha_true, K_FIXED, n_true, beta_true, GAMMA_FIXED};
  const auto latent_obs = rep_common::simulate_split(theta_obs, splitmix64(seed + 1ULL),
                                         A, total_time, obs_dt, x0);
  const auto y_obs = observe_proteins(latent_obs, sigma_obs, splitmix64(seed + 2ULL));

  const auto observed_csv = std::filesystem::path(out_dir) / "repressilator_observed_partial_K20.csv";
  write_observed_csv(observed_csv, y_obs, latent_obs, n_intervals, obs_dt);

  // Prior bank
  std::vector<float> x_data(static_cast<std::size_t>(N_prior) * 3 * L);
  std::vector<float> theta_data(static_cast<std::size_t>(N_prior) * PARAM_DIM);

  std::uniform_real_distribution<double> u_alpha(prior_alpha_lo, prior_alpha_hi);
  std::uniform_real_distribution<double> u_n    (prior_n_lo,     prior_n_hi);
  std::uniform_real_distribution<double> u_beta (prior_beta_lo,  prior_beta_hi);

  const int n_workers = std::min(n_threads, N_prior);
  std::atomic<int> next_idx{0};
  std::atomic<int> completed{0};

  std::cout << "generating prior bank: N=" << N_prior << " A=" << A
            << " threads=" << n_workers << "\n" << std::flush;

  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_workers));
  for (int w = 0; w < n_workers; ++w) {
    workers.emplace_back([&]() {
      std::uniform_real_distribution<double> la  = u_alpha;
      std::uniform_real_distribution<double> ln  = u_n;
      std::uniform_real_distribution<double> lb  = u_beta;

      while (true) {
        const int n = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (n >= N_prior) break;

        const std::uint64_t base = splitmix64(seed + 3ULL + static_cast<std::uint64_t>(n));
        std::mt19937_64 gen(base);

        const double alpha_draw = la(gen);
        const double n_draw     = ln(gen);
        const double beta_draw  = lb(gen);

        const double theta_full[6] = {ALPHA0_FIXED, alpha_draw, K_FIXED,
                                      n_draw, beta_draw, GAMMA_FIXED};

        const auto latent = rep_common::simulate_split(theta_full, splitmix64(base ^ 0x9BU),
                                           A, total_time, obs_dt, x0);
        const auto y = observe_proteins(latent, sigma_obs, splitmix64(base ^ 0xA57C0DEULL));

        const std::size_t xbase = static_cast<std::size_t>(n) * 3 * L;
        for (int d = 0; d < 3; ++d)
          for (std::size_t t = 0; t < L; ++t)
            x_data[xbase + static_cast<std::size_t>(d) * L + t] =
                static_cast<float>(y[static_cast<std::size_t>(d) * L + t]);

        const std::size_t tbase = static_cast<std::size_t>(PARAM_DIM * n);
        theta_data[tbase + 0] = static_cast<float>(alpha_draw);
        theta_data[tbase + 1] = static_cast<float>(n_draw);
        theta_data[tbase + 2] = static_cast<float>(beta_draw);

        const int c = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((c % 10000) == 0 || c == N_prior)
          std::cout << "  " << c << " / " << N_prior << "\n" << std::flush;
      }
    });
  }
  for (auto &th : workers) th.join();

  const auto x_bin = std::filesystem::path(out_dir) /
      ("prior_x_N" + std::to_string(N_prior) + "_D3_T" + std::to_string(n_intervals + 1) + ".bin");
  const auto theta_bin = std::filesystem::path(out_dir) /
      ("prior_theta_N" + std::to_string(N_prior) + "_P3.bin");

  write_x_bin(x_bin, x_data, static_cast<std::uint64_t>(N_prior), 3, L);
  write_theta_bin(theta_bin, theta_data, static_cast<std::uint64_t>(N_prior), PARAM_DIM);

  const auto metadata = std::filesystem::path(out_dir) / "metadata.json";
  write_metadata_json(metadata, observed_csv, x_bin, theta_bin,
                      A, obs_dt, total_time, seed, N_prior, n_threads, sigma_obs,
                      prior_alpha_lo, prior_alpha_hi,
                      prior_n_lo,     prior_n_hi,
                      prior_beta_lo,  prior_beta_hi,
                      x0, n_intervals);

  std::cout << "saved_observed_csv=" << observed_csv << "\n";
  std::cout << "saved_x_bin="        << x_bin        << "\n";
  std::cout << "saved_theta_bin="    << theta_bin    << "\n";
  std::cout << "saved_metadata="     << metadata     << "\n";
  return 0;
}
