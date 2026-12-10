#include "sim/hh_solver.hpp"
#include "sim/models/hodgkin_huxley.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "utilities.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
struct DiffStats {
  double mean_abs = 0.0;
  double max_abs = 0.0;
  double rms = 0.0;
};

struct TimedTrajectory {
  std::vector<double> trajectory;
  double runtime_ms = 0.0;
};

template <typename F> TimedTrajectory time_simulation(F &&simulate) {
  const auto start = std::chrono::steady_clock::now();
  auto trajectory = simulate();
  const auto stop = std::chrono::steady_clock::now();
  const double runtime_ms =
      std::chrono::duration<double, std::milli>(stop - start).count();
  return {std::move(trajectory), runtime_ms};
}

double normalized_vn_rmse(const std::vector<double> &ref,
                          const std::vector<double> &candidate,
                          int coarsening_factor) {
  constexpr int dim = 4;
  const std::size_t ref_length = ref.size() / dim;
  const std::size_t length = candidate.size() / dim;
  if (ref.size() != dim * ref_length || candidate.size() != dim * length ||
      ref_length !=
          (length - 1) * static_cast<std::size_t>(coarsening_factor) + 1) {
    throw std::runtime_error("normalized_vn_rmse: trajectory shape mismatch");
  }

  double normalized_mse = 0.0;
  for (const int coordinate : {0, 3}) {
    double mean = 0.0;
    for (std::size_t i = 0; i < length; ++i) {
      const std::size_t ref_i =
          i * static_cast<std::size_t>(coarsening_factor);
      mean += ref[coordinate * ref_length + ref_i];
    }
    mean /= static_cast<double>(length);

    double variance = 0.0;
    double mse = 0.0;
    for (std::size_t i = 0; i < length; ++i) {
      const std::size_t ref_i =
          i * static_cast<std::size_t>(coarsening_factor);
      const double ref_value = ref[coordinate * ref_length + ref_i];
      const double diff =
          candidate[coordinate * length + i] - ref_value;
      variance += (ref_value - mean) * (ref_value - mean);
      mse += diff * diff;
    }
    const double denominator =
        std::max(variance / static_cast<double>(length), 1e-12);
    normalized_mse +=
        (mse / static_cast<double>(length)) / denominator;
  }
  return std::sqrt(normalized_mse / 2.0);
}

DiffStats summary_diff_stats(const std::vector<double> &a,
                             const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) {
    throw std::runtime_error("summary_diff_stats: summary size mismatch");
  }
  double sum_abs = 0.0;
  double max_abs = 0.0;
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    sum_abs += std::abs(d);
    max_abs = std::max(max_abs, std::abs(d));
    sum_sq += d * d;
  }
  const double n = static_cast<double>(a.size());
  return {sum_abs / n, max_abs, std::sqrt(sum_sq / n)};
}

std::vector<double> parse_h_list(const std::string &csv) {
  std::vector<double> hs;
  std::stringstream ss(csv);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) {
      continue;
    }
    hs.push_back(std::stod(tok));
  }
  if (hs.empty()) {
    throw std::runtime_error("--h_list parsed to empty");
  }
  std::sort(hs.begin(), hs.end());
  hs.erase(std::unique(hs.begin(), hs.end()), hs.end());
  return hs;
}

std::vector<double> coarsen_full_for_fixed_noise(
    const std::vector<double> &base, int dim, int block_half) {
  const std::size_t n_base_half = base.size() / static_cast<std::size_t>(dim);
  if (base.size() % static_cast<std::size_t>(dim) != 0 || block_half <= 0 ||
      n_base_half % static_cast<std::size_t>(2 * block_half) != 0) {
    throw std::runtime_error("Invalid full-increment coarsening");
  }
  const std::size_t n_steps =
      n_base_half / static_cast<std::size_t>(2 * block_half);
  // StoredBrownianNoise::next_full sums two stored half-increments. Store each complete
  // coarse increment in the first slot and zero in the second slot.
  std::vector<double> out(2 * n_steps * static_cast<std::size_t>(dim), 0.0);
  for (std::size_t step = 0; step < n_steps; ++step) {
    for (int r = 0; r < 2 * block_half; ++r) {
      const std::size_t source =
          (step * static_cast<std::size_t>(2 * block_half) +
           static_cast<std::size_t>(r)) *
          static_cast<std::size_t>(dim);
      for (int j = 0; j < dim; ++j) {
        out[(2 * step) * static_cast<std::size_t>(dim) +
            static_cast<std::size_t>(j)] +=
            base[source + static_cast<std::size_t>(j)];
      }
    }
  }
  return out;
}

std::vector<double> simulate_em_fixed(sim::StoredBrownianNoise &noise, const double *theta,
                                      const std::array<double, 4> &x0,
                                      double total_time, double obs_dt, int A) {
  return sim::solve_full<sim::HodgkinHuxley>(sim::HodgkinHuxley::em_step, noise,
                                             theta, x0, total_time, obs_dt, A);
}

std::vector<double> simulate_split_fixed(sim::StoredBrownianNoise &noise,
                                         const double *theta,
                                         const std::array<double, 4> &x0,
                                         double total_time, double obs_dt,
                                         int A) {
  auto split_step = [](double *x, double h, const double *dW, const double *th) {
    sim::HodgkinHuxley::casr_strang_step(x, h, dW, th);
  };
  return sim::solve_full<sim::HodgkinHuxley>(split_step, noise, theta, x0,
                                             total_time, obs_dt, A);
}

std::vector<double> simulate_lt_fixed(sim::StoredBrownianNoise &noise, const double *theta,
                                      const std::array<double, 4> &x0,
                                      double total_time, double obs_dt, int A) {
  auto lt_step = [](double *x, double h, const double *dW, const double *th) {
    sim::HodgkinHuxley::casr_lt_step(x, h, dW, th);
  };
  return sim::solve_full<sim::HodgkinHuxley>(lt_step, noise, theta, x0,
                                             total_time, obs_dt, A);
}

std::vector<double>
simulate_mil_fixed(sim::StoredBrownianNoise &noise, const double *theta,
                   const std::array<double, 4> &x0, double total_time,
                   double obs_dt, int A) {
  return sim::solve_full<sim::HodgkinHuxley>(sim::HodgkinHuxley::milstein_step,
                                             noise, theta, x0, total_time, obs_dt,
                                             A);
}

void print_usage() {
  std::cerr << "Usage: hh_compare --h_ref <float> --h_list <csv> "
               "[--T <float>] [--seed <u64>] "
               "[--gNa <float>] [--gK <float>] [--gL <float>] "
               "[--Nm <float>] [--Nh <float>] [--Nn <float>] "
               "[--summary_csv <path>]\n";
}

} // namespace

int main(int argc, char **argv) {
  double total_time = 100.0;
  std::uint64_t seed = 42ULL;
  double h_ref = 0.0;
  std::string h_list_csv;
  std::string summary_csv = "data/hh_summary_sweep.csv";
  double gNa = 50.0;
  double gK = 5.0;
  double gL = 0.3;
  double Nm = 2000.0;
  double Nh = 2000.0;
  double Nn = 2000.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    } else if (arg == "--h_ref" && i + 1 < argc) {
      h_ref = std::stod(argv[++i]);
    } else if (arg == "--h_list" && i + 1 < argc) {
      h_list_csv = argv[++i];
    } else if (arg == "--gNa" && i + 1 < argc) {
      gNa = std::stod(argv[++i]);
    } else if (arg == "--gK" && i + 1 < argc) {
      gK = std::stod(argv[++i]);
    } else if (arg == "--gL" && i + 1 < argc) {
      gL = std::stod(argv[++i]);
    } else if (arg == "--Nm" && i + 1 < argc) {
      Nm = std::stod(argv[++i]);
    } else if (arg == "--Nh" && i + 1 < argc) {
      Nh = std::stod(argv[++i]);
    } else if (arg == "--Nn" && i + 1 < argc) {
      Nn = std::stod(argv[++i]);
    } else if (arg == "--summary_csv" && i + 1 < argc) {
      summary_csv = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (!(total_time > 0.0)) {
    throw std::runtime_error("T must be > 0");
  }
  if (!(gNa > 0.0) || !(gK > 0.0) || !(gL > 0.0)) {
    throw std::runtime_error("gNa, gK, and gL must be > 0");
  }
  if (!(Nm > 0.0) || !(Nh > 0.0) || !(Nn > 0.0)) {
    throw std::runtime_error("Nm, Nh, and Nn must be > 0");
  }

  using HH = sim::HodgkinHuxley;
  HH::set_noise_levels(Nm, Nh, Nn);
  const std::array<double, HH::dim> x0 = {-65.0, 0.05, 0.6, 0.32};
  const double theta[3] = {gNa, gK, gL};

  if (h_list_csv.empty() || !(h_ref > 0.0)) {
    throw std::runtime_error("--h_ref > 0 and --h_list are required");
  }

  const auto h_list = parse_h_list(h_list_csv);
  const double n_ref_steps_real = total_time / h_ref;
  const long long n_ref_steps =
      static_cast<long long>(std::llround(n_ref_steps_real));
  if (n_ref_steps <= 0 ||
      std::fabs(n_ref_steps_real - static_cast<double>(n_ref_steps)) >
          1e-10 * std::max(1.0, std::fabs(n_ref_steps_real))) {
    throw std::runtime_error("T/h_ref must be an integer");
  }

  const long long n_half_total_ll = 2LL * n_ref_steps;
  if (n_half_total_ll <= 0LL || n_half_total_ll >
                                   static_cast<long long>(
                                       std::numeric_limits<int>::max())) {
    throw std::runtime_error("n_half_total too large");
  }

  const auto base = sim::generate_base_half_increments(
      HH::n_reactions, static_cast<int>(n_half_total_ll),
      0.5 * h_ref, seed);

  sim::StoredBrownianNoise noise_ref(HH::n_reactions, base);
  noise_ref.set_coarsening_factor(1);
  noise_ref.reset();
  const auto ref_traj =
      simulate_em_fixed(noise_ref, theta, x0, total_time, h_ref, 1);

  sim::HHVoltageSummaryConfig sum_cfg;

  const auto s_ref = sim::hh_voltage_summary(ref_traj, HH::dim, sum_cfg);
  if (s_ref.size() != 7) {
    throw std::runtime_error("Unexpected HH summary size");
  }

  const auto parent = std::filesystem::path(summary_csv).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream fout(summary_csv);
  if (!fout) {
    throw std::runtime_error("Could not open output summary CSV: " + summary_csv);
  }
  fout << "method,h,coarsening_factor,spike_count,rest_mean,rest_std,mean_v,std_v,skew_v,kurt_v,"
          "ref_spike_count,ref_rest_mean,ref_rest_std,ref_mean_v,ref_std_v,"
          "ref_skew_v,ref_kurt_v,delta_l2,trajectory_nrmse_vn,runtime_ms\n";

  auto write_row = [&](const std::string &method, double h,
                       int coarsening_factor,
                       const std::vector<double> &trajectory,
                       const std::vector<double> &s_cfg,
                       double runtime_ms) {
    const DiffStats d = summary_diff_stats(s_cfg, s_ref);
    const double delta_l2 =
        std::sqrt(static_cast<double>(s_cfg.size())) * d.rms;
    const double trajectory_nrmse =
        normalized_vn_rmse(ref_traj, trajectory, coarsening_factor);
    fout << method << "," << h << "," << coarsening_factor << ","
         << s_cfg[0] << ","
         << s_cfg[1] << "," << s_cfg[2] << "," << s_cfg[3] << "," << s_cfg[4]
         << "," << s_cfg[5] << "," << s_cfg[6] << "," << s_ref[0] << ","
         << s_ref[1] << "," << s_ref[2] << "," << s_ref[3] << "," << s_ref[4]
         << "," << s_ref[5] << "," << s_ref[6] << "," << delta_l2 << ","
         << trajectory_nrmse << "," << runtime_ms << "\n";
  };

  std::cout << "Native-grid sweep: EM reference with h_ref=" << h_ref
            << ", h_list:";
  for (double h : h_list) {
    std::cout << " " << h;
  }
  std::cout << "\n";
  std::cout << "theta=[gNa=" << gNa << ", gK=" << gK << ", gL=" << gL
            << "]\n";
  std::cout << "noise_levels=[Nm=" << Nm << ", Nh=" << Nh << ", Nn=" << Nn
            << "]\n";

  for (double h : h_list) {
    const double n_steps_real = total_time / h;
    const long long n_steps =
        static_cast<long long>(std::llround(n_steps_real));
    const double block_real = h / h_ref;
    const int block_half = static_cast<int>(std::llround(block_real));
    if (n_steps <= 0 ||
        std::fabs(n_steps_real - static_cast<double>(n_steps)) >
            1e-10 * std::max(1.0, std::fabs(n_steps_real)) ||
        block_half <= 0 ||
        std::fabs(block_real - static_cast<double>(block_half)) >
            1e-10 * std::max(1.0, std::fabs(block_real))) {
      throw std::runtime_error("Invalid h in --h_list for exact coarsening: " +
                               std::to_string(h));
    }

    const auto prepared =
        coarsen_full_for_fixed_noise(base, HH::n_reactions, block_half);

    sim::StoredBrownianNoise n_em(HH::n_reactions, prepared);
    n_em.reset();
    const auto tr_em = time_simulation(
        [&] { return simulate_em_fixed(n_em, theta, x0, total_time, h, 1); });
    write_row("em", h, block_half, tr_em.trajectory,
              sim::hh_voltage_summary(tr_em.trajectory, HH::dim, sum_cfg),
              tr_em.runtime_ms);

    sim::StoredBrownianNoise n_split(HH::n_reactions, prepared);
    n_split.reset();
    const auto tr_split = time_simulation([&] {
      return simulate_split_fixed(n_split, theta, x0, total_time, h, 1);
    });
    write_row(
        "split", h, block_half, tr_split.trajectory,
        sim::hh_voltage_summary(tr_split.trajectory, HH::dim, sum_cfg),
        tr_split.runtime_ms);

    sim::StoredBrownianNoise n_lt(HH::n_reactions, prepared);
    n_lt.reset();
    const auto tr_lt = time_simulation(
        [&] { return simulate_lt_fixed(n_lt, theta, x0, total_time, h, 1); });
    write_row("lt", h, block_half, tr_lt.trajectory,
              sim::hh_voltage_summary(tr_lt.trajectory, HH::dim, sum_cfg),
              tr_lt.runtime_ms);

    sim::StoredBrownianNoise n_mil(HH::n_reactions, prepared);
    n_mil.reset();
    const auto tr_mil = time_simulation([&] {
      return simulate_mil_fixed(n_mil, theta, x0, total_time, h, 1);
    });
    write_row(
        "milstein", h, block_half, tr_mil.trajectory,
        sim::hh_voltage_summary(tr_mil.trajectory, HH::dim, sum_cfg),
        tr_mil.runtime_ms);
  }

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Saved summary CSV: " << summary_csv << "\n";
  return 0;
}
