#include "sim/hh_solver.hpp"
#include "sim/models/hodgkin_huxley.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using HH = sim::HodgkinHuxley;

void write_observed_csv(const std::string &path, const sim::HHPath &path_data) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  const std::size_t L = path_data.times.size();
  if (path_data.trajectory.size() != 4 * L) {
    throw std::runtime_error("write_observed_csv: trajectory shape mismatch");
  }

  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Could not open output CSV: " + path);
  }
  f << std::setprecision(17);
  f << "t,V,m,h,n\n";
  for (std::size_t i = 0; i < L; ++i) {
    f << path_data.times[i] << "," << path_data.trajectory[0 * L + i] << ","
      << path_data.trajectory[1 * L + i] << "," << path_data.trajectory[2 * L + i] << ","
      << path_data.trajectory[3 * L + i] << "\n";
  }
}

void print_usage() {
  std::cerr << "Usage: generate_hh_observed [--dt <float>] "
               "[--T <float>] [--seed <u64>] [--gNa <float>] [--gK <float>] "
               "[--gL <float>] [--Nm <float>] [--Nh <float>] [--Nn <float>] "
               "[--out <path>]\n";
}

} // namespace

int main(int argc, char **argv) {
  double dt = 0.1;
  double total_time = 100.0;
  uint64_t seed = 2026ULL;
  double gNa = 50.0;
  double gK = 5.0;
  double gL = 0.3;
  double Nm = 2000.0;
  double Nh = 2000.0;
  double Nn = 2000.0;
  std::string out_csv = "data/hh_observed.csv";

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--dt" && i + 1 < argc) {
      dt = std::stod(argv[++i]);
    } else if (arg == "--T" && i + 1 < argc) {
      total_time = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<uint64_t>(std::stoull(argv[++i]));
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
    } else if (arg == "--out" && i + 1 < argc) {
      out_csv = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      print_usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (!(dt > 0.0)) {
    throw std::runtime_error("dt must be > 0");
  }
  if (!(total_time > 0.0)) {
    throw std::runtime_error("T must be > 0");
  }
  if (!(Nm > 0.0) || !(Nh > 0.0) || !(Nn > 0.0)) {
    throw std::runtime_error("Nm, Nh, Nn must be > 0");
  }
  HH::set_noise_levels(Nm, Nh, Nn);

  const std::array<double, HH::dim> x0 = {-65.0, 0.05, 0.6, 0.32};
  const std::vector<double> theta_true = {gNa, gK, gL};

  // Observed data: Euler--Maruyama on a fine grid.
  const sim::HHPath path_data =
      sim::simulate_hh_em_path(theta_true.data(), x0, total_time, dt, seed);
  write_observed_csv(out_csv, path_data);

  std::cout << "saved_observed_csv=" << out_csv << "\n";
  std::cout << "solver=em dt=" << dt << " T=" << total_time
            << " seed=" << seed << "\n";
  std::cout << "theta_true=[gNa=" << gNa << ", gK=" << gK << ", gL=" << gL
            << "]\n";
  std::cout << "noise_levels=[Nm=" << Nm << ", Nh=" << Nh << ", Nn=" << Nn
            << "]\n";
  return 0;
}
