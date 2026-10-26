#include "rep_common.hpp"
#include "utilities.hpp"
#include "abc/neural_summary.hpp"
#include "exp/common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef USE_TORCH
#include <ATen/Parallel.h>
#include <torch/script.h>
#endif

namespace {

using REP = rep_common::REP;
constexpr int D = REP::dim;
constexpr int OBS_D = D;

using util::splitmix64;

std::array<double, 6> parse_theta(const std::string &text) {
  std::array<double, 6> theta{};
  std::stringstream stream(text);
  std::string field;
  int i = 0;
  while (std::getline(stream, field, ',')) {
    if (i >= 6)
      throw std::runtime_error("theta must contain six values");
    theta[static_cast<std::size_t>(i++)] = std::stod(field);
  }
  if (i != 6)
    throw std::runtime_error("theta must contain six values");
  return theta;
}

std::array<double, 6> parse_initial_state(const std::string &text) {
  std::array<double, 6> state{};
  std::stringstream stream(text);
  std::string field;
  int i = 0;
  while (std::getline(stream, field, ',')) {
    if (i >= 6)
      throw std::runtime_error("initial state must contain six values");
    state[static_cast<std::size_t>(i++)] = std::stod(field);
  }
  if (i != 6)
    throw std::runtime_error("initial state must contain six values");
  return state;
}

void usage() {
  std::cerr
      << "Usage: repressilator_summary_stability --nn-model <model.pt> "
         "--out <csv> [--theta <alpha0,alpha,K,n,beta,gamma>] "
         "[--x0 <M1,P1,M2,P2,M3,P3>] "
         "[--A-list 4,5,8,10,20,25,40,50,100,125,200] "
         "[--reference-A 10000] [--n-paths 5000] "
         "[--threads 48] [--T 100] [--obs-dt 2] [--seed 42]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  (void)argc;
  (void)argv;
  throw std::runtime_error("repressilator_summary_stability requires USE_TORCH");
#else
  std::string model_path;
  std::string output_path;
  std::vector<int> A_values = {4, 5, 8, 10, 20, 25, 40, 50, 100, 125, 200};
  std::array<double, 6> theta = {1.0, 1000.0, 20.0, 2.0, 5.0, 1.0};
  std::array<double, 6> initial_state = {0.0, 40.0, 0.0, 20.0, 0.0, 60.0};
  int reference_A = 10000;
  int n_paths = 5000;
  int threads = 48;
  double total_time = 100.0;
  double obs_dt = 2.0;
  std::uint64_t seed = 42ULL;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--nn-model" && i + 1 < argc)
      model_path = argv[++i];
    else if (arg == "--out" && i + 1 < argc)
      output_path = argv[++i];
    else if (arg == "--theta" && i + 1 < argc)
      theta = parse_theta(argv[++i]);
    else if (arg == "--x0" && i + 1 < argc)
      initial_state = parse_initial_state(argv[++i]);
    else if (arg == "--A-list" && i + 1 < argc)
      A_values = expu::parse_int_list(argv[++i]);
    else if (arg == "--reference-A" && i + 1 < argc)
      reference_A = std::stoi(argv[++i]);
    else if (arg == "--n-paths" && i + 1 < argc)
      n_paths = std::stoi(argv[++i]);
    else if (arg == "--threads" && i + 1 < argc)
      threads = std::stoi(argv[++i]);
    else if (arg == "--T" && i + 1 < argc)
      total_time = std::stod(argv[++i]);
    else if (arg == "--obs-dt" && i + 1 < argc)
      obs_dt = std::stod(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)
      seed = static_cast<std::uint64_t>(std::stoull(argv[++i]));
    else if (arg == "--help" || arg == "-h") {
      usage();
      return 0;
    } else {
      usage();
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }

  if (model_path.empty() || output_path.empty()) {
    usage();
    throw std::runtime_error("--nn-model and --out are required");
  }
  if (reference_A <= 0 || n_paths <= 0 || threads <= 0 ||
      !(obs_dt > 0.0) || !(total_time > 0.0)) {
    throw std::runtime_error("invalid numeric argument");
  }
  const int n_intervals =
      static_cast<int>(std::llround(total_time / obs_dt));
  if (std::abs(n_intervals * obs_dt - total_time) > 1e-10)
    throw std::runtime_error("obs_dt must divide [0,T]");
  const int timepoints = n_intervals + 1;

  at::set_num_threads(1);
  at::set_num_interop_threads(1);
  abc::NeuralSummary summary;
  summary.load(model_path, OBS_D, timepoints);

  const auto parent = std::filesystem::path(output_path).parent_path();
  if (!parent.empty())
    std::filesystem::create_directories(parent);
  std::ofstream output(output_path);
  if (!output)
    throw std::runtime_error("cannot open output CSV: " + output_path);
  output << "method,A,h,path,seed,alpha0,alpha,K,n,beta,gamma,"
            "summary_alpha0,summary_alpha,summary_n,summary_beta,"
            "exp_summary_alpha0,exp_summary_alpha,exp_summary_n,"
            "exp_summary_beta,simulation_seconds\n";

  std::vector<std::pair<std::string, int>> configurations;
  configurations.emplace_back("em", reference_A);
  for (const int A : A_values) {
    if (A <= 0)
      throw std::runtime_error("all A values must be positive");
    configurations.emplace_back("em", A);
    configurations.emplace_back("split", A);
  }

  const std::size_t trajectory_size =
      static_cast<std::size_t>(OBS_D) * static_cast<std::size_t>(timepoints);
  for (const auto &configuration : configurations) {
    const std::string method = configuration.first;
    const int A = configuration.second;
    const auto simulate = (method == "em") ? &rep_common::simulate_em
                                           : &rep_common::simulate_split;
    std::vector<float> trajectories(static_cast<std::size_t>(n_paths) *
                                    trajectory_size);
    std::vector<double> simulation_seconds(static_cast<std::size_t>(n_paths));
    std::atomic<int> next_path{0};
    std::vector<std::thread> workers;
    const int worker_count = std::min(threads, n_paths);
    workers.reserve(static_cast<std::size_t>(worker_count));
    const auto configuration_start = std::chrono::steady_clock::now();
    for (int worker = 0; worker < worker_count; ++worker) {
      workers.emplace_back([&]() {
        while (true) {
          const int path = next_path.fetch_add(1);
          if (path >= n_paths)
            break;
          const std::uint64_t path_seed =
              splitmix64(seed + static_cast<std::uint64_t>(path));
          const auto simulation_start = std::chrono::steady_clock::now();
          const auto trajectory = simulate(theta.data(), path_seed, A,
                                           total_time, obs_dt, initial_state);
          const auto simulation_end = std::chrono::steady_clock::now();
          simulation_seconds[static_cast<std::size_t>(path)] =
              std::chrono::duration<double>(simulation_end - simulation_start)
                  .count();
          const std::size_t offset =
              static_cast<std::size_t>(path) * trajectory_size;
          for (std::size_t j = 0; j < trajectory_size; ++j)
            trajectories[offset + j] = static_cast<float>(trajectory[j]);
        }
      });
    }
    for (auto &worker : workers)
      worker.join();
    const double configuration_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      configuration_start)
            .count();

    auto tensor = torch::from_blob(
        trajectories.data(), {n_paths, OBS_D, timepoints}, torch::kFloat32);
    torch::NoGradGuard no_grad;
    auto summaries = summary.model.forward({tensor}).toTensor().contiguous();
    if (summaries.dim() != 2 || summaries.size(0) != n_paths ||
        summaries.size(1) != 4) {
      throw std::runtime_error("network output must have shape (n_paths, 4)");
    }
    auto accessor = summaries.accessor<float, 2>();
    for (int path = 0; path < n_paths; ++path) {
      const std::uint64_t path_seed =
          splitmix64(seed + static_cast<std::uint64_t>(path));
      output << method << ',' << A << ','
             << obs_dt / static_cast<double>(A) << ',' << path << ','
             << path_seed;
      for (double value : theta)
        output << ',' << value;
      for (int k = 0; k < 4; ++k)
        output << ',' << accessor[path][k];
      for (int k = 0; k < 4; ++k)
        output << ',' << std::exp(static_cast<double>(accessor[path][k]));
      output << ',' << simulation_seconds[static_cast<std::size_t>(path)]
             << '\n';
    }
    output.flush();
    auto sorted_seconds = simulation_seconds;
    std::sort(sorted_seconds.begin(), sorted_seconds.end());
    const double median_seconds = sorted_seconds[sorted_seconds.size() / 2];
    std::cout << "completed method=" << method << " A=" << A
              << " paths=" << n_paths
              << " simulation_wall_seconds=" << configuration_seconds
              << " median_path_seconds=" << median_seconds << '\n';
  }
  std::cout << "saved=" << output_path << '\n';
  return 0;
#endif
}
