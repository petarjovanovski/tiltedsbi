#include "abc/neural_summary.hpp"
#include "helpers.hpp"
#include "nfkb_common.hpp"
#include "sim/models/nfkb.hpp"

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

using NF = sim::NFkB;
using nfkb_common::splitmix64;
constexpr int OBS_D = 11;

std::array<double, 5> parse_theta(const std::string &text) {
  std::array<double, 5> theta{};
  std::stringstream stream(text);
  std::string field;
  int i = 0;
  while (std::getline(stream, field, ',')) {
    if (i >= 5)
      throw std::runtime_error("theta must contain five values");
    theta[static_cast<std::size_t>(i++)] = std::stod(field);
  }
  if (i != 5)
    throw std::runtime_error("theta must contain five values");
  return theta;
}

void usage() {
  std::cerr
      << "Usage: nfkb_summary_stability --nn-model <model.pt> --out <csv> "
         "--theta <TNFKB,kc1a,c5a,kbA20,dose> [--label truth] "
         "[--A-list 40,32,25,20,16,10] [--reference-A 10000] "
         "[--skip-reference] "
         "[--n-paths 1000] [--threads 48] [--T 200] [--obs-dt 5] "
         "[--omega 10000] [--seed 42]\n";
}

} // namespace

int main(int argc, char **argv) {
#ifndef USE_TORCH
  (void)argc;
  (void)argv;
  throw std::runtime_error("nfkb_summary_stability requires USE_TORCH");
#else
  std::string model_path;
  std::string output_path;
  std::string label = "scenario";
  std::vector<int> A_values = {40, 32, 25, 20, 16, 10};
  std::array<double, 5> theta = {0.08, 0.074, 2.2e-5, 0.0018, 1.0};
  int reference_A = 10000;
  bool skip_reference = false;
  int n_paths = 1000;
  int threads = 48;
  double total_time = 200.0;
  double obs_dt = 5.0;
  double omega = 10000.0;
  std::uint64_t seed = 42ULL;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--nn-model" && i + 1 < argc)
      model_path = argv[++i];
    else if (arg == "--out" && i + 1 < argc)
      output_path = argv[++i];
    else if (arg == "--label" && i + 1 < argc)
      label = argv[++i];
    else if (arg == "--theta" && i + 1 < argc)
      theta = parse_theta(argv[++i]);
    else if (arg == "--A-list" && i + 1 < argc)
      A_values = expu::parse_int_list(argv[++i]);
    else if (arg == "--reference-A" && i + 1 < argc)
      reference_A = std::stoi(argv[++i]);
    else if (arg == "--skip-reference")
      skip_reference = true;
    else if (arg == "--n-paths" && i + 1 < argc)
      n_paths = std::stoi(argv[++i]);
    else if (arg == "--threads" && i + 1 < argc)
      threads = std::stoi(argv[++i]);
    else if (arg == "--T" && i + 1 < argc)
      total_time = std::stod(argv[++i]);
    else if (arg == "--obs-dt" && i + 1 < argc)
      obs_dt = std::stod(argv[++i]);
    else if (arg == "--omega" && i + 1 < argc)
      omega = std::stod(argv[++i]);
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
  if (reference_A <= 0 || n_paths <= 0 || threads <= 0 || !(obs_dt > 0.0) ||
      !(total_time > 0.0) || !(omega > 0.0)) {
    throw std::runtime_error("invalid numeric argument");
  }

  NF::set_omega(omega);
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
  output << "scenario,method,A,h,path,seed,TNFKB,kc1a,c5a,kbA20,dose,"
            "summary_kc1a,summary_c5a,summary_kbA20,summary_dose,"
            "exp_summary_kc1a,exp_summary_c5a,exp_summary_kbA20,"
            "exp_summary_dose,simulation_seconds\n";

  std::vector<std::pair<std::string, int>> configurations;
  if (!skip_reference)
    configurations.emplace_back("em", reference_A);
  for (const int A : A_values) {
    if (A <= 0)
      throw std::runtime_error("all A values must be positive");
    configurations.emplace_back("em", A);
    configurations.emplace_back("kickdriftkick", A);
  }

  const std::size_t trajectory_size =
      static_cast<std::size_t>(OBS_D) * static_cast<std::size_t>(timepoints);
  for (const auto &configuration : configurations) {
    const std::string method = configuration.first;
    const int A = configuration.second;
    const auto simulate = (method == "em")
                              ? &nfkb_common::simulate_em
                              : &nfkb_common::simulate_noise_drift_noise;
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
          const auto trajectory =
              simulate(theta.data(), path_seed, A, total_time, obs_dt);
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
      output << label << ',' << method << ',' << A << ','
             << obs_dt / static_cast<double>(A) << ',' << path << ','
             << path_seed;
      for (double value : theta)
        output << ',' << value;
      for (int k = 0; k < 4; ++k)
        output << ',' << accessor[path][k];
      for (int k = 0; k < 4; ++k)
        output << ',' << std::exp(static_cast<double>(accessor[path][k]));
      output << ',' << simulation_seconds[static_cast<std::size_t>(path)];
      output << '\n';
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
