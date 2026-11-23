// Learned-summary ABC-SMC for LV theta2. Edit the settings and prior below.
// Usage: example_abc_smc DATA_DIR CALIBRATION_DIR OUTPUT_DIR forward|tilted
#include "abc/bank_abc_smc.hpp"
#include "abc/bank_output.hpp"
#include "abc/neural_summary.hpp"
#include "sim/lv_observation.hpp"
#include "lv/inference/lv_common.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "Usage: example_abc_smc DATA_DIR CALIBRATION_DIR OUTPUT_DIR forward|tilted\n";
    return 2;
  }
  const std::filesystem::path data_dir = argv[1];
  const std::filesystem::path calibration_dir = argv[2];
  const std::filesystem::path output_dir = argv[3];
  const std::string mode = argv[4];
  if (mode != "forward" && mode != "tilted")
    throw std::runtime_error("Choose forward or tilted");
  if (std::filesystem::exists(output_dir))
    throw std::runtime_error("Choose a new output directory");

  // Model, observation design, and prior. theta1 and theta3 are fixed.
  const double total_time = 50.0;
  const double observation_interval = 1.0;
  const int substeps = 10; // integration step = observation_interval / substeps
  const double measurement_sd = 10.0;
  const std::array<double, 2> initial_state = {100.0, 100.0};
  abc::ParamConfig prior;
  prior.theta_fixed = {0.5, 0.0025, 0.3};
  prior.random_idx = {1};
  prior.prior = {{0.0005, 0.01}};

  // Training and calibration are separate steps. These files record the
  // network's dimensions, preprocessing, whitening, observed summary and tau^2.
  const auto metadata = abc::load_dataset_metadata(data_dir / "lightning/metadata.json");
  const auto calibration = abc::load_calibration(calibration_dir);
  abc::NeuralSummary network;
  network.load(metadata.torchscript.string(), metadata.obs_dim, metadata.data_length);

  // Small example settings. Paper runs use 10,000 particles and P=50.
  abc::BankABCSMCConfig inference;
  inference.n_particles = 32;
  inference.n_rounds = 3;
  inference.bank_size = 1;
  inference.n_threads = 1;
  inference.obs_dim = 2;
  inference.data_length = metadata.data_length;
  inference.seed = 42;
  inference.h0 = calibration.h0; // squared initial tolerance
  inference.c_selected = calibration.c_selected; // calibrated tau^2
  inference.cap_factor = 200;
  inference.min_acceptance = 0.015;
  inference.parameter_guidance = mode == "tilted";
  inference.threshold_rule = mode == "tilted"
      ? abc::BankThresholdRule::RhoWeightedAcceptedMean
      : abc::BankThresholdRule::DistanceMedian;

  auto simulate = [&](const std::vector<double> &theta, std::uint64_t seed) {
    const auto latent = lv_common::simulate_stranglt(
        theta.data(), seed, substeps, total_time, observation_interval, initial_state);
    return sim::observe_lv_full(latent, measurement_sd, seed);
  };
  auto summarize = [&](abc::Tensor3f paths) {
    abc::preprocess_paths(paths, metadata.log_input, metadata.clip_input_max);
    return abc::summarize_paths(network, paths);
  };

  std::filesystem::create_directories(output_dir);
  const std::vector<std::string> names = {"theta2"};
  inference.round_callback = [&](const abc::BankRoundResult &round) {
    abc::write_round_files(output_dir, round, names, inference.bank_size);
  };
  const auto result = abc::guided_abc_smc(prior, calibration, inference, simulate, summarize);
  if (result.rounds.empty())
    throw std::runtime_error("No complete inference round");
  abc::write_round_summary_csv(output_dir / "round_summary.csv", result,
                               names, inference.bank_size);
  std::cout << "Saved " << result.rounds.size() << " rounds to " << output_dir << '\n';
}
