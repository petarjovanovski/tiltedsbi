// Learned-summary ABC-SMC for LV theta2. Edit the settings and prior below.
// Usage: example_abc_smc DATA_DIR CALIBRATION_DIR OUTPUT_DIR forward|tilted
#include "abc/abc_smc.hpp"
#include "abc/inference_output.hpp"
#include "abc/neural_summary.hpp"
#include "sim/observation.hpp"
#include "utilities.hpp"
#include "lotka_volterra/inference/lv_common.hpp"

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
  prior.parameter_template.resize(3);
  prior.parameter_template << 0.5, 0.0025, 0.3;
  prior.inferred_indices = {1};
  prior.prior = {{0.0005, 0.01}};

  // Training and calibration are separate steps. These files record the
  // network's dimensions, preprocessing, whitening, observed summary and tau^2.
  const auto metadata = abc::load_dataset_metadata(data_dir / "lightning/metadata.json");
  const auto calibration = abc::load_calibration(calibration_dir);
  abc::NeuralSummary network;
  network.load(metadata.torchscript.string(), metadata.obs_dim, metadata.data_length);

  // Small inference settings. The loaded calibration can use P=50 independently.
  abc::ABCSMCConfig inference;
  inference.number_of_particles = 32;
  inference.maximum_rounds = 3;
  inference.simulations_per_parameter = 1;
  inference.number_of_threads = 1;
  inference.observation_dimension = 2;
  inference.number_of_timepoints = metadata.data_length;
  inference.seed = 42;
  inference.initial_threshold = calibration.h0; // initial ABC tolerance (not squared)
  inference.tau_squared = calibration.c_selected; // calibrated tau^2
  inference.max_attempts_per_particle = 200;
  inference.minimum_acceptance_rate = 0.015;
  inference.parameter_guidance = mode == "tilted";
  inference.threshold_rule = mode == "tilted"
      ? abc::ThresholdRule::TiltWeightedAcceptedDistance
      : abc::ThresholdRule::MeanAcceptedDistance;

  auto simulate = [&](const Eigen::VectorXd &theta, std::uint64_t seed) {
    const auto latent = lv_common::simulate_stranglt(
        theta.data(), seed, substeps, total_time, observation_interval, initial_state);
    return sim::observe_trajectory(latent, 2, {0, 1}, measurement_sd, util::splitmix64(seed ^ 0xBC1D2A64ULL));
  };
  auto summarize = [&](abc::TrajectoryBatch paths) {
    abc::preprocess_paths(paths, metadata.log_input, metadata.clip_input_max);
    return abc::summarize_paths(network, paths);
  };

  std::filesystem::create_directories(output_dir);
  const std::vector<std::string> names = {"theta2"};
  inference.round_callback = [&](const abc::RoundResult &round) {
    abc::write_round_files(output_dir, round, names, inference.simulations_per_parameter);
  };
  const auto result = (inference.parameter_guidance ? abc::tilted_abc_smc(prior, calibration, inference, simulate, summarize) : abc::forward_abc_smc(prior, calibration, inference, simulate, summarize));
  if (result.rounds.empty())
    throw std::runtime_error("No complete inference round");
  abc::write_round_summary_csv(output_dir / "round_summary.csv", result,
                               names, inference.simulations_per_parameter);
  std::cout << "Saved " << result.rounds.size() << " rounds to " << output_dir << '\n';
}
