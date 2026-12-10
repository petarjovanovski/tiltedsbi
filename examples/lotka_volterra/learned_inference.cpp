// Forward ABC-SMC using the separately trained summary network.
// Edit the configuration, rebuild, and run example_lv_learned_inference (no
// arguments).
#include "../support.hpp"
#include "abc/neural_summary.hpp"
#include "abc/summary_io.hpp"
#include "lotka_volterra/inference/lv_common.hpp"

int main() {
  // Configuration: all paths, parameters and numerical/inference settings live
  // here.
  const std::filesystem::path observed_csv = "data/lv_example/observed.csv";
  const std::filesystem::path output = "data/lv_example/learned_posterior";
  const double total_time = 50.0, observation_interval = 1.0;
  const int substeps = 20; // integration h = observation_interval / substeps
  const std::string method = "strang"; // "strang" or "em"
  const std::array<double, 2> x0 = {100.0, 100.0};
  const int particles = 64, rounds = 4;
  const int bank_size = 1, threads = 1;
  const std::uint64_t inference_seed = 42;
  const int max_attempts_per_particle = 10000;
  const double tolerance_quantile = 0.5, min_acceptance = 0.015;
  const std::vector<std::string> observed_names = {"X1", "X2"};
  const std::vector<std::string> parameter_names = {"theta1", "theta2",
                                                    "theta3"};
  abc::ParamConfig prior;
  prior.parameter_template.resize(3);
  prior.parameter_template << 0.5, 0.0025, 0.3;
  prior.inferred_indices = {
      0, 1, 2}; // order matches parameter_names and prior bounds
  prior.prior = {{0.2, 0.8}, {0.001, 0.005}, {0.1, 0.5}};

  if (std::filesystem::exists(output))
    throw std::runtime_error(
        "Choose a new inference output directory in the configuration");
  if (method != "strang" && method != "em")
    throw std::runtime_error("Choose strang or em");
  const auto observed_path = example::read_trajectory(
      observed_csv, observed_names, total_time, observation_interval);
  const auto solve = method == "strang" ? lv_common::simulate_stranglt
                                        : lv_common::simulate_em;
  auto simulate = [&](const double *theta, std::uint64_t seed) {
    const auto full =
        solve(theta, seed, substeps, total_time, observation_interval, x0);
    return full;
  };
  // The training sample also supplies the covariance for summary whitening.
  const std::filesystem::path training = "data/lv_example/training";
  const auto metadata =
      abc::load_dataset_metadata(training / "network/metadata.json");
  abc::NeuralSummary network;
  network.load(metadata.torchscript.string(), metadata.obs_dim,
               metadata.data_length);
  auto summarize = [&](const std::vector<double> &path) {
    abc::TrajectoryBatch batch;
    batch.n = 1;
    batch.d = 2;
    batch.l = path.size() / 2;
    batch.data.assign(path.begin(), path.end());
    abc::preprocess_paths(batch, metadata.log_input, metadata.clip_input_max);
    const Eigen::MatrixXd summaries = abc::summarize_paths(network, batch);
    return std::vector<double>(summaries.data(),
                               summaries.data() + summaries.cols());
  };
  auto training_paths = abc::read_x_bin(training / "trajectories.bin");
  abc::preprocess_paths(training_paths, metadata.log_input,
                        metadata.clip_input_max);
  const auto training_summaries = abc::summarize_paths(network, training_paths);
  const auto whitening = abc::fit_summary_whitening(training_summaries, 1e-8);
  const auto observed = summarize(observed_path);
  auto distance = [&](const std::vector<double> &a,
                      const std::vector<double> &b) {
    const Eigen::Map<const Eigen::VectorXd> first(a.data(), a.size()),
        second(b.data(), b.size());
    return whitening.cholesky_factor.triangularView<Eigen::Lower>()
        .solve(first - second)
        .norm();
  };

  std::filesystem::create_directories(output);
  auto save_round = [&](const abc::RoundResult &round) {
    example::save_particles(output, round.summary.round, round.particles,
                            parameter_names);
  };
  abc::ABCSMCConfig inference_settings;
  inference_settings.maximum_rounds = rounds;
  inference_settings.number_of_particles = particles;
  inference_settings.seed = inference_seed;
  inference_settings.max_attempts_per_particle = max_attempts_per_particle;
  inference_settings.quantile = tolerance_quantile;
  inference_settings.minimum_acceptance_rate = min_acceptance;
  inference_settings.simulations_per_parameter = bank_size;
  inference_settings.number_of_threads = threads;
  inference_settings.round_callback = save_round;
  const auto result = abc::forward_abc_smc(prior, observed, inference_settings,
                                           simulate, summarize, distance);
  example::save_costs(output, result, training_paths.n);
  std::cout << "Saved " << result.rounds.size() << " rounds to " << output
            << "; inference paths=" << result.total_simulations
            << "; prior-predictive paths=" << training_paths.n << '\n';
}
