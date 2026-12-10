// Forward ABC-SMC using the release's seven hand-written voltage summaries.
// Edit the configuration below, rebuild, and run example_hh_inference.
#include "abc/abc_smc.hpp"
#include "sim/hh_solver.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

int main() {
  using HH = sim::HodgkinHuxley;
  // Configuration: edit here, not on the command line.
  const std::filesystem::path observed_csv = "data/hh_example/observed.csv";
  const std::filesystem::path output = "data/hh_example/posterior";
  const int particles = 256;
  const int rounds = 5;
  const std::string method = "strang"; // "strang" or "em"
  const double channel_population = 200.0;
  const int pilot_paths = 128;
  const int bank_size = 1;
  const int threads = 1;
  const std::uint64_t pilot_seed = 123, inference_seed = 42;
  const int max_attempts_per_particle = 10000;
  const double tolerance_quantile = 0.5, min_acceptance = 0.015;
  abc::ParamConfig prior;
  prior.parameter_template.resize(3);
  prior.parameter_template << 50.0, 5.0, 0.3;
  prior.inferred_indices = {0, 1}; // infer gNa and gK; keep gL fixed
  prior.prior = {{10.0, 100.0}, {1.0, 15.0}};
  if (std::filesystem::exists(output))
    throw std::runtime_error("Choose a new inference output directory");
  if (particles < 2 || rounds < 2) throw std::runtime_error("Use at least two particles and rounds");
  if (method != "strang" && method != "em") throw std::runtime_error("Choose strang or em");
  const auto solve = method == "strang" ? sim::simulate_hh_ls_path : sim::simulate_hh_em_path;

  // Load uniformly sampled observations. Only V is summarized; gates initialize simulations.
  std::ifstream csv(observed_csv);
  std::string line;
  if (!std::getline(csv, line) || (line != "t,V,m,h,n" && line != "t,V,m,h,n\r"))
    throw std::runtime_error("Expected a CSV with header t,V,m,h,n");
  std::vector<double> times, voltage;
  std::array<double, 4> x0{};
  while (std::getline(csv, line)) {
    if (line.empty() || line == "\r") continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    double t;
    std::array<double, 4> x;
    if (!(row >> t >> x[0] >> x[1] >> x[2] >> x[3]) || !std::isfinite(t) ||
        !std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); }))
      throw std::runtime_error("Invalid observation row");
    if (times.empty()) x0 = x;
    times.push_back(t);
    voltage.push_back(x[0]);
  }
  if (times.size() < 3) throw std::runtime_error("Need at least three observations");
  const double step = times[1] - times[0];
  if (!(step > 0.0)) throw std::runtime_error("Observation spacing must be positive");
  for (std::size_t i = 1; i < times.size(); ++i)
    if (std::abs(times[i] - times[0] - i * step) > 1e-8)
      throw std::runtime_error("Observations must be uniformly sampled");
  const double total_time = times.back() - times.front();

  sim::HHVoltageSummaryConfig summary_settings;

  auto simulate = [&](const double *theta, std::uint64_t seed) {
    // Noise settings are thread-local, so set them inside the simulator callback.
    HH::set_noise_levels(channel_population, channel_population, channel_population);
    return solve(theta, x0, total_time, step, seed).trajectory;
  };
  auto summarize = [&](const std::vector<double> &path) {
    return sim::hh_voltage_summary(path, HH::dim, summary_settings);
  };
  const auto observed = sim::hh_voltage_summary_from_voltage(voltage, summary_settings);

  // A small prior-predictive pilot scales the seven coordinates by their SDs.
  // This is distance standardization, not tilting calibration or network training.
  std::mt19937_64 random(pilot_seed);
  std::vector<double> mean(7, 0.0), variance(7, 0.0);
  Eigen::VectorXd theta(2), full_theta;
  for (int i = 0; i < pilot_paths; ++i) {
    prior.sample_random(random, theta);
    prior.fill_full(theta, full_theta);
    const auto s = summarize(simulate(full_theta.data(), random()));
    for (std::size_t j = 0; j < s.size(); ++j) {
      if (!std::isfinite(s[j])) throw std::runtime_error("Non-finite pilot summary");
      const double delta = s[j] - mean[j];
      mean[j] += delta / (i + 1);
      variance[j] += delta * (s[j] - mean[j]);
    }
  }
  std::vector<double> scale(7);
  for (std::size_t j = 0; j < scale.size(); ++j)
    scale[j] = variance[j] > 0.0 ? std::sqrt(variance[j] / (pilot_paths - 1)) : 1.0;
  auto distance = [&](const std::vector<double> &a, const std::vector<double> &b) {
    double squared = 0.0;
    for (std::size_t j = 0; j < a.size(); ++j) squared += std::pow((a[j] - b[j]) / scale[j], 2);
    return std::sqrt(squared);
  };

  std::filesystem::create_directories(output);
  auto save_round = [&](const abc::RoundResult &round) {
    std::ostringstream name;
    name << "round_" << std::setw(2) << std::setfill('0') << round.summary.round << ".csv";
    std::ofstream file(output / name.str());
    if (!file) throw std::runtime_error("Cannot write particles");
    file << std::setprecision(17) << "gNa,gK,weight\n";
    for (const auto &p : round.particles) file << p.inferred_parameters[0] << ',' << p.inferred_parameters[1] << ',' << p.weight << '\n';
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
  const auto result = abc::forward_abc_smc(prior, observed, inference_settings, simulate, summarize, distance);

  std::ofstream summary(output / "round_summary.csv");
  if (!summary) throw std::runtime_error("Cannot write round summary");
  summary << std::setprecision(17) << "round,tolerance,acceptance,inference_paths,cumulative_inference_paths,pilot_paths\n";
  int cumulative = 0;
  for (std::size_t r = 0; r < result.rounds.size(); ++r) {
    cumulative += result.rounds[r].summary.round_simulations;
    summary << r << ',' << result.rounds[r].summary.threshold << ',' << result.rounds[r].summary.acceptance_rate
            << ',' << result.rounds[r].summary.round_simulations << ',' << cumulative << ',' << pilot_paths << '\n';
  }
  std::cout << "Saved " << result.rounds.size() << " rounds to " << output
            << "; inference paths=" << result.total_simulations << "; pilot paths=" << pilot_paths << '\n';
}
