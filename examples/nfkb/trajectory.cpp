// Edit the configuration, rebuild, and run example_nfkb_trajectory (no arguments).
#include "nfkb/inference/nfkb_common.hpp"
#include "../support.hpp"

int main() {
  using Model = sim::NFkB;
  // Configuration: theta, initial state, observation grid and numerical method.
  const std::vector<double> theta = {0.08, 0.074, 2.2e-5, 1.8e-3, 1.0};
  const double omega = 10000.0;
  const double total_time = 200.0, observation_interval = 5.0;
  const int substeps = 40; // integration h = observation_interval / substeps
  const std::string method = "ndn"; // "ndn" or "em"
  const std::uint64_t seed = 2026;
  const std::filesystem::path output = "data/nfkb_example/observed.csv";
  const std::vector<std::string> state_names = {"Nc", "Ic", "NIc", "Nn", "In", "NIn", "Im", "Kn", "Ka", "Am", "A", "NIp"};

  sim::BrownianNoise noise(Model::n_reactions, seed);
  std::vector<double> path;
  Model::set_omega(omega); // also retains the release model's existing rate scaling
  const auto x0 = Model::default_x0_counts(Model::params_from_theta(theta.data()));
  if (method == "ndn") {
    const auto cache = Model::make_ndn_drift_cache(theta.data(), observation_interval / substeps);
    // Joint noise half step, symmetric coordinate drift sweeps, joint noise half step.
    auto step = [&cache](double *x, double, const double *increments, const double *th) {
      nfkb_common::diffusion_kick(x, increments, th);
      Model::ndn_drift_operator(x, cache);
      nfkb_common::diffusion_kick(x, increments + Model::n_reactions, th);
    };
    path = sim::solve_halves<Model>(step, noise, theta.data(), x0,
                                    total_time, observation_interval, substeps);
  } else if (method == "em") {
    path = sim::solve_full<Model>(Model::em_step, noise, theta.data(), x0,
                                  total_time, observation_interval, substeps);
  } else {
    throw std::runtime_error("Choose ndn or em");
  }
  example::write_trajectory(output, state_names, path, observation_interval);
  std::cout << "Saved trajectory to " << output << '\n';
}
