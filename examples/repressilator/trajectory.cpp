// Edit the configuration, rebuild, and run example_rep_trajectory (no arguments).
#include "repressilator/inference/rep_common.hpp"
#include "../support.hpp"

int main() {
  using Model = sim::Repressilator;
  // Configuration: theta, initial state, observation grid and numerical method.
  const std::vector<double> theta = {1.0, 1000.0, 20.0, 2.0, 5.0, 1.0};
  const std::array<double, Model::dim> x0 = {0.0, 40.0, 0.0, 20.0, 0.0, 60.0};
  const double total_time = 50.0, observation_interval = 1.0;
  const int substeps = 20; // integration h = observation_interval / substeps
  const std::string method = "strang"; // "strang" or "em"
  const std::uint64_t seed = 2026;
  const std::filesystem::path output = "data/rep_example/observed.csv";
  const std::vector<std::string> state_names = {"M1", "P1", "M2", "P2", "M3", "P3"};

  sim::BrownianNoise noise(Model::n_reactions, seed);
  std::vector<double> path;
  // Explicit coordinate blocks: first/last half steps surround the full block.
  using Blocks = sim::Schedule<sim::HalfBlock<1, 3, 5>, sim::FullBlock<0, 2, 4>, sim::HalfBlock<1, 3, 5>>;
  if (method == "strang") {
    auto step = [](double *x, double h, const double *increments, const double *th) {
      sim::substep_halves<Model, sim::OdeSde<sim::ProjectNonnegative>, Blocks>(x, h, increments, th);
    };
    path = sim::solve_halves<Model>(step, noise, theta.data(), x0,
                                    total_time, observation_interval, substeps);
  } else if (method == "em") {
    path = sim::solve_full<Model>(Model::em_step, noise, theta.data(), x0,
                                  total_time, observation_interval, substeps);
  } else {
    throw std::runtime_error("Choose strang or em");
  }
  example::write_trajectory(output, state_names, path, observation_interval);
  std::cout << "Saved trajectory to " << output << '\n';
}
