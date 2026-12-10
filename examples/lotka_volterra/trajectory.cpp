// Edit the configuration, rebuild, and run example_lv_trajectory (no arguments).
#include "sim/boundary.hpp"
#include "sim/models/lotka_volterra.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"
#include "../support.hpp"

int main() {
  using Model = sim::LotkaVolterra;
  // Configuration: theta, initial state, observation grid and numerical method.
  const std::vector<double> theta = {0.5, 0.0025, 0.3};
  const std::array<double, Model::dim> x0 = {100.0, 100.0};
  const double total_time = 50.0, observation_interval = 1.0;
  const int substeps = 20; // integration h = observation_interval / substeps
  const std::string method = "strang"; // "strang" or "em"
  const std::uint64_t seed = 2026;
  const std::filesystem::path output = "data/lv_example/observed.csv";
  const std::vector<std::string> state_names = {"X1", "X2"};

  sim::BrownianNoise noise(Model::n_reactions, seed);
  std::vector<double> path;
  // Explicit coordinate blocks: first/last half steps surround the full block.
  using Blocks = sim::Schedule<sim::HalfBlock<0>, sim::FullBlock<1>, sim::HalfBlock<0>>;
  if (method == "strang") {
    auto step = [](double *x, double h, const double *increments, const double *th) {
      sim::substep_halves<Model, sim::OdeSde<sim::AbsorbAtZero>, Blocks>(x, h, increments, th);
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
