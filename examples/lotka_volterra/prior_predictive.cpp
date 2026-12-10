// Edit the prior and simulation settings here; run without arguments.
#include "abc/param_config.hpp"
#include "sim/boundary.hpp"
#include "sim/models/lotka_volterra.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>

int main() {
  using Model = sim::LotkaVolterra;
  using ScalarStepper = sim::OdeSde<sim::AbsorbAtZero>;
  using Blocks =
      sim::Schedule<sim::HalfBlock<0>, sim::FullBlock<1>, sim::HalfBlock<0>>;
  const std::uint64_t number_of_samples = 1000, seed = 123;
  const double total_time = 50.0, observation_interval = 1.0;
  const int steps_per_interval = 20;
  const std::array<double, 2> initial_state = {100.0, 100.0};
  const std::filesystem::path output = "data/lv_example/training";
  abc::ParamConfig prior;
  prior.parameter_template.resize(3);
  prior.parameter_template << 0.5, 0.0025, 0.3;
  prior.inferred_indices = {0, 1, 2};
  prior.prior = {{0.2, 0.8}, {0.001, 0.005}, {0.1, 0.5}};

  std::filesystem::create_directories(output);
  std::ofstream trajectories(output / "trajectories.bin", std::ios::binary);
  std::ofstream parameters(output / "parameters.bin", std::ios::binary);
  if (!trajectories || !parameters)
    throw std::runtime_error("Cannot write training data");
  // Binary format consumed by the Python trainer: uint64 dimensions, then
  // float32 values.
  const std::uint64_t time_points =
      util::compute_n_intervals(total_time, observation_interval) + 1;
  const std::uint64_t trajectory_shape[] = {number_of_samples, 2, time_points};
  const std::uint64_t parameter_shape[] = {number_of_samples, 3};
  trajectories.write(reinterpret_cast<const char *>(trajectory_shape),
                     sizeof(trajectory_shape));
  parameters.write(reinterpret_cast<const char *>(parameter_shape),
                   sizeof(parameter_shape));
  std::mt19937_64 generator(seed);
  Eigen::VectorXd inferred_parameters(3), full_parameters;
  for (std::uint64_t sample = 0; sample < number_of_samples; ++sample) {
    prior.sample_random(generator, inferred_parameters);
    prior.fill_full(inferred_parameters, full_parameters);
    sim::BrownianNoise noise(Model::n_reactions, generator());
    auto step = [](double *state, double step_size, const double *increments,
                   const double *parameters) {
      sim::substep_halves<Model, ScalarStepper, Blocks>(state, step_size,
                                                        increments, parameters);
    };
    const auto trajectory = sim::solve_halves<Model>(
        step, noise, full_parameters.data(), initial_state, total_time,
        observation_interval, steps_per_interval);
    const std::vector<float> values(trajectory.begin(), trajectory.end());
    trajectories.write(reinterpret_cast<const char *>(values.data()),
                       values.size() * sizeof(float));
    for (double parameter : inferred_parameters) {
      const float value = static_cast<float>(parameter);
      parameters.write(reinterpret_cast<const char *>(&value), sizeof(value));
    }
  }
  if (!trajectories || !parameters)
    throw std::runtime_error("Training-data write failed");
  std::cout << "Saved " << number_of_samples
            << " prior-predictive trajectories to " << output << '\n';
}
