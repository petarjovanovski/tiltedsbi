// Coupled LV comparison: edit the settings below; run without arguments.
#include "sim/boundary.hpp"
#include "sim/models/lotka_volterra.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

// Inner Strang step in Lamperti space: half drift, noise, half drift.
struct ScalarStrang {
  static double step(double state, double step_size, double increment,
                     double gamma, double delta, double a, double b) {
    return sim::step_ode_sde_ode<sim::AbsorbAtZero>(state, step_size, increment,
                                                    gamma, delta, a, b);
  }
};

int main() {
  using Model = sim::LotkaVolterra;
  using Schedule =
      sim::Schedule<sim::HalfBlock<0>, sim::FullBlock<1>, sim::HalfBlock<0>>;
  const double parameters[] = {0.5, 0.0025, 0.3};
  const std::array<double, 2> initial_state = {100.0, 100.0};
  const double duration = 50.0, reference_step = 0.0002;
  const std::uint64_t seed = 2949826092126892291ULL;
  const auto increments = sim::generate_base_half_increments(
      Model::n_reactions, 500000, reference_step / 2, seed);
  sim::StoredBrownianNoise noise(Model::n_reactions, increments);
  auto splitting_step = [](double *state, double step_size,
                           const double *increments, const double *parameters) {
    sim::substep_halves<Model, ScalarStrang, Schedule>(state, step_size,
                                                       increments, parameters);
  };

  std::filesystem::create_directories("data/lv_example");
  std::ofstream output("data/lv_example/oscillations.csv");
  if (!output)
    throw std::runtime_error("Cannot write oscillation trajectories");
  output << std::setprecision(17) << "method,h,t,prey,predator\n";
  auto save = [&](const char *method, double step, double spacing,
                  const std::vector<double> &trajectory) {
    const auto length = trajectory.size() / 2;
    for (std::size_t time = 0; time < length; ++time)
      output << method << ',' << step << ',' << time * spacing << ','
             << trajectory[time] << ',' << trajectory[length + time] << '\n';
  };
  noise.set_coarsening_factor(1);
  save("reference", reference_step, 0.01,
       sim::solve_full<Model>(Model::em_step, noise, parameters, initial_state,
                              duration, 0.01, 50));
  for (double step_size : {0.01, 0.2, 0.5}) {
    noise.set_coarsening_factor(
        static_cast<int>(std::lround(step_size / reference_step)));
    save("euler", step_size, step_size,
         sim::solve_full<Model>(Model::em_step, noise, parameters,
                                initial_state, duration, step_size, 1));
    noise.reset(); // Reuse exactly the same Brownian path for splitting.
    save("splitting", step_size, step_size,
         sim::solve_halves<Model>(splitting_step, noise, parameters,
                                  initial_state, duration, step_size, 1));
  }
  if (!output)
    throw std::runtime_error("Trajectory write failed");
  std::cout << "Saved data/lv_example/oscillations.csv\n";
}
