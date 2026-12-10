// Edit the configuration below, rebuild, and run example_hh_trajectory.
#include "sim/hh_solver.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

int main() {
  using HH = sim::HodgkinHuxley;
  // Editable model parameters, initial condition, and integration settings.
  HH::Params model;
  model.gNa = 50.0;
  model.gK = 5.0;
  model.gL = 0.3;
  model.Nm = model.Nh = model.Nn = 200.0;
  const std::array<double, 4> x0 = {-65.0, 0.05, 0.6, 0.32};
  const std::array<double, 3> theta = {model.gNa, model.gK, model.gL};
  const double total_time = 50.0;
  const double step = 0.01;
  const std::uint64_t seed = 2026;
  const std::filesystem::path output = "data/hh_example/observed.csv";
  const std::string method = "strang"; // "strang" or "em"
  if (method != "strang" && method != "em")
    throw std::runtime_error("Choose strang or em");

  // The model is stateless: its solver takes theta and the noise settings.
  HH::set_noise_levels(model.Nm, model.Nh, model.Nn);
  const auto solve = method == "strang" ? sim::simulate_hh_ls_path
                                         : sim::simulate_hh_em_path;
  const auto path = solve(theta.data(), x0, total_time, step, seed);

  if (!output.parent_path().empty())
    std::filesystem::create_directories(output.parent_path());
  std::ofstream csv(output);
  if (!csv) throw std::runtime_error("Cannot write " + output.string());
  csv << std::setprecision(17) << "t,V,m,h,n\n";
  const auto length = path.times.size();
  for (std::size_t i = 0; i < length; ++i) {
    csv << path.times[i];
    for (int d = 0; d < HH::dim; ++d) csv << ',' << path.trajectory[d * length + i];
    csv << '\n';
  }
  std::cout << "Saved " << length << " points to " << output << " (" << method << ")\n";
}
