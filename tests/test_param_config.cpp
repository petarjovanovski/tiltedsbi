#include "abc/summary_io.hpp"
#include "abc/param_config.hpp"
#include "abc/tau_calibration.hpp"
#include <cassert>

int main() {
  abc::ParamConfig config;
  config.parameter_template.resize(4);
  config.parameter_template << 10., 20., 30., 40.;
  config.inferred_indices = {3, 1};
  config.prior = {{1., 3.}, {4., 8.}};
  Eigen::VectorXd inferred(2), full;
  std::mt19937_64 actual(42), expected(42);
  for (int draw = 0; draw < 100; ++draw) {
    config.sample_random(actual, inferred);
    for (int k = 0; k < 2; ++k)
      assert(inferred[k] == config.prior[k].sample(expected));
    config.fill_full(inferred, full);
    assert(full[0] == 10. && full[2] == 30.);
    assert(full[3] == inferred[0] && full[1] == inferred[1]);
    assert(config.in_support(inferred));
    assert(std::abs(config.log_prior(inferred) + std::log(8.)) < 1e-14);
    assert(config.parameter_template[1] == 20.);
  }
  inferred[0] = 4.;
  assert(!config.in_support(inferred));
  assert(config.log_prior(inferred) == -std::numeric_limits<double>::infinity());

  // Cached calibration parameters retain their CSV format after the type change.
  const auto file = std::filesystem::temp_directory_path() / "tiltedsbi_param_config_test.csv";
  const Eigen::VectorXd theta{{1.5, 6.}};
  abc::write_cached_q_csv(file, {{theta, {0.25, 1.}}}, {"a", "b"});
  const auto banks = abc::read_tau_calibration_cache(file, {theta}, 2);
  assert(banks.size() == 1 && banks[0].theta == theta);
  assert(banks[0].q == std::vector<double>({0.25, 1.}));
  const auto rows = abc::read_theta_csv_leading_columns(file, 2);
  assert(rows.size() == 1 && rows[0] == theta);
  std::filesystem::remove(file);
}
