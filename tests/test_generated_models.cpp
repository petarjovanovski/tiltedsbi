// This translation unit intentionally has no SymbolicC++ include or dependency.
#include "GeneratedHH.hpp"
#include "GeneratedLV.hpp"
#include "GeneratedNFkB.hpp"
#include "GeneratedRepressilator.hpp"
#include "sim/models/hodgkin_huxley.hpp"
#include "sim/models/lotka_volterra.hpp"
#include "sim/models/nfkb.hpp"
#include "sim/models/repressilator.hpp"
#include "sim/noise.hpp"
#include "sim/solvers.hpp"
#include "sim/splitting.hpp"
#include <cassert>
#include <iostream>
#include <random>

bool close(double x, double y) {
  return std::abs(x - y) < 1e-9 * (1. + std::abs(y));
}
template <class Generated, class Original>
void check_coefficients(double *state, const double *parameters) {
  for (int i = 0; i < Original::dim; ++i) {
    double a, b, c, d, aa, bb, cc, dd;
    Generated::component_params(i, state, parameters, a, b, c, d);
    Original::component_params(i, state, parameters, aa, bb, cc, dd);
    assert(close(a, aa) && close(b, bb) && close(c, cc) && close(d, dd));
  }
}
int main() {
  double lv_parameters[] = {.5, .0025, .3},
         rep_parameters[] = {1., 1000., 20., 2., 5., 1.};
  double nf_parameters[] = {.08, .074, 2.2e-5, .0018, 1.},
         hh_parameters[] = {50., 5., .3};
  sim::NFkB::set_omega(10000.);
  sim::HodgkinHuxley::set_noise_levels(200., 200., 200.);
  std::mt19937_64 random(42);
  std::uniform_real_distribution<double> uniform(.01, 1.);
  for (int sample = 0; sample < 100; ++sample) {
    lv_parameters[0] = 0.1 + uniform(random);
    lv_parameters[1] = 0.0005 + 0.009 * uniform(random);
    lv_parameters[2] = 0.1 + uniform(random);
    rep_parameters[1] = 500. + 1500. * uniform(random);
    rep_parameters[3] = 1. + 3. * uniform(random);
    rep_parameters[4] = 0.5 + 10. * uniform(random);
    nf_parameters[1] = 0.01 + 0.2 * uniform(random);
    nf_parameters[2] = 1e-5 + 2e-4 * uniform(random);
    nf_parameters[3] = 0.0005 + 0.004 * uniform(random);
    nf_parameters[4] = 0.3 + 1.5 * uniform(random);
    hh_parameters[0] = 10. + 100. * uniform(random);
    hh_parameters[1] = 1. + 15. * uniform(random);
    double lv_state[] = {100. * uniform(random), 100. * uniform(random)};
    double rep_state[6];
    for (auto &value : rep_state)
      value = 100. * uniform(random);
    double hh_state[] = {-90. + 140. * uniform(random), uniform(random),
                         uniform(random), uniform(random)};
    check_coefficients<GeneratedLV, sim::LotkaVolterra>(lv_state,
                                                        lv_parameters);
    check_coefficients<GeneratedRepressilator, sim::Repressilator>(
        rep_state, rep_parameters);
    check_coefficients<GeneratedHH, sim::HodgkinHuxley>(hh_state,
                                                        hh_parameters);
    double state[12];
    for (auto &value : state)
      value = 1000. * uniform(random);
    // Alternate both sides of the IKK clipping threshold.
    state[7] = sample % 2 ? 1000. : 1.;
    state[8] = sample % 2 ? 1000. : 1.;
    const auto p = sim::NFkB::params_from_theta(nf_parameters);
    double rates[25], generated_rates[25];
    sim::NFkB::propensities(state, p, rates);
    GeneratedNFkB::propensities(state, nf_parameters, generated_rates);
    for (int j = 0; j < 25; ++j)
      assert(close(generated_rates[j], rates[j]));
    for (int i = 0; i < 12; ++i) {
      if (i == 7)
        continue;
      double a, b, c, d;
      GeneratedNFkB::component_params(i, state, nf_parameters, a, b, c, d);
      double drift = 0., variance = 0.;
      for (int j = 0; j < 25; ++j) {
        drift += sim::NFkB::Nu[j][i] * rates[j];
        variance += sim::NFkB::Nu[j][i] * sim::NFkB::Nu[j][i] * rates[j];
      }
      assert(close(a + b * state[i], drift));
      assert(close(c + d * state[i], variance));
      double expected_a, expected_b;
      sim::NFkB::drift_component_params(i, state, p, expected_a, expected_b);
      assert(close(a, expected_a) && close(b, expected_b));
    }
  }
  bool caught = false;
  double a, b, c, d;
  double state[12] = {};
  try {
    GeneratedNFkB::component_params(7, state, nf_parameters, a, b, c, d);
  } catch (const std::runtime_error &) {
    caught = true;
  }
  assert(caught);
  lv_parameters[0] = .5;
  lv_parameters[1] = .0025;
  lv_parameters[2] = .3;
  for (double voltage : {-100., -55., -40., 60.}) {
    double gates[] = {voltage, 0., 1., .5};
    check_coefficients<GeneratedHH, sim::HodgkinHuxley>(gates, hh_parameters);
  }
  // Shared predation reaction: generated aggregation must keep the negative
  // cross-covariance.
  const double lv_state[] = {100., 80.};
  double variance1 = 0, variance2 = 0, covariance = 0;
  for (int j = 0; j < 3; ++j) {
    double increment[3] = {};
    increment[j] = 1.;
    const double first =
        GeneratedLV::aggregate_dB(0, lv_state, lv_parameters, increment);
    const double second =
        GeneratedLV::aggregate_dB(1, lv_state, lv_parameters, increment);
    variance1 += first * first;
    variance2 += second * second;
    covariance += first * second;
  }
  assert(close(variance1, 1.) && close(variance2, 1.));
  assert(close(covariance, -20. / std::sqrt(70. * 44.)));
  // Generated CLE model plugs into the existing solver without symbolic values.
  sim::BrownianNoise old_noise(3, 42), new_noise(3, 42);
  const auto old_path = sim::solve_full<sim::LotkaVolterra>(
      sim::LotkaVolterra::em_step, old_noise, lv_parameters, {100., 80.}, .2,
      .1, 10);
  const auto new_path = sim::solve_full<GeneratedLV>(
      GeneratedLV::em_step, new_noise, lv_parameters, {100., 80.}, .2, .1, 10);
  assert(old_path.size() == new_path.size());
  for (std::size_t i = 0; i < old_path.size(); ++i)
    assert(close(old_path[i], new_path[i]));
  // The generated model also supplies exactly the interface used by Lamperti
  // splitting.
  using Schedule =
      sim::Schedule<sim::HalfBlock<0>, sim::FullBlock<1>, sim::HalfBlock<0>>;
  auto generated_step = [](double *state, double step, const double *increments,
                           const double *parameters) {
    sim::substep_halves<GeneratedLV, sim::OdeSde<sim::AbsorbAtZero>, Schedule>(
        state, step, increments, parameters);
  };
  auto original_step = [](double *state, double step, const double *increments,
                          const double *parameters) {
    sim::substep_halves<sim::LotkaVolterra, sim::OdeSde<sim::AbsorbAtZero>,
                        Schedule>(state, step, increments, parameters);
  };
  sim::BrownianNoise generated_noise(3, 123), original_noise(3, 123);
  const auto generated_split = sim::solve_halves<GeneratedLV>(
      generated_step, generated_noise, lv_parameters, {100., 80.}, .2, .1, 10);
  const auto original_split = sim::solve_halves<sim::LotkaVolterra>(
      original_step, original_noise, lv_parameters, {100., 80.}, .2, .1, 10);
  for (std::size_t i = 0; i < generated_split.size(); ++i)
    assert(close(generated_split[i], original_split[i]));
  std::cout << "Generated coefficient checks: LV 2/2; repressilator 6/6; NF-kB "
               "11/12 (Kn separate); HH 3 gates + voltage ODE.\n";
}
