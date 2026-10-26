// Unit checks for the tilting quantities used by tilted ABC-SMC:
//   * the tilt factors cancel in the full-bank likelihood estimator,
//   * the free energy is -log of the mean tilt factor,
//   * the rho-weighted tolerance statistic and its fallback,
//   * the lookahead ancestor weights a_i ∝ w_i * Zhat_i.
#include "abc/bank_abc_smc.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

bool close(double x, double y, double tol = 1e-12) {
  return std::abs(x - y) <= tol;
}

// One-dimensional summary bank with z_obs = 0, so q_j = z_j^2.
abc::Matrix bank_from_q(const std::vector<double> &q) {
  abc::Matrix z(q.size(), 1);
  for (std::size_t i = 0; i < q.size(); ++i) {
    z(i, 0) = std::sqrt(q[i]);
  }
  return z;
}

abc::CalibrationData unit_calibration() {
  abc::CalibrationData cal;
  cal.z_obs = {0.0};
  cal.summary_dim = 1;
  return cal;
}

} // namespace

int main() {
  // ---------------------------------------------------------------------
  // eq. (full-bank-estimator): Zhat * sum_j rho_j I_j / G_j = (1/P) sum_j I_j
  // with G_j = exp(-q_j / (2 tau^2)), whatever tau is.
  // ---------------------------------------------------------------------
  {
    const std::vector<double> q = {0.05, 0.3, 0.7, 1.4, 2.2, 6.0, 8.0, 12.0};
    const double h2 = 1.0; // three accepted
    const double Lhat = 3.0 / double(q.size());
    for (double tau2 : {0.05, 0.4, 3.0, 1e4}) {
      const auto tw = abc::make_tilted_bank_weights(q, tau2);
      const double Zhat = std::exp(tw.logZ);
      double sum = 0.0;
      double mean_g = 0.0;
      for (std::size_t j = 0; j < q.size(); ++j) {
        const double G = std::exp(-q[j] / (2.0 * tau2));
        mean_g += G / double(q.size());
        if (q[j] < h2) {
          sum += tw.rho[j] / G;
        }
      }
      assert(close(Zhat * sum, Lhat, 1e-10));
      assert(close(tw.logZ, std::log(mean_g), 1e-10)); // free energy = -logZ
    }
  }

  // ---------------------------------------------------------------------
  // Forward rejection evaluator: full-bank likelihood and tilting statistics.
  // ---------------------------------------------------------------------
  {
    const std::vector<double> q = {0.04, 0.09, 0.25, 4.0, 9.0};
    const auto cal = unit_calibration();
    const auto z = bank_from_q(q);
    const auto st = abc::bank_forward_rejection(z, cal, 1.0, 1e10);
    assert(close(st.rb_score, 0.6, 1e-12)); // three of five accepted
    // rho ~ uniform, so the rho-weighted accepted mean is the plain mean of
    // the accepted squared distances.
    assert(close(st.rho_accepted_distance2, (0.04 + 0.09 + 0.25) / 3.0, 1e-6));
    assert(close(st.distance2, (0.04 + 0.09 + 0.25) / 3.0, 1e-12));
    assert(close(st.ess, 5.0, 1e-6));
  }

  // With a sharp guide the rho-weighted statistic tilts toward the closest
  // accepted bank element while the likelihood estimate stays the bank average.
  {
    const std::vector<double> q = {0.04, 0.81, 4.0};
    const auto cal = unit_calibration();
    const auto z = bank_from_q(q);
    const auto st = abc::bank_forward_rejection(z, cal, 1.0, 0.05);
    assert(close(st.rb_score, 2.0 / 3.0, 1e-12));
    assert(st.rho_accepted_distance2 < st.distance2);
    assert(st.rho_accepted_distance2 > 0.04);
  }

  // No accepted bank element: the likelihood estimate is zero, distance2 falls
  // back to the bank mean and the rho-weighted statistic is undefined.
  {
    const auto st = abc::bank_forward_rejection(bank_from_q({2.0, 4.0}),
                                                unit_calibration(), 1.0, 0.5);
    assert(close(st.rb_score, 0.0, 1e-12));
    assert(close(st.distance2, 3.0, 1e-12));
    assert(std::isnan(st.rho_accepted_distance2));
    assert(std::isfinite(st.free_energy));
  }

  // ---------------------------------------------------------------------
  // Deterministic rho-weighted tolerance statistic.
  // ---------------------------------------------------------------------
  {
    const std::vector<double> q = {0.1, 0.4, 5.0};
    const std::vector<double> rho = {0.6, 0.3, 0.1};
    const double expected = (0.6 * 0.1 + 0.3 * 0.4) / (0.6 + 0.3);
    assert(close(abc::rho_weighted_accepted_distance2(q, rho, 1.0), expected,
                 1e-12));
    // No accepted bank element -> NaN, so callers can fall back explicitly.
    assert(std::isnan(abc::rho_weighted_accepted_distance2(q, rho, 0.01)));
  }

  {
    std::vector<abc::BankParticleStats> stats(3);
    stats[0].distance2 = 1.0;
    stats[0].rho_accepted_distance2 = 0.30;
    stats[1].distance2 = 2.0;
    stats[1].rho_accepted_distance2 = 0.10;
    stats[2].distance2 = 3.0;
    stats[2].rho_accepted_distance2 = 0.20;
    const double d2 = abc::threshold_distance2(
        stats, abc::BankThresholdRule::RhoWeightedAcceptedMean);
    assert(close(d2, 0.20, 1e-12)); // median of the rho-weighted statistics
    // The forward rule uses the plain distance median.
    assert(close(abc::threshold_distance2(
                     stats, abc::BankThresholdRule::DistanceMedian),
                 2.0, 1e-12));
    // Missing rho statistic falls back to that particle's distance2.
    stats[2].rho_accepted_distance2 = abc::nan();
    const double fallback = abc::threshold_distance2(
        stats, abc::BankThresholdRule::RhoWeightedAcceptedMean);
    assert(close(fallback, 0.30, 1e-12)); // median of {0.30, 0.10, 3.0}
  }

  // ---------------------------------------------------------------------
  // Lookahead ancestor weights: a_i ∝ w_i * exp(-F_i).
  // ---------------------------------------------------------------------
  {
    std::vector<abc::Particle> particles = {
        {{0.1}, 0.4}, {{0.2}, 0.1}, {{0.3}, 0.3}, {{0.4}, 0.2}};
    const std::vector<double> free_energy = {1.0, 4.0, 2.0, 3.0};
    double relative_ess = 0.0;
    const auto a = abc::lookahead_ancestor_weights(particles, free_energy,
                                                   relative_ess);
    double norm = 0.0;
    for (std::size_t i = 0; i < particles.size(); ++i) {
      norm += particles[i].weight * std::exp(-free_energy[i]);
    }
    double first = 0.0, second = 0.0;
    for (std::size_t i = 0; i < particles.size(); ++i) {
      const double expected =
          particles[i].weight * std::exp(-free_energy[i]) / norm;
      assert(close(a[i], expected, 1e-12));
      const double g = std::exp(-(free_energy[i] - 1.0));
      first += particles[i].weight * g;
      second += particles[i].weight * g * g;
    }
    assert(close(relative_ess, first * first / second, 1e-12));
  }

  std::printf("test_tilting_mechanism: all checks passed\n");
  return 0;
}
