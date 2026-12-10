// Unit checks for the tilting quantities used by tilted ABC-SMC:
//   * the tilt factors cancel in the full-bank likelihood estimator,
//   * the free energy is -log of the mean tilt factor,
//   * the rho-weighted tolerance statistic and its fallback,
//   * the lookahead ancestor weights a_i ∝ w_i * Zhat_i.
#include "abc/abc_smc.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

bool close(double x, double y, double tol = 1e-12) {
  return std::abs(x - y) <= tol;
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
      const auto tw = abc::compute_tilted_weights(q, tau2);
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
    const auto st = abc::evaluate_squared_distances(q, 1.0, 1e10);
    assert(close(st.likelihood, 0.6, 1e-12)); // three of five accepted
    // rho ~ uniform, so the rho-weighted accepted mean is the plain mean of
    // the accepted squared distances.
    assert(close(st.tilted_accepted_squared_distance,
                 (0.04 + 0.09 + 0.25) / 3.0, 1e-6));
    assert(close(st.mean_accepted_squared_distance, (0.04 + 0.09 + 0.25) / 3.0,
                 1e-12));
    assert(close(st.summary_ess, 5.0, 1e-6));
  }

  // With a sharp guide the rho-weighted statistic tilts toward the closest
  // accepted bank element while the likelihood estimate stays the bank average.
  {
    const std::vector<double> q = {0.04, 0.81, 4.0};
    const auto st = abc::evaluate_squared_distances(q, 1.0, 0.05);
    assert(close(st.likelihood, 2.0 / 3.0, 1e-12));
    assert(st.tilted_accepted_squared_distance <
           st.mean_accepted_squared_distance);
    assert(st.tilted_accepted_squared_distance > 0.04);
  }

  // No accepted bank element: the likelihood estimate is zero, distance2 falls
  // back to the bank mean and the rho-weighted statistic is undefined.
  {
    const auto st = abc::evaluate_squared_distances({2.0, 4.0}, 1.0, 0.5);
    assert(close(st.likelihood, 0.0, 1e-12));
    assert(close(st.mean_accepted_squared_distance, 3.0, 1e-12));
    assert(std::isnan(st.tilted_accepted_squared_distance));
    assert(std::isfinite(st.free_energy));
  }

  // ---------------------------------------------------------------------
  // Deterministic rho-weighted tolerance statistic.
  // ---------------------------------------------------------------------
  {
    const std::vector<double> q = {0.1, 0.4, 5.0};
    const std::vector<double> rho = {0.6, 0.3, 0.1};
    const double expected = (0.6 * 0.1 + 0.3 * 0.4) / (0.6 + 0.3);
    assert(close(abc::weighted_accepted_squared_distance(q, rho, 1.0), expected,
                 1e-12));
    // No accepted bank element -> NaN, so callers can fall back explicitly.
    assert(std::isnan(abc::weighted_accepted_squared_distance(q, rho, 0.01)));
  }

  {
    std::vector<abc::ParticleDiagnostics> stats(3);
    stats[0].mean_accepted_squared_distance = 1.0;
    stats[0].tilted_accepted_squared_distance = 0.30;
    stats[1].mean_accepted_squared_distance = 2.0;
    stats[1].tilted_accepted_squared_distance = 0.10;
    stats[2].mean_accepted_squared_distance = 3.0;
    stats[2].tilted_accepted_squared_distance = 0.20;
    const double d2 = abc::next_threshold(
        stats, abc::ThresholdRule::TiltWeightedAcceptedDistance, 0.5);
    assert(
        close(d2 * d2, 0.20, 1e-12)); // median of the rho-weighted statistics
    // The forward rule uses the plain distance median.
    assert(close(abc::next_threshold(
                     stats, abc::ThresholdRule::MeanAcceptedDistance, 0.5),
                 std::sqrt(2.0), 1e-12));
    // The same interpolated quantile is used for either distance statistic.
    stats.resize(2);
    stats[0].mean_accepted_squared_distance = 1.0;
    stats[1].mean_accepted_squared_distance = 3.0;
    stats[0].tilted_accepted_squared_distance = 0.1;
    stats[1].tilted_accepted_squared_distance = 0.3;
    assert(close(abc::next_threshold(
                     stats, abc::ThresholdRule::MeanAcceptedDistance, 0.5),
                 std::sqrt(2.0)));
    assert(
        close(abc::next_threshold(
                  stats, abc::ThresholdRule::TiltWeightedAcceptedDistance, 0.5),
              std::sqrt(0.2)));
  }

  // ---------------------------------------------------------------------
  // Lookahead ancestor weights: a_i ∝ w_i * exp(-F_i).
  // ---------------------------------------------------------------------
  {
    std::vector<abc::Particle> particles = {{Eigen::VectorXd{{0.1}}, 0.4},
                                            {Eigen::VectorXd{{0.2}}, 0.1},
                                            {Eigen::VectorXd{{0.3}}, 0.3},
                                            {Eigen::VectorXd{{0.4}}, 0.2}};
    const std::vector<double> free_energy = {1.0, 4.0, 2.0, 3.0};
    double relative_ess = 0.0;
    const auto a =
        abc::tilted_ancestor_weights(particles, free_energy, relative_ess);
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
