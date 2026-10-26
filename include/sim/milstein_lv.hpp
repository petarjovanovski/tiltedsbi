#pragma once
#include "utilities.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sim {

inline double trigamma_approx(double x) {
  double s = 0.0;
  while (x < 8.0) {
    s += 1.0 / (x * x);
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  s += inv + 0.5 * inv2 + (inv2 * inv) / 6.0;
  s -= (inv2 * inv2 * inv) / 30.0;
  s += (inv2 * inv2 * inv2 * inv) / 42.0;
  s -= (inv2 * inv2 * inv2 * inv2 * inv) / 30.0;
  return s;
}

template <typename URNG>
inline void iterated_integrals_wiktorsson_step(const double dW[3], double h,
                                               int p, URNG &gen,
                                               double I[3][3]) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      I[i][j] = 0.0;
    }
  }

  I[0][0] = 0.5 * (dW[0] * dW[0] - h);
  I[1][1] = 0.5 * (dW[1] * dW[1] - h);
  I[2][2] = 0.5 * (dW[2] * dW[2] - h);

  if (h <= 0.0) {
    return;
  }

  std::normal_distribution<double> norm(0.0, 1.0);
  const double sqrt_h = std::sqrt(h);
  const double W[3] = {dW[0] / sqrt_h, dW[1] / sqrt_h, dW[2] / sqrt_h};

  std::vector<double> alpha(3 * p);
  std::vector<double> beta(3 * p);
  for (int i = 0; i < 3; ++i) {
    for (int r = 0; r < p; ++r) {
      alpha[i * p + r] = norm(gen);
      beta[i * p + r] = norm(gen);
    }
  }

  const double sqrt2 = std::sqrt(2.0);
  for (int r = 0; r < p; ++r) {
    const double rr = static_cast<double>(r + 1);
    for (int i = 0; i < 3; ++i) {
      beta[i * p + r] = (beta[i * p + r] - sqrt2 * W[i]) / rr;
    }
  }

  double S[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int r = 0; r < p; ++r) {
        s += alpha[i * p + r] * beta[j * p + r];
      }
      S[i][j] = s;
    }
  }

  double Gamma[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  const double scale =
      std::sqrt(2.0 * trigamma_approx(static_cast<double>(p) + 1.0));
  Gamma[1][0] = norm(gen) * scale;
  Gamma[2][0] = norm(gen) * scale;
  Gamma[2][1] = norm(gen) * scale;

  const double norm2 = W[0] * W[0] + W[1] * W[1] + W[2] * W[2];
  const double factor = 1.0 / (1.0 + std::sqrt(1.0 + norm2));

  double WW[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      WW[i][j] = W[i] * W[j];
    }
  }

  double Gs[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Gs[i][j] = Gamma[i][j] - Gamma[j][i];
    }
  }

  double temp[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) {
        s += Gs[i][k] * WW[k][j];
      }
      temp[i][j] = s;
    }
  }

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      S[i][j] += factor * temp[i][j] + Gamma[i][j];
    }
  }

  const double inv2pi = 1.0 / (2.0 * std::acos(-1.0));
  const double A01 = h * (S[0][1] - S[1][0]) * inv2pi;
  const double A02 = h * (S[0][2] - S[2][0]) * inv2pi;
  const double A12 = h * (S[1][2] - S[2][1]) * inv2pi;

  const double prod01 = dW[0] * dW[1];
  const double prod02 = dW[0] * dW[2];
  const double prod12 = dW[1] * dW[2];

  I[0][1] = 0.5 * prod01 + A01;
  I[1][0] = 0.5 * prod01 - A01;
  I[0][2] = 0.5 * prod02 + A02;
  I[2][0] = 0.5 * prod02 - A02;
  I[1][2] = 0.5 * prod12 + A12;
  I[2][1] = 0.5 * prod12 - A12;
}

inline std::vector<double>
solve_lv_milstein_full(const double *theta, const std::array<double, 2> &x0,
                       double total_time, double observational_interval, int A,
                       uint64_t seed, int wiktorsson_p = 30) {
  if (A <= 0) {
    throw std::runtime_error("A must be > 0");
  }
  if (wiktorsson_p <= 0) {
    throw std::runtime_error("wiktorsson_p must be > 0");
  }

  const int n_intervals =
      util::compute_n_intervals(total_time, observational_interval);
  const std::size_t L = static_cast<std::size_t>(n_intervals + 1);
  const double h = observational_interval / static_cast<double>(A);
  const double sqrt_h = std::sqrt(h);

  std::mt19937_64 gen(seed);
  std::normal_distribution<double> norm(0.0, 1.0);

  const double th1 = theta[0];
  const double th2 = theta[1];
  const double th3 = theta[2];
  const double sqrt_t1t2 = std::sqrt(th1 * th2);
  const double sqrt_t2t3 = std::sqrt(th2 * th3);

  double X = x0[0];
  double Y = x0[1];

  std::vector<double> out(2 * L);
  out[0 * L + 0] = X;
  out[1 * L + 0] = Y;

  for (int j = 0; j < n_intervals; ++j) {
    for (int k = 0; k < A; ++k) {
      double dW[3] = {sqrt_h * norm(gen), sqrt_h * norm(gen),
                      sqrt_h * norm(gen)};
      double I[3][3];
      iterated_integrals_wiktorsson_step(dW, h, wiktorsson_p, gen, I);

      const double x = std::max(X, 1e-10);
      const double y = std::max(Y, 1e-10);
      const double lam1 = th1 * x;
      const double lam2 = th2 * x * y;
      const double lam3 = th3 * y;
      const double s1 = std::sqrt(lam1);
      const double s2 = std::sqrt(lam2);
      const double s3 = std::sqrt(lam3);

      const double diff_x = s1 * dW[0] - s2 * dW[1];
      const double diff_y = s2 * dW[1] - s3 * dW[2];

      const double sx = std::sqrt(x);
      const double sy = std::sqrt(y);
      const double sqrt_t1t2_y = sqrt_t1t2 * sy;
      const double sqrt_t2t3_x = sqrt_t2t3 * sx;

      double corr_x = 0.0;
      corr_x += (0.5 * th1) * I[0][0];
      corr_x += (-0.5 * sqrt_t1t2_y) * I[0][1];
      corr_x += (-0.5 * sqrt_t1t2_y) * I[1][0];
      corr_x += (0.5 * th2 * (y - x)) * I[1][1];
      corr_x += (0.5 * sqrt_t2t3_x) * I[2][1];

      double corr_y = 0.0;
      corr_y += (0.5 * sqrt_t1t2_y) * I[0][1];
      corr_y += (0.5 * th2 * (x - y)) * I[1][1];
      corr_y += (-0.5 * sqrt_t2t3_x) * I[1][2];
      corr_y += (-0.5 * sqrt_t2t3_x) * I[2][1];
      corr_y += (0.5 * th3) * I[2][2];

      X = std::max(x + (lam1 - lam2) * h + diff_x + corr_x, 0.0);
      Y = std::max(y + (lam2 - lam3) * h + diff_y + corr_y, 0.0);
    }

    out[0 * L + static_cast<std::size_t>(j + 1)] = X;
    out[1 * L + static_cast<std::size_t>(j + 1)] = Y;
  }

  return out;
}

} // namespace sim
