// Frozen pre-Eigen implementation for numerical compatibility tests.
#pragma once
#include "abc/param_config.hpp"
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace baseline {
struct Particle { std::vector<double> inferred_parameters; double weight; };

inline int rm_idx(int row, int col, int R) { return row * R + col; }

// weighted covariance. possibly could be inflated by 1 / (1 - sum_i w_i^2).
inline std::vector<double>
weighted_covariance(const std::vector<Particle> &particles, int R) {
  if (R <= 0) {
    throw std::runtime_error("weighted_covariance: R must be > 0");
  }
  if (particles.empty()) {
    throw std::runtime_error(
        "weighted_covariance: particles must be non-empty");
  }

  // weighted mean
  std::vector<double> mu(R, 0.0);
  for (int k = 0; k < R; ++k) {
    for (std::size_t i = 0; i < particles.size(); ++i) {
      mu[k] += particles[i].weight * particles[i].inferred_parameters[k];
    }
  }

  // weighted cov
  std::vector<double> cov(R * R, 0.0);
  for (std::size_t i = 0; i < particles.size(); ++i) {
    for (int a = 0; a < R; ++a) {
      const double da = particles[i].inferred_parameters[a] - mu[a];
      for (int b = 0; b <= a; ++b) {
        const double db = particles[i].inferred_parameters[b] - mu[b];
        cov[rm_idx(a, b, R)] += particles[i].weight * da * db;
      }
    }
  }

  // symmetrise
  for (int a = 0; a < R; ++a) {
    for (int b = a + 1; b < R; ++b) {
      cov[rm_idx(a, b, R)] = cov[rm_idx(b, a, R)];
    }
  }

  // 2 x cov
  for (double &c : cov) {
    c *= 2.0;
  }

  return cov;
}

// cholesky decomposition. cov is R x R row-major and on return
// it holds L such that cov = L L^T. returns false if not PD.
inline bool cholesky_inplace(std::vector<double> &A, int R) {
  if (R <= 0 || static_cast<int>(A.size()) != R * R) {
    return false;
  }
  for (int i = 0; i < R; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[rm_idx(i, j, R)];
      for (int k = 0; k < j; ++k) {
        s -= A[rm_idx(i, k, R)] * A[rm_idx(j, k, R)];
      }
      if (i == j) {
        if (s <= 0.0) {
          return false;
        }
        A[rm_idx(i, j, R)] = std::sqrt(s);
      } else {
        A[rm_idx(i, j, R)] = s / A[rm_idx(j, j, R)];
      }
    }
    // zero upper triangle
    for (int j = i + 1; j < R; ++j) {
      A[rm_idx(i, j, R)] = 0.0;
    }
  }
  return true;
}

struct MVNKernel {
  std::vector<double> L; // R x R lower-triangular
  int R = 0;
  double log_norm_const = 0.0; // -0.5*R*log(2pi) - sum(log(diag(L)))

  MVNKernel(std::vector<double> L_, int R_) : L(std::move(L_)), R(R_) {
    double s = 0.0;
    for (int i = 0; i < R; ++i) {
      s += std::log(L[rm_idx(i, i, R)]);
    }
    constexpr double PI = 3.14159265358979323846;
    log_norm_const = -0.5 * R * std::log(2.0 * PI) - s;
  }

  static MVNKernel from_particles(const std::vector<Particle> &particles,
                                  int R) {
    auto cov = baseline::weighted_covariance(particles, R);
    auto L = cov;
    if (!cholesky_inplace(L, R)) {
      // Retry with diagonal jitter to handle near-singular covariance.
      constexpr double jitter_levels[] = {1e-12, 1e-10, 1e-8, 1e-6};
      bool ok = false;
      for (double jitter : jitter_levels) {
        L = cov;
        for (int i = 0; i < R; ++i) {
          L[rm_idx(i, i, R)] += jitter;
        }
        if (cholesky_inplace(L, R)) {
          ok = true;
          break;
        }
      }
      if (!ok) {
        throw std::runtime_error("MVNKernel: covariance not positive-definite "
                                 "after jitter retries");
      }
    }
    return MVNKernel(std::move(L), R);
  }

  double log_pdf(const std::vector<double> &x,
                 const std::vector<double> &mean) const {
    if (static_cast<int>(x.size()) != R || static_cast<int>(mean.size()) != R) {
      throw std::runtime_error("MVNKernel::log_pdf: dimension mismatch");
    }
    std::vector<double> y(R);
    for (int i = 0; i < R; ++i) {
      double v = x[i] - mean[i];
      for (int j = 0; j < i; ++j) {
        v -= L[rm_idx(i, j, R)] * y[j];
      }
      y[i] = v / L[rm_idx(i, i, R)];
    }
    double quad = 0.0;
    for (int i = 0; i < R; ++i) {
      quad += y[i] * y[i];
    }
    return log_norm_const - 0.5 * quad;
  }

  // sampling using cholesky
  inline void mvn_sample(std::mt19937_64 &gen, const std::vector<double> &mean,
                         std::vector<double> &out) const {
    if (static_cast<int>(mean.size()) != R) {
      throw std::runtime_error("MVNKernel::mvn_sample: dimension mismatch");
    }
    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> z(R);
    for (int i = 0; i < R; ++i) {
      z[i] = norm(gen);
    }

    out.resize(R);
    for (int i = 0; i < R; ++i) {
      double s = 0.0;
      for (int j = 0; j <= i; ++j) {
        s += L[rm_idx(i, j, R)] * z[j];
      }
      out[i] = mean[i] + s;
    }
  }
};

} // namespace baseline
