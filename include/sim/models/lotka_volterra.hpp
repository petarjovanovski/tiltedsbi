#pragma once
#include <algorithm>
#include <cmath>

namespace sim {

struct LotkaVolterra {
  static constexpr int dim = 2;
  static constexpr int n_reactions = 3;

  // CASR coefficients for component i
  static inline void component_params(int i, const double *x,
                                      const double *theta, double &alpha,
                                      double &beta, double &gamma,
                                      double &delta) {
    const double th1 = theta[0], th2 = theta[1], th3 = theta[2];
    const double x1 = std::max(0.0, x[0]);
    const double x2 = std::max(0.0, x[1]);

    if (i == 0) {
      const double th2_x2 = th2 * x2;
      alpha = 0.0;
      beta = th1 - th2_x2;
      gamma = 0.0;
      delta = th1 + th2_x2;
    } else {
      const double th2_x1 = th2 * x1;
      alpha = 0.0;
      beta = th2_x1 - th3;
      gamma = 0.0;
      delta = th2_x1 + th3;
    }
  }

  // Aggregated Brownian increment dB_i from the reaction-level dW[0..R-1]
  static inline double aggregate_dB(int i, const double *x, const double *theta,
                                    const double *dW) {
    const double th1 = theta[0], th2 = theta[1], th3 = theta[2];
    const double x1 = std::max(0.0, x[0]);
    const double x2 = std::max(0.0, x[1]);

    if (i == 0) {
      // dB_0 = (sqrt(th1)*dW0 - sqrt(th2*x2)*dW1) / sqrt(th1 + th2*x2)
      const double a = th1;
      const double b = th2 * x2;
      const double denom = std::sqrt(a + b);
      if (denom < 1e-30)
        return 0.0;
      return (std::sqrt(a) * dW[0] - std::sqrt(b) * dW[1]) / denom;
    } else {
      // dB_1 = (sqrt(th2*x1)*dW1 - sqrt(th3)*dW2) / sqrt(th2*x1 + th3)
      const double a = th2 * x1;
      const double b = th3;
      const double denom = std::sqrt(a + b);
      if (denom < 1e-30)
        return 0.0;
      return (std::sqrt(a) * dW[1] - std::sqrt(b) * dW[2]) / denom;
    }
  }

  static inline void em_step(double *x, double h, const double *dW,
                             const double *theta) {
    const double th1 = theta[0];
    const double th2 = theta[1];
    const double th3 = theta[2];

    const double x1 = std::max(0.0, x[0]);
    const double x2 = std::max(0.0, x[1]);

    const double a1 = th1 * x1;
    const double a2 = th2 * x1 * x2;
    const double a3 = th3 * x2;

    const double s1 = std::sqrt(std::max(0.0, a1));
    const double s2 = std::sqrt(std::max(0.0, a2));
    const double s3 = std::sqrt(std::max(0.0, a3));

    x[0] += (a1 - a2) * h + s1 * dW[0] - s2 * dW[1];
    x[1] += (a2 - a3) * h + s2 * dW[1] - s3 * dW[2];
    x[0] = std::max(x[0], 0.0);
    x[1] = std::max(x[1], 0.0);
  }
};

} // namespace sim
