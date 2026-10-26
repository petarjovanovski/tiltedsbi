#pragma once
#include <algorithm>
#include <cmath>

namespace sim {

struct Repressilator {
  static constexpr int dim = 6;          // [M1, P1, M2, P2, M3, P3]
  static constexpr int n_reactions = 12; // 4 per gene

  // theta = [alpha0, alpha, K, n, beta, gamma]
  static inline double hill(double p_repressor, const double *theta) {
    const double alpha0 = theta[0];
    const double alpha = theta[1];
    const double K = std::max(theta[2], 1e-12);
    const double n_h = std::max(theta[3], 1e-12);
    const double ratio = std::max(0.0, p_repressor) / K;
    const double h = std::pow(ratio, n_h);
    return alpha0 + alpha / (1.0 + h);
  }

  static inline int protein_index_for_mrna(int mrna_comp) {
    // MATLAB/BCRN convention:
    // M1 <- P3, M2 <- P1, M3 <- P2
    if (mrna_comp == 0)
      return 5;
    if (mrna_comp == 2)
      return 1;
    return 3;
  }

  static inline void component_params(int i, const double *x,
                                      const double *theta, double &alpha,
                                      double &beta, double &gamma,
                                      double &delta) {
    const double beta_rate = theta[4];
    const double gamma_rate = theta[5];

    if ((i % 2) == 0) {
      const int p_idx = protein_index_for_mrna(i);
      const double phi = hill(x[p_idx], theta);
      alpha = phi;
      beta = -gamma_rate;
      gamma = phi;
      delta = gamma_rate;
      return;
    }

    const int m_idx = i - 1;
    const double m = std::max(0.0, x[m_idx]);
    alpha = beta_rate * m;
    beta = -beta_rate;
    gamma = beta_rate * m;
    delta = beta_rate;
  }

  static inline int gene_id_from_component(int i) {
    if (i <= 1)
      return 0;
    if (i <= 3)
      return 1;
    return 2;
  }

  static inline double aggregate_dB(int i, const double *x, const double *theta,
                                    const double *dW) {
    const int gid = gene_id_from_component(i);
    const int r_tx = 4 * gid + 0;
    const int r_tl = 4 * gid + 1;
    const int r_pd = 4 * gid + 2;
    const int r_md = 4 * gid + 3;
    const double beta_rate = theta[4];
    const double gamma_rate = theta[5];

    if ((i % 2) == 0) {
      const int p_idx = protein_index_for_mrna(i);
      const double m = std::max(0.0, x[i]);
      const double phi = hill(x[p_idx], theta);
      const double a_tx = phi;
      const double a_md = gamma_rate * m;
      const double denom = std::sqrt(std::max(0.0, a_tx + a_md));
      if (denom < 1e-30) {
        return 0.0;
      }
      return (std::sqrt(a_tx) * dW[r_tx] - std::sqrt(a_md) * dW[r_md]) / denom;
    }

    const int m_idx = i - 1;
    const double m = std::max(0.0, x[m_idx]);
    const double p = std::max(0.0, x[i]);
    const double a_tl = beta_rate * m;
    const double a_pd = beta_rate * p;
    const double denom = std::sqrt(std::max(0.0, a_tl + a_pd));
    if (denom < 1e-30) {
      return 0.0;
    }
    return (std::sqrt(a_tl) * dW[r_tl] - std::sqrt(a_pd) * dW[r_pd]) / denom;
  }

  static inline void em_step(double *x, double h, const double *dW,
                             const double *theta) {
    const double beta_rate = theta[4];
    const double gamma_rate = theta[5];

    const double m1 = std::max(0.0, x[0]), p1 = std::max(0.0, x[1]);
    const double m2 = std::max(0.0, x[2]), p2 = std::max(0.0, x[3]);
    const double m3 = std::max(0.0, x[4]), p3 = std::max(0.0, x[5]);

    const double phi1 = hill(p3, theta);
    const double phi2 = hill(p1, theta);
    const double phi3 = hill(p2, theta);

    const double a1 = phi1, a2 = beta_rate * m1, a3 = beta_rate * p1,
                 a4 = gamma_rate * m1;
    const double a5 = phi2, a6 = beta_rate * m2, a7 = beta_rate * p2,
                 a8 = gamma_rate * m2;
    const double a9 = phi3, a10 = beta_rate * m3, a11 = beta_rate * p3,
                 a12 = gamma_rate * m3;

    x[0] = m1 + (a1 - a4) * h + std::sqrt(std::max(0.0, a1)) * dW[0] -
           std::sqrt(std::max(0.0, a4)) * dW[3];
    x[1] = p1 + (a2 - a3) * h + std::sqrt(std::max(0.0, a2)) * dW[1] -
           std::sqrt(std::max(0.0, a3)) * dW[2];

    x[2] = m2 + (a5 - a8) * h + std::sqrt(std::max(0.0, a5)) * dW[4] -
           std::sqrt(std::max(0.0, a8)) * dW[7];
    x[3] = p2 + (a6 - a7) * h + std::sqrt(std::max(0.0, a6)) * dW[5] -
           std::sqrt(std::max(0.0, a7)) * dW[6];

    x[4] = m3 + (a9 - a12) * h + std::sqrt(std::max(0.0, a9)) * dW[8] -
           std::sqrt(std::max(0.0, a12)) * dW[11];
    x[5] = p3 + (a10 - a11) * h + std::sqrt(std::max(0.0, a10)) * dW[9] -
           std::sqrt(std::max(0.0, a11)) * dW[10];

    for (int d = 0; d < dim; ++d) {
      x[d] = std::max(0.0, x[d]);
    }
  }
};

} // namespace sim
