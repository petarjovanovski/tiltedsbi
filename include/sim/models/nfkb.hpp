#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace sim {

// Reduced NF-kB circuit (12-state SSA form used in nfkb_stoch.py):
// [Nc, Ic, NIc, Nn, In, NIn, Im, Kn, Ka, Am, A, NIp]
//
// Inferable/default theta layout used here:
// theta[0] = TNFKB
// theta[1] = kc1a
// theta[2] = c5a
// theta[3] = kbA20
// theta[4] = dose (TNF)
struct NFkB {
  static constexpr int dim = 12;
  static constexpr int n_reactions = 25;

  struct Params {
    double rate_scale = 100.0;
    double omega = 600000.0;

    double kv = 3.3;
    double kp = 1.303e-4;
    double ka = 0.003;
    double ki = 0.002;
    double ka1a = 0.5;
    double kd1a = 0.0005;
    double kc1a = 0.037;
    double kc2a = 0.185;
    double kt2a = 0.025;
    double c4a = 0.00019;
    double c5a = 2.2e-5;
    double ki1 = 0.003;
    double ke1 = 6.0e-5;
    double ke2a = 0.012;
    double ki3a = 0.001;
    double ke3a = 0.0005;
    double h = 2.0;
    double k = 0.043;
    double c1a = 1.42e-7;
    double c2a = 0.5;
    double c3a = 0.00048;
    double c1 = 1.42e-7;
    double c2 = 0.5;
    double c3 = 0.00048;
    double c4 = 0.0045;
    double kbA20 = 0.0018;
    double TNFKB = 0.08;
    double TIKK = 0.08;
    double TNF = 1.0;
  };

  static inline Params params_from_theta(const double *theta) {
    Params p;
    p.omega = omega_ref();
    if (theta != nullptr) {
      p.TNFKB = theta[0];
      p.kc1a = theta[1];
      p.c5a = theta[2];
      p.kbA20 = theta[3];
      p.TNF = theta[4];
    }
    return p;
  }

  static inline void set_omega(double omega) {
    omega_ref() = std::max(1e-12, omega);
  }

  static inline double get_omega() { return omega_ref(); }

  // Stoichiometry vectors by reaction.
  static constexpr int Nu[n_reactions][dim] = {
      {-1, -1, +1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, // 1
      {+1, +1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, // 2
      {0, 0, 0, -1, -1, +1, 0, 0, 0, 0, 0, 0}, // 3
      {0, 0, 0, +1, +1, -1, 0, 0, 0, 0, 0, 0}, // 4
      {0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},   // 5
      {0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, +1},  // 6
      {+1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1},  // 7
      {-1, 0, 0, +1, 0, 0, 0, 0, 0, 0, 0, 0},  // 8
      {+1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0},  // 9
      {0, 0, +1, 0, 0, -1, 0, 0, 0, 0, 0, 0},  // 10
      {0, -1, 0, 0, +1, 0, 0, 0, 0, 0, 0, 0},  // 11
      {0, +1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0},  // 12
      {0, 0, 0, 0, 0, 0, +1, 0, 0, 0, 0, 0},   // 13
      {0, +1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},   // 14
      {0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0},   // 15
      {0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},   // 16
      {0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0},   // 17
      {+1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},  // 18
      {0, 0, 0, 0, 0, 0, 0, 0, 0, +1, 0, 0},   // 19
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, +1, 0},   // 20
      {0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0},   // 21
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0},   // 22
      {0, 0, 0, 0, 0, 0, 0, +1, 0, 0, 0, 0},   // 23
      {0, 0, 0, 0, 0, 0, 0, -1, +1, 0, 0, 0},  // 24
      {0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0},   // 25
  };

  static inline void propensities(const double *x, const Params &p, double *a) {
    const double Nc = std::max(0.0, x[0]);
    const double Ic = std::max(0.0, x[1]);
    const double NIc = std::max(0.0, x[2]);
    const double Nn = std::max(0.0, x[3]);
    const double In = std::max(0.0, x[4]);
    const double NIn = std::max(0.0, x[5]);
    const double Im = std::max(0.0, x[6]);
    const double Kn = std::max(0.0, x[7]);
    const double Ka = std::max(0.0, x[8]);
    const double Am = std::max(0.0, x[9]);
    const double A = std::max(0.0, x[10]);
    const double NIp = std::max(0.0, x[11]);

    const double TNFKB_count = p.TNFKB * p.omega;
    (void)TNFKB_count;
    const double TIKK_count = p.TIKK * p.omega;

    const double n_pow = std::pow(Nn, p.h);
    const double K0 = std::pow(p.k * p.omega / p.kv, p.h);
    const double hill = (n_pow + K0 > 0.0) ? (n_pow / (n_pow + K0)) : 0.0;

    a[0] = p.ka1a * Ic * Nc / p.omega;
    a[1] = p.kd1a * NIc;
    a[2] = p.kv * p.ka1a * In * Nn / p.omega;
    a[3] = p.kd1a * NIn;
    a[4] = p.kc1a * Ka * Ic / p.omega;
    a[5] = p.kc2a * Ka * NIc / p.omega;
    a[6] = p.kt2a * NIp;
    a[7] = p.ki1 * Nc;
    a[8] = p.ke1 * p.kv * Nn;
    a[9] = p.ke2a * p.kv * NIn;
    a[10] = p.ki3a * Ic;
    a[11] = p.ke3a * p.kv * In;
    a[12] = (p.c1a * p.omega) * hill;
    a[13] = p.c2a * Im;
    a[14] = p.c3a * Im;
    a[15] = p.c4a * Ic;
    a[16] = p.c4a * In;
    a[17] = p.c5a * NIc;
    a[18] = (p.c1 * p.omega) * hill;
    a[19] = p.c2 * Am;
    a[20] = p.c3 * Am;
    a[21] = p.c4 * A;

    double Ki_count = TIKK_count - Kn - Ka;
    if (Ki_count < 0.0) {
      Ki_count = 0.0;
    }
    const double denom = p.kbA20 * p.omega + A * p.TNF;
    a[22] = (denom > 0.0) ? p.kp * Ki_count * (p.kbA20 * p.omega / denom) : 0.0;
    a[23] = (p.TNF * p.ka) * Kn;
    a[24] = p.ki * Ka;

    for (int j = 0; j < n_reactions; ++j) {
      a[j] = std::max(0.0, a[j]) * p.rate_scale;
    }
  }

  // Stable x0 used by scripts; NIp is set by conservation.
  static inline std::array<double, dim> default_x0_counts(const Params &p) {
    std::array<double, dim> x0 = {
        0.0036 * p.omega, // Nc
        0.0160 * p.omega, // Ic
        0.0719 * p.omega, // NIc
        0.0042 * p.omega, // Nn
        0.0013 * p.omega, // In
        0.0003 * p.omega, // NIn
        0.0000 * p.omega, // Im
        0.0800 * p.omega, // Kn
        0.0000 * p.omega, // Ka
        0.0000 * p.omega, // Am
        0.0014 * p.omega, // A
        0.0,              // NIp (filled below)
    };
    const double tn = p.TNFKB * p.omega;
    // Note: "+ x0[5]" (NIn) is kept deliberately because all published results
    // were generated with it. Exact conservation of total NF-kB
    // (Nc + NIc + Nn + NIn + NIp = TNFKB * omega) would use "- x0[5]"; as
    // written, the initial total is TNFKB * omega + 2 * NIn(0).
    x0[11] = std::max(0.0, tn - x0[0] - x0[2] - x0[3] + x0[5]);
    return x0;
  }

  static inline double reaction_propensity(int j, const double *x,
                                           const Params &p) {
    const auto state = [&](int i) { return std::max(0.0, x[i]); };
    double value = 0.0;
    switch (j) {
    case 0:
      value = p.ka1a * state(1) * state(0) / p.omega;
      break;
    case 1:
      value = p.kd1a * state(2);
      break;
    case 2:
      value = p.kv * p.ka1a * state(4) * state(3) / p.omega;
      break;
    case 3:
      value = p.kd1a * state(5);
      break;
    case 4:
      value = p.kc1a * state(8) * state(1) / p.omega;
      break;
    case 5:
      value = p.kc2a * state(8) * state(2) / p.omega;
      break;
    case 6:
      value = p.kt2a * state(11);
      break;
    case 7:
      value = p.ki1 * state(0);
      break;
    case 8:
      value = p.ke1 * p.kv * state(3);
      break;
    case 9:
      value = p.ke2a * p.kv * state(5);
      break;
    case 10:
      value = p.ki3a * state(1);
      break;
    case 11:
      value = p.ke3a * p.kv * state(4);
      break;
    case 12:
    case 18: {
      const double n_pow = std::pow(state(3), p.h);
      const double k0 = std::pow(p.k * p.omega / p.kv, p.h);
      const double hill = (n_pow + k0 > 0.0) ? n_pow / (n_pow + k0) : 0.0;
      value = ((j == 12) ? p.c1a : p.c1) * p.omega * hill;
      break;
    }
    case 13:
      value = p.c2a * state(6);
      break;
    case 14:
      value = p.c3a * state(6);
      break;
    case 15:
      value = p.c4a * state(1);
      break;
    case 16:
      value = p.c4a * state(4);
      break;
    case 17:
      value = p.c5a * state(2);
      break;
    case 19:
      value = p.c2 * state(9);
      break;
    case 20:
      value = p.c3 * state(9);
      break;
    case 21:
      value = p.c4 * state(10);
      break;
    case 22: {
      const double ki_count =
          std::max(0.0, p.TIKK * p.omega - state(7) - state(8));
      const double kb_count = p.kbA20 * p.omega;
      const double denom = kb_count + state(10) * p.TNF;
      value = (denom > 0.0) ? p.kp * ki_count * kb_count / denom : 0.0;
      break;
    }
    case 23:
      value = p.TNF * p.ka * state(7);
      break;
    case 24:
      value = p.ki * state(8);
      break;
    }
    return std::max(0.0, value) * p.rate_scale;
  }

  static inline void drift_component_params(int i, const double *x,
                                            const Params &p, double &alpha,
                                            double &beta) {
    alpha = 0.0;
    beta = 0.0;

    const auto state = [&](int d) { return std::max(0.0, x[d]); };
    const auto rate = [&](double value) {
      return std::max(0.0, value) * p.rate_scale;
    };
    const auto slope = [&](double value) {
      const double scaled = rate(value);
      return (std::fabs(scaled) < 1e-12) ? 0.0 : scaled;
    };

    switch (i) {
    case 0: // Nc
      alpha = rate(p.kd1a * state(2)) + rate(p.kt2a * state(11)) +
              rate(p.ke1 * p.kv * state(3)) + rate(p.c5a * state(2));
      beta = -slope(p.ka1a * state(1) / p.omega) - slope(p.ki1);
      return;
    case 1: // Ic
      alpha = rate(p.kd1a * state(2)) +
              rate(p.ke3a * p.kv * state(4)) + rate(p.c2a * state(6));
      beta = -slope(p.ka1a * state(0) / p.omega) -
             slope(p.kc1a * state(8) / p.omega) - slope(p.ki3a) -
             slope(p.c4a);
      return;
    case 2: // NIc
      alpha = rate(p.ka1a * state(1) * state(0) / p.omega) +
              rate(p.ke2a * p.kv * state(5));
      beta = -slope(p.kd1a) - slope(p.kc2a * state(8) / p.omega) -
             slope(p.c5a);
      return;
    case 3: // Nn
      alpha = rate(p.kd1a * state(5)) + rate(p.ki1 * state(0));
      beta = -slope(p.kv * p.ka1a * state(4) / p.omega) -
             slope(p.ke1 * p.kv);
      return;
    case 4: // In
      alpha = rate(p.kd1a * state(5)) + rate(p.ki3a * state(1));
      beta = -slope(p.kv * p.ka1a * state(3) / p.omega) -
             slope(p.ke3a * p.kv) - slope(p.c4a);
      return;
    case 5: // NIn
      alpha = rate(p.kv * p.ka1a * state(4) * state(3) / p.omega);
      beta = -slope(p.kd1a) - slope(p.ke2a * p.kv);
      return;
    case 6: // Im
      alpha = reaction_propensity(12, x, p);
      beta = -slope(p.c3a);
      return;
    case 7: { // Kn
      const double ka = state(8);
      const double a20 = state(10);
      const double kb_count = p.kbA20 * p.omega;
      const double denom = kb_count + a20 * p.TNF;
      const double limit = p.TIKK * p.omega - ka;
      const double activation_rate =
          (denom > 0.0) ? rate(p.kp * kb_count / denom) : 0.0;
      beta = -rate(p.TNF * p.ka);
      if (state(7) < limit) {
        alpha = activation_rate * limit;
        beta -= activation_rate;
      }
      return;
    }
    case 8: // Ka
      alpha = rate(p.TNF * p.ka * state(7));
      beta = -slope(p.ki);
      return;
    case 9: // Am
      alpha = reaction_propensity(18, x, p);
      beta = -slope(p.c3);
      return;
    case 10: // A
      alpha = rate(p.c2 * state(9));
      beta = -slope(p.c4);
      return;
    case 11: // NIp
      alpha = rate(p.kc2a * state(8) * state(2) / p.omega);
      beta = -slope(p.kt2a);
      return;
    }
  }

  struct NDNDriftCache {
    Params params;
    double h = 0.0;
    std::array<double, dim> exp_half{};
    std::array<double, dim> phi_half{};
    std::array<double, dim> exp_full{};
    std::array<double, dim> phi_full{};
  };

  static inline void affine_flow_factors(double beta, double h, double &e,
                                         double &phi) {
    if (std::fabs(beta) < 1e-14) {
      e = 1.0;
      phi = h;
      return;
    }
    e = std::exp(beta * h);
    phi = (e - 1.0) / beta;
  }

  static inline NDNDriftCache make_ndn_drift_cache(const double *theta,
                                                    double h) {
    NDNDriftCache cache;
    cache.params = params_from_theta(theta);
    cache.h = h;
    cache.exp_half.fill(1.0);
    cache.phi_half.fill(0.5 * h);
    cache.exp_full.fill(1.0);
    cache.phi_full.fill(h);

    const double zero[dim] = {};
    constexpr int constant_beta_components[6] = {5, 6, 8, 9, 10, 11};
    for (const int i : constant_beta_components) {
      double alpha, beta;
      drift_component_params(i, zero, cache.params, alpha, beta);
      (void)alpha;
      affine_flow_factors(beta, 0.5 * h, cache.exp_half[i],
                          cache.phi_half[i]);
      affine_flow_factors(beta, h, cache.exp_full[i], cache.phi_full[i]);
    }
    return cache;
  }

  // Exact flow of the Kn drift. The activation term is proportional to
  // max(0, TIKK*omega - Kn - Ka), so the drift is piecewise affine in Kn with
  // a kink at Kn = TIKK*omega - Ka; a single affine linearisation is wrong on
  // one side of it.
  static inline double kn_drift_flow(const double *x, const Params &p,
                                     double h) {
    double kn = std::max(0.0, x[7]);
    const double limit = p.TIKK * p.omega - std::max(0.0, x[8]);
    const double decay = std::max(0.0, p.TNF * p.ka) * p.rate_scale;
    if (limit <= 0.0) {
      return kn * std::exp(-decay * h);
    }
    // Above the switching point, first follow pure decay to the active branch.
    if (kn > limit) {
      if (decay == 0.0) return kn;
      const double crossing_time = std::log(kn / limit) / decay;
      if (h <= crossing_time) return kn * std::exp(-decay * h);
      h -= crossing_time;
      kn = limit;
    }
    const double kb_count = p.kbA20 * p.omega;
    const double denom = kb_count + std::max(0.0, x[10]) * p.TNF;
    const double activation = (denom > 0.0)
        ? std::max(0.0, p.kp * kb_count / denom) * p.rate_scale : 0.0;
    const double loss = activation + decay;
    if (loss == 0.0) return kn;
    const double equilibrium = activation * limit / loss;
    return kn + (equilibrium - kn) * (-std::expm1(-loss * h));
  }

  template <int I, bool HalfStep>
  static inline void ndn_drift_update(double *x,
                                      const NDNDriftCache &cache) {
    if constexpr (I == 7) {
      x[I] = kn_drift_flow(x, cache.params,
                          HalfStep ? 0.5 * cache.h : cache.h);
      return;
    }
    double alpha, beta;
    drift_component_params(I, x, cache.params, alpha, beta);

    double e;
    double phi;
    if constexpr (I == 5 || I == 6 || I == 8 || I == 9 || I == 10 ||
                  I == 11) {
      if constexpr (HalfStep) {
        e = cache.exp_half[I];
        phi = cache.phi_half[I];
      } else {
        e = cache.exp_full[I];
        phi = cache.phi_full[I];
      }
    } else {
      const double h = HalfStep ? 0.5 * cache.h : cache.h;
      affine_flow_factors(beta, h, e, phi);
    }
    x[I] = std::max(0.0, e * x[I] + alpha * phi);
  }

  static inline void ndn_drift_operator(double *x,
                                        const NDNDriftCache &cache) {
    ndn_drift_update<0, true>(x, cache);
    ndn_drift_update<1, true>(x, cache);
    ndn_drift_update<2, true>(x, cache);
    ndn_drift_update<3, true>(x, cache);
    ndn_drift_update<4, true>(x, cache);
    ndn_drift_update<5, true>(x, cache);
    ndn_drift_update<6, true>(x, cache);
    ndn_drift_update<7, true>(x, cache);
    ndn_drift_update<8, true>(x, cache);
    ndn_drift_update<9, true>(x, cache);
    ndn_drift_update<10, true>(x, cache);
    ndn_drift_update<11, false>(x, cache);
    ndn_drift_update<10, true>(x, cache);
    ndn_drift_update<9, true>(x, cache);
    ndn_drift_update<8, true>(x, cache);
    ndn_drift_update<7, true>(x, cache);
    ndn_drift_update<6, true>(x, cache);
    ndn_drift_update<5, true>(x, cache);
    ndn_drift_update<4, true>(x, cache);
    ndn_drift_update<3, true>(x, cache);
    ndn_drift_update<2, true>(x, cache);
    ndn_drift_update<1, true>(x, cache);
    ndn_drift_update<0, true>(x, cache);
  }

  static inline void em_step(double *x, double h, const double *dW,
                             const double *theta) {
    const Params p = params_from_theta(theta);
    double a[n_reactions];
    propensities(x, p, a);

    double x_new[dim];
    for (int i = 0; i < dim; ++i) {
      x_new[i] = std::max(0.0, x[i]);
    }

    for (int j = 0; j < n_reactions; ++j) {
      const double incr = a[j] * h + std::sqrt(std::max(0.0, a[j])) * dW[j];
      for (int i = 0; i < dim; ++i) {
        x_new[i] += static_cast<double>(Nu[j][i]) * incr;
      }
    }

    for (int i = 0; i < dim; ++i) {
      x[i] = std::max(0.0, x_new[i]);
    }
  }

private:
  static inline double &omega_ref() {
    static double omega = 600000.0;
    return omega;
  }
};

constexpr int NFkB::Nu[n_reactions][dim];

} // namespace sim
