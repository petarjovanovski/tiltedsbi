#pragma once
#include "sim/boundary.hpp"
#include "sim/casr_steppers.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sim {

struct HodgkinHuxley {
  static constexpr int dim = 4;         // [V, m, h, n]
  static constexpr int n_reactions = 3; // [dW_m, dW_h, dW_n]

  struct Params {
    double C = 1.0;
    double gNa = 120.0;
    double gK = 36.0;
    double gL = 0.3;
    double VNa = 50.0;
    double VK = -77.0;
    double VL = -54.4;
    double I_app = 10.0;
    double Nm = 2000.0;
    double Nh = 2000.0;
    double Nn = 2000.0;
  };

  static inline double &noise_Nm_ref() {
    static thread_local double v = 2000.0;
    return v;
  }
  static inline double &noise_Nh_ref() {
    static thread_local double v = 2000.0;
    return v;
  }
  static inline double &noise_Nn_ref() {
    static thread_local double v = 2000.0;
    return v;
  }

  static inline void set_noise_levels(double Nm, double Nh, double Nn) {
    if (!(Nm > 0.0) || !(Nh > 0.0) || !(Nn > 0.0)) {
      throw std::runtime_error("HH noise levels Nm, Nh, Nn must be > 0");
    }
    noise_Nm_ref() = Nm;
    noise_Nh_ref() = Nh;
    noise_Nn_ref() = Nn;
  }

  // Optional theta override:
  // theta[0] = gNa, theta[1] = gK, theta[2] = gL.
  // I_app stays fixed in Params unless you wire a custom override.
  // If theta is nullptr, defaults are used.
  static inline Params params_from_theta(const double *theta) {
    Params p;
    p.Nm = noise_Nm_ref();
    p.Nh = noise_Nh_ref();
    p.Nn = noise_Nn_ref();
    if (theta != nullptr) {
      p.gNa = theta[0];
      p.gK = theta[1];
      p.gL = theta[2];
    }
    return p;
  }

  static inline double alpha_m(double V) {
    const double u = V + 40.0;
    if (std::fabs(u) <= 1e-7) {
      return 1.0;
    }
    return 0.1 * u / (1.0 - std::exp(-u / 10.0));
  }

  static inline double beta_m(double V) {
    return 4.0 * std::exp(-(V + 65.0) / 18.0);
  }

  static inline double alpha_h(double V) {
    return 0.07 * std::exp(-(V + 65.0) / 20.0);
  }

  static inline double beta_h(double V) {
    return 1.0 / (1.0 + std::exp(-(V + 35.0) / 10.0));
  }

  static inline double alpha_n(double V) {
    const double u = V + 55.0;
    if (std::fabs(u) <= 1e-7) {
      return 0.1;
    }
    return 0.01 * u / (1.0 - std::exp(-u / 10.0));
  }

  static inline double beta_n(double V) {
    return 0.125 * std::exp(-(V + 65.0) / 80.0);
  }

  // conditional voltage ODE
  static inline double solve_voltage_exact(double V0, double m, double h,
                                           double n, double dt,
                                           const Params &p) {
    const double g_na = p.gNa * m * m * m * h;
    const double g_k = p.gK * n * n * n * n;
    const double g_tot = g_na + g_k + p.gL;
    const double b = g_tot / p.C;
    const double a = (p.I_app + g_na * p.VNa + g_k * p.VK + p.gL * p.VL) / p.C;

    if (b < 1e-12) {
      return V0 + a * dt;
    }
    const double V_inf = a / b;
    return V_inf + (V0 - V_inf) * std::exp(-b * dt);
  }

  static inline double reflect01(double x) {
    x = std::fmod(x, 2.0);
    if (x < 0.0)
      x += 2.0;
    return (x <= 1.0) ? x : (2.0 - x);
  }

  // euler-maruyama on gating sde
  static inline double gate_em_step(double x, double alpha, double beta,
                                    double N, double dt, double dW) {
    const double drift = alpha * (1.0 - x) - beta * x;
    const double var = std::max(0.0, (alpha * (1.0 - x) + beta * x) / N);
    const double x_new = x + drift * dt + std::sqrt(var) * dW;
    return reflect01(x_new);
  }

  // Milstein on gating sde:
  // dx = [alpha(1-x)-beta x]dt + sqrt((alpha(1-x)+beta x)/N) dW
  // b(x)b'(x) = (beta-alpha)/(2N), so correction is
  // 0.5*b*b'*(dW^2-dt) = (beta-alpha)/(4N)*(dW^2-dt).
  static inline double gate_milstein_step(double x, double alpha, double beta,
                                          double N, double dt, double dW) {
    const double drift = alpha * (1.0 - x) - beta * x;
    const double diff = beta - alpha;
    const double linear = alpha + diff * x;
    const double sigma = std::sqrt(std::max(0.0, linear / N));
    const double corr = (diff / (4.0 * N)) * (dW * dW - dt);
    const double x_new = x + drift * dt + sigma * dW + corr;
    return reflect01(x_new);
  }

  // CASR-Strang gate update for:
  // dx = [alpha(1-x)-beta x]dt + sqrt((alpha(1-x)+beta x)/N) dW
  static inline double gate_casr_strang_step(double x, double alpha,
                                             double beta, double N, double dt,
                                             double dW) {
    const double diff = beta - alpha;

    // Map to CASR form:
    // drift = a0 + b0 x, a0 = alpha, b0 = -(alpha + beta)
    // diffusion^2 = g0 + d0 x, g0 = alpha/N, d0 = (beta-alpha)/N
    const double casr_alpha = alpha;
    const double casr_beta = -(alpha + beta);
    const double casr_gamma = alpha / N;
    const double casr_delta = diff / N;

    double a = 0.0;
    double b = 0.0;
    casr_to_lamperti(casr_alpha, casr_beta, casr_gamma, casr_delta, a, b);
    return step_ode_sde_ode<Reflect01Fast>(x, dt, dW, casr_gamma, casr_delta, a,
                                           b);
  }

  // CASR-Lie-Trotter (ODE->SDE) gate update for:
  // dx = [alpha(1-x)-beta x]dt + sqrt((alpha(1-x)+beta x)/N) dW
  static inline double gate_casr_lt_odesde_step(double x, double alpha,
                                                 double beta, double N,
                                                 double dt, double dW) {
    const double diff = beta - alpha;
    const double casr_alpha = alpha;
    const double casr_beta = -(alpha + beta);
    const double casr_gamma = alpha / N;
    const double casr_delta = diff / N;

    double a = 0.0;
    double b = 0.0;
    casr_to_lamperti(casr_alpha, casr_beta, casr_gamma, casr_delta, a, b);
    return step_ode_sde<Reflect01Fast>(x, dt, dW, casr_gamma, casr_delta, a, b);
  }

  // Conditional affine coefficients for KDK drift sweep:
  // dX_i = (alpha + beta*X_i) dt + sqrt(gamma + delta*X_i) dB_i.
  static inline void component_params(int i, const double *x,
                                      const double *theta, double &alpha,
                                      double &beta, double &gamma,
                                      double &delta) {
    const Params p = params_from_theta(theta);
    const double V = std::clamp(x[0], -100.0, 60.0);
    if (i == 0) {
      const double m = std::clamp(x[1], 0.0, 1.0);
      const double h = std::clamp(x[2], 0.0, 1.0);
      const double n = std::clamp(x[3], 0.0, 1.0);
      const double g_na = p.gNa * m * m * m * h;
      const double g_k = p.gK * n * n * n * n;
      const double g_tot = g_na + g_k + p.gL;
      alpha = (p.I_app + g_na * p.VNa + g_k * p.VK + p.gL * p.VL) / p.C;
      beta = -g_tot / p.C;
      gamma = 0.0;
      delta = 0.0;
      return;
    }
    if (i == 1) {
      const double a = alpha_m(V);
      const double b = beta_m(V);
      alpha = a;
      beta = -(a + b);
      gamma = a / p.Nm;
      delta = (b - a) / p.Nm;
      return;
    }
    if (i == 2) {
      const double a = alpha_h(V);
      const double b = beta_h(V);
      alpha = a;
      beta = -(a + b);
      gamma = a / p.Nh;
      delta = (b - a) / p.Nh;
      return;
    }
    const double a = alpha_n(V);
    const double b = beta_n(V);
    alpha = a;
    beta = -(a + b);
    gamma = a / p.Nn;
    delta = (b - a) / p.Nn;
  }

  // em on full system
  static inline void em_step(double *x, double dt, const double *dW,
                             const double *theta) {
    const Params p = params_from_theta(theta);

    const double V = std::clamp(x[0], -100.0, 60.0);
    const double m = std::clamp(x[1], 0.0, 1.0);
    const double h = std::clamp(x[2], 0.0, 1.0);
    const double n = std::clamp(x[3], 0.0, 1.0);

    const double g_na = p.gNa * m * m * m * h;
    const double g_k = p.gK * n * n * n * n;
    const double i_ion =
        g_na * (V - p.VNa) + g_k * (V - p.VK) + p.gL * (V - p.VL);

    x[0] = V + dt * (p.I_app - i_ion) / p.C;

    x[1] = gate_em_step(m, alpha_m(V), beta_m(V), p.Nm, dt, dW[0]);
    x[2] = gate_em_step(h, alpha_h(V), beta_h(V), p.Nh, dt, dW[1]);
    x[3] = gate_em_step(n, alpha_n(V), beta_n(V), p.Nn, dt, dW[2]);
  }

  // Milstein on full HH system with the same exact-voltage splitting as CASR:
  // V half-step (exact) -> gates full-step (Milstein) -> V half-step (exact)
  static inline void milstein_step(double *x, double dt, const double *dW,
                                   const double *theta) {
    const Params p = params_from_theta(theta);

    const double h2 = 0.5 * dt;
    double V = x[0];
    double m = std::clamp(x[1], 0.0, 1.0);
    double h = std::clamp(x[2], 0.0, 1.0);
    double n = std::clamp(x[3], 0.0, 1.0);

    V = solve_voltage_exact(V, m, h, n, h2, p);

    const double am = alpha_m(V), bm = beta_m(V);
    const double ah = alpha_h(V), bh = beta_h(V);
    const double an = alpha_n(V), bn = beta_n(V);
    m = gate_milstein_step(m, am, bm, p.Nm, dt, dW[0]);
    h = gate_milstein_step(h, ah, bh, p.Nh, dt, dW[1]);
    n = gate_milstein_step(n, an, bn, p.Nn, dt, dW[2]);

    V = solve_voltage_exact(V, m, h, n, h2, p);
    x[0] = V;
    x[1] = m;
    x[2] = h;
    x[3] = n;
  }

  // Strang split for mixed ODE/SDE system:
  // V half-step (exact) -> gates full-step (CASR) -> V half-step (exact)
  static inline void casr_strang_step(double *x, double dt, const double *dW,
                                      const double *theta) {
    const Params p = params_from_theta(theta);

    const double h2 = 0.5 * dt;
    double V = x[0];
    double m = std::clamp(x[1], 0.0, 1.0);
    double h = std::clamp(x[2], 0.0, 1.0);
    double n = std::clamp(x[3], 0.0, 1.0);

    V = solve_voltage_exact(V, m, h, n, h2, p);

    const double am = alpha_m(V), bm = beta_m(V);
    const double ah = alpha_h(V), bh = beta_h(V);
    const double an = alpha_n(V), bn = beta_n(V);

    m = gate_casr_strang_step(m, am, bm, p.Nm, dt, dW[0]);
    h = gate_casr_strang_step(h, ah, bh, p.Nh, dt, dW[1]);
    n = gate_casr_strang_step(n, an, bn, p.Nn, dt, dW[2]);

    V = solve_voltage_exact(V, m, h, n, h2, p);

    x[0] = V;
    x[1] = m;
    x[2] = h;
    x[3] = n;
  }

  // Lie-Trotter split for mixed ODE/SDE system:
  // V full-step (exact) -> gates full-step (CASR LT ODE->SDE)
  static inline void casr_lt_step(double *x, double dt, const double *dW,
                                  const double *theta) {
    const Params p = params_from_theta(theta);

    double V = x[0];
    double m = std::clamp(x[1], 0.0, 1.0);
    double h = std::clamp(x[2], 0.0, 1.0);
    double n = std::clamp(x[3], 0.0, 1.0);

    V = solve_voltage_exact(V, m, h, n, dt, p);

    const double am = alpha_m(V), bm = beta_m(V);
    const double ah = alpha_h(V), bh = beta_h(V);
    const double an = alpha_n(V), bn = beta_n(V);

    m = gate_casr_lt_odesde_step(m, am, bm, p.Nm, dt, dW[0]);
    h = gate_casr_lt_odesde_step(h, ah, bh, p.Nh, dt, dW[1]);
    n = gate_casr_lt_odesde_step(n, an, bn, p.Nn, dt, dW[2]);

    x[0] = V;
    x[1] = m;
    x[2] = h;
    x[3] = n;
  }
};

struct HHVoltageSummaryConfig {
  double dt = 1.0;
  double spike_threshold = 0.0;
  double rest_threshold = -50.0;
};

// summary statistics
// [spike_count, rest_mean, rest_std, mean_v, std_v, skew_v, kurt_v]
inline std::vector<double>
hh_voltage_summary_from_voltage(const std::vector<double> &voltage,
                                const HHVoltageSummaryConfig &cfg = {}) {
  const std::size_t L = voltage.size();
  if (L < 3) {
    throw std::runtime_error(
        "hh_voltage_summary_from_voltage: need at least 3 time points");
  }

  const double *V = voltage.data();

  double spike_count = 0.0;
  for (std::size_t t = 1; t < L; ++t) {
    if (V[t - 1] < cfg.spike_threshold && V[t] >= cfg.spike_threshold) {
      spike_count += 1.0;
    }
  }

  double mean_v = 0.0;
  for (std::size_t t = 0; t < L; ++t) {
    mean_v += V[t];
  }
  mean_v /= static_cast<double>(L);

  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (std::size_t t = 0; t < L; ++t) {
    const double d = V[t] - mean_v;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= static_cast<double>(L);
  m3 /= static_cast<double>(L);
  m4 /= static_cast<double>(L);
  const double std_v = std::sqrt(std::max(m2, 0.0));
  const double denom3 = std::pow(std::max(std_v, 1e-12), 3.0);
  const double denom4 = std::pow(std::max(std_v, 1e-12), 4.0);
  const double skew_v = m3 / denom3;
  const double kurt_v = m4 / denom4;

  double rest_mean = 0.0;
  double rest_m2 = 0.0;
  std::size_t n_rest = 0;
  for (std::size_t t = 0; t < L; ++t) {
    if (V[t] < cfg.rest_threshold) {
      const double prev = rest_mean;
      ++n_rest;
      rest_mean += (V[t] - rest_mean) / static_cast<double>(n_rest);
      const double d1 = V[t] - prev;
      const double d2 = V[t] - rest_mean;
      rest_m2 += d1 * d2;
    }
  }

  double rest_std = 0.0;
  if (n_rest >= 2) {
    rest_std =
        std::sqrt(std::max(rest_m2 / static_cast<double>(n_rest - 1), 0.0));
  } else {
    rest_mean = mean_v;
    rest_std = std_v;
  }

  return {spike_count, rest_mean, rest_std, mean_v, std_v, skew_v, kurt_v};
}

// extract voltage and summarize
inline std::vector<double>
hh_voltage_summary(const std::vector<double> &traj, int dim,
                   const HHVoltageSummaryConfig &cfg = {}) {
  if (dim <= 0) {
    throw std::runtime_error("hh_voltage_summary: dim must be > 0");
  }
  if (traj.size() % static_cast<std::size_t>(dim) != 0) {
    throw std::runtime_error("hh_voltage_summary: trajectory shape mismatch");
  }

  const std::size_t L = traj.size() / static_cast<std::size_t>(dim);
  std::vector<double> voltage(L);
  for (std::size_t t = 0; t < L; ++t) {
    voltage[t] = traj[t];
  }
  return hh_voltage_summary_from_voltage(voltage, cfg);
}

} // namespace sim
