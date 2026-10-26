
#pragma once
#include <algorithm>
#include <cmath>

namespace sim {

inline double sqrt_pos(double x) { return std::sqrt(std::max(0.0, x)); }

inline double noise_sign(double delta) { return (delta >= 0.0) ? 1.0 : -1.0; }

// Recover alpha from Lamperti coefficients:
// a = 2*alpha/delta - 2*beta*gamma/delta^2 - 1/2, beta = 2*b.
inline double lamperti_to_alpha(double a, double b, double gamma,
                                double delta) {
  return 0.5 * delta * (a + 0.5) + (2.0 * b * gamma) / delta;
}

// x -> z
inline double x_to_z(double x, double gamma, double delta) {
  const double ad = std::fabs(delta);
  return (2.0 / ad) * sqrt_pos(gamma + delta * x);
}

// z-min for half-line positivity (gamma>0). uses |delta|.
inline double z_min(double gamma, double delta) {
  const double ad = std::fabs(delta);
  return (2.0 / ad) * sqrt_pos(gamma);
}

// inverse map z -> x
inline double z_to_x(double z, double gamma, double delta) {
  return (delta / 4.0) * z * z - gamma / delta;
}

// CASR -> lamperti coefficients
inline void casr_to_lamperti(double alpha, double beta, double gamma,
                             double delta, double &a, double &b) {
  if (std::fabs(delta) < 1e-14) {
    // Degenerate affine-additive case:
    // dX = (alpha + beta X) dt + sqrt(gamma) dB.
    // We pass alpha/beta through a/b and handle this in the steppers.
    (void)gamma;
    a = alpha;
    b = beta;
    return;
  }
  const double d2 = delta * delta;
  a = 2.0 * alpha / delta - 2.0 * beta * gamma / d2 - 0.5;
  b = beta / 2.0;
}

// exact ode solution
inline double drift_ode(double z, double tau, double a, double b) {
  if (std::fabs(b) < 1e-14) {
    const double u_new = z * z + 2.0 * a * tau;
    return sqrt_pos(u_new);
  }
  const double e = std::exp(2.0 * b * tau);
  const double u_new = (z * z) * e + (a / b) * (e - 1.0);
  return sqrt_pos(u_new);
}

// strang (ode/2 -> sde -> ode/2)
template <typename BC>
inline double step_ode_sde_ode(double x, double h, double dB, double gamma,
                               double delta, double a, double b) {
  // Apply model boundary operator to the current state
  x = BC::apply_x(x);

  // Absorbing: once at 0, stay there
  if constexpr (BC::kAbsorbing) {
    if (x <= 0.0)
      return 0.0;
  }

  if (std::fabs(delta) < 1e-14) {
    const double alpha = a;
    const double beta = b;
    const double sg = sqrt_pos(gamma);
    double x_prop = 0.0;
    if (std::fabs(beta) < 1e-14) {
      x_prop = x + alpha * h + sg * dB;
    } else {
      const double e = std::exp(beta * h);
      x_prop = e * x + (alpha / beta) * (e - 1.0) + sg * dB;
    }
    return BC::apply_x(x_prop);
  }

  // For CASR components with alpha=gamma=0 (pure multiplicative square-root),
  // x=0 is absorbing. Enforce this in non-absorbing BCs as well to avoid
  // extinction revival from the additive Z-space noise step.
  if (x <= 0.0 && std::fabs(gamma) <= 1e-14) {
    const double alpha = lamperti_to_alpha(a, b, gamma, delta);
    if (std::fabs(alpha) <= 1e-14) {
      return 0.0;
    }
  }

  const double sgn = noise_sign(delta);
  const double h2 = 0.5 * h;

  double zmin = 0.0;
  if constexpr (BC::kKillOnZMin) {
    zmin = z_min(gamma, delta);
  }

  double z = x_to_z(x, gamma, delta);

  // half drift
  z = drift_ode(z, h2, a, b);
  if constexpr (BC::kKillOnZMin) {
    if (BC::hit_z(z, zmin))
      return 0.0;
  }

  // noise kick (sign-correct for delta<0)
  z += sgn * dB;
  if constexpr (BC::kKillOnZMin) {
    if (BC::hit_z(z, zmin))
      return 0.0;
  }

  // half drift
  z = drift_ode(z, h2, a, b);
  if constexpr (BC::kKillOnZMin) {
    if (BC::hit_z(z, zmin))
      return 0.0;
  }

  const double x_prop = z_to_x(z, gamma, delta);
  return BC::apply_x(x_prop);
}

// ode -> sde
template <typename BC>
inline double step_ode_sde(double x, double h, double dB, double gamma,
                           double delta, double a, double b) {
  x = BC::apply_x(x);
  if constexpr (BC::kAbsorbing) {
    if (x <= 0.0)
      return 0.0;
  }

  if (std::fabs(delta) < 1e-14) {
    const double alpha = a;
    const double beta = b;
    const double sg = sqrt_pos(gamma);
    double x_prop = 0.0;
    if (std::fabs(beta) < 1e-14) {
      x_prop = x + alpha * h + sg * dB;
    } else {
      const double e = std::exp(beta * h);
      x_prop = e * x + (alpha / beta) * (e - 1.0) + sg * dB;
    }
    return BC::apply_x(x_prop);
  }

  if (x <= 0.0 && std::fabs(gamma) <= 1e-14) {
    const double alpha = lamperti_to_alpha(a, b, gamma, delta);
    if (std::fabs(alpha) <= 1e-14) {
      return 0.0;
    }
  }

  const double sgn = noise_sign(delta);

  double zminv = 0.0;
  if constexpr (BC::kKillOnZMin) {
    zminv = z_min(gamma, delta);
  }

  double z = x_to_z(x, gamma, delta);

  z = drift_ode(z, h, a, b);
  if constexpr (BC::kKillOnZMin) {
    if (BC::hit_z(z, zminv))
      return 0.0;
  }

  z += sgn * dB;
  if constexpr (BC::kKillOnZMin) {
    if (BC::hit_z(z, zminv))
      return 0.0;
  }

  const double x_prop = z_to_x(z, gamma, delta);
  return BC::apply_x(x_prop);
}
} // namespace sim
