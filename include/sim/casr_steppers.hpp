
#pragma once
#include <algorithm>
#include <cmath>

namespace sim {

inline double sqrt_nonnegative(double state) {
  return std::sqrt(std::max(0.0, state));
}

inline double noise_sign(double delta) { return (delta >= 0.0) ? 1.0 : -1.0; }

// Recover alpha from Lamperti coefficients:
// a = 2*alpha/delta - 2*beta*gamma/delta^2 - 1/2, beta = 2*b.
inline double lamperti_to_alpha(double a, double b, double gamma,
                                double delta) {
  return 0.5 * delta * (a + 0.5) + (2.0 * b * gamma) / delta;
}

// x -> z
inline double to_lamperti(double state, double gamma, double delta) {
  const double absolute_delta = std::fabs(delta);
  return (2.0 / absolute_delta) * sqrt_nonnegative(gamma + delta * state);
}

// z-min for half-line positivity (gamma>0). uses |delta|.
inline double lamperti_boundary(double gamma, double delta) {
  const double absolute_delta = std::fabs(delta);
  return (2.0 / absolute_delta) * sqrt_nonnegative(gamma);
}

// inverse map z -> x
inline double from_lamperti(double transformed_state, double gamma,
                            double delta) {
  return (delta / 4.0) * transformed_state * transformed_state - gamma / delta;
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
  const double delta_squared = delta * delta;
  a = 2.0 * alpha / delta - 2.0 * beta * gamma / delta_squared - 0.5;
  b = beta / 2.0;
}

// exact ode solution
inline double lamperti_drift_flow(double transformed_state, double step_size,
                                  double a, double b) {
  if (std::fabs(b) < 1e-14) {
    const double squared_transformed_state =
        transformed_state * transformed_state + 2.0 * a * step_size;
    return sqrt_nonnegative(squared_transformed_state);
  }
  const double exponential_factor = std::exp(2.0 * b * step_size);
  const double squared_transformed_state =
      (transformed_state * transformed_state) * exponential_factor +
      (a / b) * (exponential_factor - 1.0);
  return sqrt_nonnegative(squared_transformed_state);
}

// strang (ode/2 -> sde -> ode/2)
template <typename BoundaryPolicy>
inline double step_ode_sde_ode(double state, double step_size,
                               double brownian_increment, double gamma,
                               double delta, double a, double b) {
  // Apply model boundary operator to the current state
  state = BoundaryPolicy::apply(state);

  // Absorbing: once at 0, stay there
  if constexpr (BoundaryPolicy::absorbing_at_zero) {
    if (state <= 0.0)
      return 0.0;
  }

  if (std::fabs(delta) < 1e-14) {
    const double alpha = a;
    const double beta = b;
    const double diffusion_scale = sqrt_nonnegative(gamma);
    double proposed_state = 0.0;
    if (std::fabs(beta) < 1e-14) {
      proposed_state =
          state + alpha * step_size + diffusion_scale * brownian_increment;
    } else {
      const double exponential_factor = std::exp(beta * step_size);
      proposed_state = exponential_factor * state +
                       (alpha / beta) * (exponential_factor - 1.0) +
                       diffusion_scale * brownian_increment;
    }
    return BoundaryPolicy::apply(proposed_state);
  }

  // For CASR components with alpha=gamma=0 (pure multiplicative square-root),
  // x=0 is absorbing. Enforce this in non-absorbing BCs as well to avoid
  // extinction revival from the additive Z-space noise step.
  if (state <= 0.0 && std::fabs(gamma) <= 1e-14) {
    const double alpha = lamperti_to_alpha(a, b, gamma, delta);
    if (std::fabs(alpha) <= 1e-14) {
      return 0.0;
    }
  }

  const double noise_direction = noise_sign(delta);
  const double half_step_size = 0.5 * step_size;

  double transformed_boundary = 0.0;
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    transformed_boundary = lamperti_boundary(gamma, delta);
  }

  double transformed_state = to_lamperti(state, gamma, delta);

  // half drift
  transformed_state =
      lamperti_drift_flow(transformed_state, half_step_size, a, b);
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    if (BoundaryPolicy::reached_transformed_boundary(transformed_state,
                                                     transformed_boundary))
      return 0.0;
  }

  // noise kick (sign-correct for delta<0)
  transformed_state += noise_direction * brownian_increment;
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    if (BoundaryPolicy::reached_transformed_boundary(transformed_state,
                                                     transformed_boundary))
      return 0.0;
  }

  // half drift
  transformed_state =
      lamperti_drift_flow(transformed_state, half_step_size, a, b);
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    if (BoundaryPolicy::reached_transformed_boundary(transformed_state,
                                                     transformed_boundary))
      return 0.0;
  }

  const double proposed_state = from_lamperti(transformed_state, gamma, delta);
  return BoundaryPolicy::apply(proposed_state);
}

// ode -> sde
template <typename BoundaryPolicy>
inline double step_ode_sde(double state, double step_size,
                           double brownian_increment, double gamma,
                           double delta, double a, double b) {
  state = BoundaryPolicy::apply(state);
  if constexpr (BoundaryPolicy::absorbing_at_zero) {
    if (state <= 0.0)
      return 0.0;
  }

  if (std::fabs(delta) < 1e-14) {
    const double alpha = a;
    const double beta = b;
    const double diffusion_scale = sqrt_nonnegative(gamma);
    double proposed_state = 0.0;
    if (std::fabs(beta) < 1e-14) {
      proposed_state =
          state + alpha * step_size + diffusion_scale * brownian_increment;
    } else {
      const double exponential_factor = std::exp(beta * step_size);
      proposed_state = exponential_factor * state +
                       (alpha / beta) * (exponential_factor - 1.0) +
                       diffusion_scale * brownian_increment;
    }
    return BoundaryPolicy::apply(proposed_state);
  }

  if (state <= 0.0 && std::fabs(gamma) <= 1e-14) {
    const double alpha = lamperti_to_alpha(a, b, gamma, delta);
    if (std::fabs(alpha) <= 1e-14) {
      return 0.0;
    }
  }

  const double noise_direction = noise_sign(delta);

  double transformed_boundary = 0.0;
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    transformed_boundary = lamperti_boundary(gamma, delta);
  }

  double transformed_state = to_lamperti(state, gamma, delta);

  transformed_state = lamperti_drift_flow(transformed_state, step_size, a, b);
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    if (BoundaryPolicy::reached_transformed_boundary(transformed_state,
                                                     transformed_boundary))
      return 0.0;
  }

  transformed_state += noise_direction * brownian_increment;
  if constexpr (BoundaryPolicy::absorb_at_transformed_boundary) {
    if (BoundaryPolicy::reached_transformed_boundary(transformed_state,
                                                     transformed_boundary))
      return 0.0;
  }

  const double proposed_state = from_lamperti(transformed_state, gamma, delta);
  return BoundaryPolicy::apply(proposed_state);
}
} // namespace sim
