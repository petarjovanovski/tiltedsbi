#pragma once

#include <cmath>

namespace sim {

template <typename BoundaryPolicy>
inline double affine_drift_flow(double state, double alpha, double beta,
                                double step_size) {
  if (std::fabs(beta) < 1e-14) {
    return BoundaryPolicy::apply(state + alpha * step_size);
  }
  const double drift_exponential = std::exp(beta * step_size);
  return BoundaryPolicy::apply(drift_exponential * state +
                               (alpha / beta) * (drift_exponential - 1.0));
}

template <typename Model, typename BoundaryPolicy>
inline void forward_drift_sweep(double *state, double step_size,
                                const double *parameters) {
  for (int coordinate = 0; coordinate < Model::dim; ++coordinate) {
    double alpha, beta, gamma, delta;
    Model::component_params(coordinate, state, parameters, alpha, beta, gamma,
                            delta);
    (void)gamma;
    (void)delta;
    state[coordinate] = affine_drift_flow<BoundaryPolicy>(
        state[coordinate], alpha, beta, step_size);
  }
}

template <typename Model, typename BoundaryPolicy>
inline void reverse_drift_sweep(double *state, double step_size,
                                const double *parameters) {
  for (int coordinate = Model::dim - 1; coordinate >= 0; --coordinate) {
    double alpha, beta, gamma, delta;
    Model::component_params(coordinate, state, parameters, alpha, beta, gamma,
                            delta);
    (void)gamma;
    (void)delta;
    state[coordinate] = affine_drift_flow<BoundaryPolicy>(
        state[coordinate], alpha, beta, step_size);
  }
}

template <typename Model, typename BoundaryPolicy>
inline void symmetric_drift_step(double *state, double step_size,
                                 const double *parameters) {
  forward_drift_sweep<Model, BoundaryPolicy>(state, 0.5 * step_size,
                                             parameters);
  reverse_drift_sweep<Model, BoundaryPolicy>(state, 0.5 * step_size,
                                             parameters);
}

template <typename Model>
inline void joint_noise_step(double *state, const double *brownian_increments,
                             const double *parameters) {
  Model::em_step(state, 0.0, brownian_increments, parameters);
}

// Noise-drift-noise sub-step: an Euler--Maruyama diffusion step with the first
// half-increment, the drift flow (forward then reverse component sweeps of
// h/2 each), and a diffusion step with the second half-increment.
template <typename Model, typename BoundaryPolicy>
inline void noise_drift_noise_step(double *state, double step_size,
                                   const double *half_increments,
                                   const double *parameters) {
  const double *first_half_increments = half_increments;
  const double *second_half_increments = half_increments + Model::n_reactions;
  joint_noise_step<Model>(state, first_half_increments, parameters);
  symmetric_drift_step<Model, BoundaryPolicy>(state, step_size, parameters);
  joint_noise_step<Model>(state, second_half_increments, parameters);
}

} // namespace sim
