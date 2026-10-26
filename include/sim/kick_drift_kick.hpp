#pragma once


#include <cmath>

namespace sim {

template <typename BC>
inline double exact_affine_drift(double x, double alpha, double beta,
                                 double h) {
  if (std::fabs(beta) < 1e-14) {
    return BC::apply_x(x + alpha * h);
  }
  const double e = std::exp(beta * h);
  return BC::apply_x(e * x + (alpha / beta) * (e - 1.0));
}

template <typename Model, typename BC>
inline void drift_sweep_forward_all(double *x, double h, const double *theta) {
  for (int i = 0; i < Model::dim; ++i) {
    double alpha, beta, gamma, delta;
    Model::component_params(i, x, theta, alpha, beta, gamma, delta);
    (void)gamma;
    (void)delta;
    x[i] = exact_affine_drift<BC>(x[i], alpha, beta, h);
  }
}

template <typename Model, typename BC>
inline void drift_sweep_reverse_all(double *x, double h, const double *theta) {
  for (int i = Model::dim - 1; i >= 0; --i) {
    double alpha, beta, gamma, delta;
    Model::component_params(i, x, theta, alpha, beta, gamma, delta);
    (void)gamma;
    (void)delta;
    x[i] = exact_affine_drift<BC>(x[i], alpha, beta, h);
  }
}

template <typename Model, typename BC>
inline void drift_operator_strang_all(double *x, double h,
                                      const double *theta) {
  drift_sweep_forward_all<Model, BC>(x, 0.5 * h, theta);
  drift_sweep_reverse_all<Model, BC>(x, 0.5 * h, theta);
}

template <typename Model>
inline void diffusion_kick_from_em(double *x, const double *dW,
                                   const double *theta) {
  Model::em_step(x, 0.0, dW, theta);
}

// Kick-drift-kick sub-step: an Euler--Maruyama diffusion kick with the first
// half-increment, the drift flow (forward then reverse component sweeps of
// h/2 each), and a diffusion kick with the second half-increment.
template <typename Model, typename BC>
inline void substep_kickdriftkick_all(double *x, double h, const double *inc,
                                      const double *theta) {
  const double *dW_a = inc;
  const double *dW_b = inc + Model::n_reactions;
  diffusion_kick_from_em<Model>(x, dW_a, theta);
  drift_operator_strang_all<Model, BC>(x, h, theta);
  diffusion_kick_from_em<Model>(x, dW_b, theta);
}

} // namespace sim
