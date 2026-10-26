#pragma once
#include "sim/casr_steppers.hpp"

namespace sim {

// Boundary-aware Lamperti ODE->SDE step for one component.
template <typename BC> struct OdeSde {
  static double step(double x, double h, double dB, double gamma, double delta,
                     double a, double b) {
    return step_ode_sde<BC>(x, h, dB, gamma, delta, a, b);
  }

  static double apply_bc(double x) { return BC::apply_x(x); }
};

// stepper for the CASR SDE
template <typename Model, typename Stepper>
inline void step_component(int i, double *x, double h, const double *dW,
                           const double *theta) {
  double alpha, beta, gamma, delta;
  Model::component_params(i, x, theta, alpha, beta, gamma, delta);

  const double dB = Model::aggregate_dB(i, x, theta, dW);

  double a, b;
  casr_to_lamperti(alpha, beta, gamma, delta, a, b);
  x[i] = Stepper::step(x[i], h, dB, gamma, delta, a, b);
}

// splitting blocks
// N_HALVES = 1 means half-step (h/2), N_HALVES = 2 means full step (h).
template <int N_HALVES, int... COMPS> struct Block {
  static constexpr int n_halves = N_HALVES;
  static constexpr int components[] = {COMPS...};
  static constexpr int n_components = sizeof...(COMPS);
};

template <int... COMPS> using HalfBlock = Block<1, COMPS...>;
template <int... COMPS> using FullBlock = Block<2, COMPS...>;

// execution scheduling

namespace detail {

template <typename Model, typename Stepper, typename BlockT>
inline void execute_block(double *x, double h, const double *theta,
                          const double *dW_a, const double *dW_b) {
  constexpr int R = Model::n_reactions;
  constexpr int nh = BlockT::n_halves;

  double dW_block[R];
  if constexpr (nh == 1) {
    for (int j = 0; j < R; ++j)
      dW_block[j] = dW_a[j];
  } else if constexpr (nh == 2) {
    for (int j = 0; j < R; ++j)
      dW_block[j] = dW_a[j] + dW_b[j];
  }

  const double h_block = (nh == 1) ? 0.5 * h : h;

  for (int c = 0; c < BlockT::n_components; ++c) {
    step_component<Model, Stepper>(BlockT::components[c], x, h_block, dW_block,
                                   theta);
  }
}

template <typename... Blocks> struct BlockList {};

// Base case
template <typename Model, typename Stepper>
inline void execute_schedule(double *, double, const double *, const double *,
                             const double *, int, BlockList<>) {}

// Recursive case
template <typename Model, typename Stepper, typename Block0,
          typename... RestBlocks>
inline void execute_schedule(double *x, double h, const double *theta,
                             const double *dW_a, const double *dW_b,
                             int half_cursor,
                             BlockList<Block0, RestBlocks...>) {
  constexpr int nh = Block0::n_halves;

  if constexpr (nh == 2) {
    execute_block<Model, Stepper, Block0>(x, h, theta, dW_a, dW_b);
    execute_schedule<Model, Stepper>(x, h, theta, dW_a, dW_b, half_cursor,
                                     BlockList<RestBlocks...>{});
  } else {
    if (half_cursor == 0) {
      execute_block<Model, Stepper, Block0>(x, h, theta, dW_a, nullptr);
    } else {
      execute_block<Model, Stepper, Block0>(x, h, theta, dW_b, nullptr);
    }
    execute_schedule<Model, Stepper>(x, h, theta, dW_a, dW_b, half_cursor + 1,
                                     BlockList<RestBlocks...>{});
  }
}

} // namespace detail

// schedule
template <typename... Blocks> struct Schedule {
  using blocks = detail::BlockList<Blocks...>;
};

// schedules needing half increments (strang splitting)
template <typename Model, typename Stepper, typename Sched>
inline void substep_halves(double *x, double h, const double *inc,
                           const double *theta) {
  constexpr int R = Model::n_reactions;
  const double *dW_a = inc;
  const double *dW_b = inc + R;
  detail::execute_schedule<Model, Stepper>(x, h, theta, dW_a, dW_b, 0,
                                           typename Sched::blocks{});
}

// schedules needing full increments (lie-trotter)
template <typename Model, typename Stepper, typename Sched>
inline void substep_full(double *x, double h, const double *dW,
                         const double *theta) {
  constexpr int R = Model::n_reactions;
  double zeros[R] = {};
  detail::execute_schedule<Model, Stepper>(x, h, theta, dW, zeros, 0,
                                           typename Sched::blocks{});
}

} // namespace sim
