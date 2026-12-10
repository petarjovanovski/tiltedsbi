#pragma once
#include "sim/casr_steppers.hpp"

namespace sim {

// Boundary-aware Lamperti ODE->SDE step for one component.
template <typename BoundaryPolicy> struct OdeSde {
  static double step(double state, double step_size, double scalar_increment,
                     double gamma, double delta, double a, double b) {
    return step_ode_sde<BoundaryPolicy>(state, step_size, scalar_increment,
                                        gamma, delta, a, b);
  }

};

// One step for one component of the system.
template <typename Model, typename Stepper>
inline void step_component(int component, double *state, double step_size,
                           const double *brownian_increments,
                           const double *parameters) {

  // Compute CASR parameters and aggregate noise.
  double alpha, beta, gamma, delta;
  Model::component_params(component, state, parameters, alpha, beta, gamma,
                          delta);
  const double scalar_increment =
      Model::aggregate_dB(component, state, parameters, brownian_increments);

  // Lamperti transform and perform one step (for example ODE and then SDE).
  double a, b;
  casr_to_lamperti(alpha, beta, gamma, delta, a, b);
  state[component] = Stepper::step(state[component], step_size,
                                   scalar_increment, gamma, delta, a, b);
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
inline void execute_block(double *state, double step_size,
                          const double *parameters,
                          const double *first_half_increments,
                          const double *second_half_increments) {
  constexpr int number_of_noise_channels = Model::n_reactions;
  constexpr int number_of_half_steps = BlockT::n_halves;

  double block_increments[number_of_noise_channels];
  if constexpr (number_of_half_steps == 1) {
    for (int channel = 0; channel < number_of_noise_channels; ++channel)
      block_increments[channel] = first_half_increments[channel];
  } else if constexpr (number_of_half_steps == 2) {
    for (int channel = 0; channel < number_of_noise_channels; ++channel)
      block_increments[channel] =
          first_half_increments[channel] + second_half_increments[channel];
  }

  const double block_step_size =
      (number_of_half_steps == 1) ? 0.5 * step_size : step_size;

  for (int component_index = 0; component_index < BlockT::n_components;
       ++component_index) {
    step_component<Model, Stepper>(BlockT::components[component_index], state,
                                   block_step_size, block_increments,
                                   parameters);
  }
}

template <typename... Blocks> struct BlockList {};

// Execute all blocks in their declared order; an empty list does nothing.
template <typename Model, typename Stepper, typename... Blocks>
inline void execute_schedule(double *state, double step_size,
                             const double *parameters,
                             const double *first_half_increments,
                             const double *second_half_increments,
                             int half_block_index, BlockList<Blocks...>) {
  auto execute_next_block = [&](auto block) {
    using BlockType = decltype(block);
    if constexpr (BlockType::n_halves == 2) {
      // Full step: combine both Brownian half-increments.
      execute_block<Model, Stepper, BlockType>(state, step_size, parameters,
                                               first_half_increments,
                                               second_half_increments);
    } else {
      // Half step: select the corresponding Brownian half-increment.
      const double *increments = half_block_index == 0 ? first_half_increments
                                                       : second_half_increments;
      execute_block<Model, Stepper, BlockType>(state, step_size, parameters,
                                               increments, nullptr);
      ++half_block_index;
    }
  };
  (execute_next_block(Blocks{}), ...);
}

} // namespace detail

// schedule
template <typename... Blocks> struct Schedule {
  using blocks = detail::BlockList<Blocks...>;
};

// schedules needing half increments (strang splitting)
template <typename Model, typename Stepper, typename Sched>
inline void substep_halves(double *state, double step_size,
                           const double *half_increments,
                           const double *parameters) {
  constexpr int number_of_noise_channels = Model::n_reactions;
  const double *first_half_increments = half_increments;
  const double *second_half_increments =
      half_increments + number_of_noise_channels;
  detail::execute_schedule<Model, Stepper>(
      state, step_size, parameters, first_half_increments,
      second_half_increments, 0, typename Sched::blocks{});
}

// schedules needing full increments (lie-trotter)
template <typename Model, typename Stepper, typename Sched>
inline void substep_full(double *state, double step_size,
                         const double *brownian_increments,
                         const double *parameters) {
  constexpr int number_of_noise_channels = Model::n_reactions;
  double zero_increments[number_of_noise_channels] = {};
  detail::execute_schedule<Model, Stepper>(state, step_size, parameters,
                                           brownian_increments, zero_increments,
                                           0, typename Sched::blocks{});
}

} // namespace sim
