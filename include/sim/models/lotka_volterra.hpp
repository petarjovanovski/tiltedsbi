#pragma once
#include <algorithm>
#include <cmath>

namespace sim {

struct LotkaVolterra {
  static constexpr int dim = 2;
  static constexpr int n_reactions = 3;

  // CASR coefficients for component i
  static inline void component_params(int component, const double *state,
                                      const double *parameters, double &alpha,
                                      double &beta, double &gamma,
                                      double &delta) {
    const double prey_birth_rate = parameters[0],
                 predation_rate = parameters[1],
                 predator_death_rate = parameters[2];
    const double prey = std::max(0.0, state[0]);
    const double predator = std::max(0.0, state[1]);

    if (component == 0) {
      const double predation_rate_times_predator = predation_rate * predator;
      alpha = 0.0;
      beta = prey_birth_rate - predation_rate_times_predator;
      gamma = 0.0;
      delta = prey_birth_rate + predation_rate_times_predator;
    } else {
      const double predation_rate_times_prey = predation_rate * prey;
      alpha = 0.0;
      beta = predation_rate_times_prey - predator_death_rate;
      gamma = 0.0;
      delta = predation_rate_times_prey + predator_death_rate;
    }
  }

  // Aggregated Brownian increment dB_i from the reaction-level dW[0..R-1]
  static inline double aggregate_dB(int component, const double *state,
                                    const double *parameters,
                                    const double *brownian_increments) {
    const double prey_birth_rate = parameters[0],
                 predation_rate = parameters[1],
                 predator_death_rate = parameters[2];
    const double prey = std::max(0.0, state[0]);
    const double predator = std::max(0.0, state[1]);

    if (component == 0) {
      // dB_0 = (sqrt(th1)*dW0 - sqrt(th2*x2)*dW1) / sqrt(th1 + th2*x2)
      const double prey_birth_intensity = prey_birth_rate;
      const double predation_intensity = predation_rate * predator;
      const double normalization =
          std::sqrt(prey_birth_intensity + predation_intensity);
      if (normalization < 1e-30)
        return 0.0;
      return (std::sqrt(prey_birth_intensity) * brownian_increments[0] -
              std::sqrt(predation_intensity) * brownian_increments[1]) /
             normalization;
    } else {
      // dB_1 = (sqrt(th2*x1)*dW1 - sqrt(th3)*dW2) / sqrt(th2*x1 + th3)
      const double predation_intensity = predation_rate * prey;
      const double predator_death_intensity = predator_death_rate;
      const double normalization =
          std::sqrt(predation_intensity + predator_death_intensity);
      if (normalization < 1e-30)
        return 0.0;
      return (std::sqrt(predation_intensity) * brownian_increments[1] -
              std::sqrt(predator_death_intensity) * brownian_increments[2]) /
             normalization;
    }
  }

  static inline void em_step(double *state, double step_size,
                             const double *brownian_increments,
                             const double *parameters) {
    const double prey_birth_rate = parameters[0];
    const double predation_rate = parameters[1];
    const double predator_death_rate = parameters[2];

    const double prey = std::max(0.0, state[0]);
    const double predator = std::max(0.0, state[1]);

    const double prey_birth_propensity = prey_birth_rate * prey;
    const double predation_propensity = predation_rate * prey * predator;
    const double predator_death_propensity = predator_death_rate * predator;

    const double prey_birth_noise_amplitude =
        std::sqrt(std::max(0.0, prey_birth_propensity));
    const double predation_noise_amplitude =
        std::sqrt(std::max(0.0, predation_propensity));
    const double predator_death_noise_amplitude =
        std::sqrt(std::max(0.0, predator_death_propensity));

    state[0] += (prey_birth_propensity - predation_propensity) * step_size +
                prey_birth_noise_amplitude * brownian_increments[0] -
                predation_noise_amplitude * brownian_increments[1];
    state[1] += (predation_propensity - predator_death_propensity) * step_size +
                predation_noise_amplitude * brownian_increments[1] -
                predator_death_noise_amplitude * brownian_increments[2];
    state[0] = std::max(state[0], 0.0);
    state[1] = std::max(state[1], 0.0);
  }
};

} // namespace sim
