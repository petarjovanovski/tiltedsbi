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

  static inline Params params_from_theta(const double *parameters) {
    Params model_parameters;
    model_parameters.omega = omega_ref();
    if (parameters != nullptr) {
      model_parameters.TNFKB = parameters[0];
      model_parameters.kc1a = parameters[1];
      model_parameters.c5a = parameters[2];
      model_parameters.kbA20 = parameters[3];
      model_parameters.TNF = parameters[4];
    }
    return model_parameters;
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

  static inline void propensities(const double *state,
                                  const Params &model_parameters,
                                  double *reaction_propensities) {
    const double Nc = std::max(0.0, state[0]);
    const double Ic = std::max(0.0, state[1]);
    const double NIc = std::max(0.0, state[2]);
    const double Nn = std::max(0.0, state[3]);
    const double In = std::max(0.0, state[4]);
    const double NIn = std::max(0.0, state[5]);
    const double Im = std::max(0.0, state[6]);
    const double Kn = std::max(0.0, state[7]);
    const double Ka = std::max(0.0, state[8]);
    const double Am = std::max(0.0, state[9]);
    const double A = std::max(0.0, state[10]);
    const double NIp = std::max(0.0, state[11]);

    const double TNFKB_count = model_parameters.TNFKB * model_parameters.omega;
    (void)TNFKB_count;
    const double TIKK_count = model_parameters.TIKK * model_parameters.omega;

    const double nuclear_nfkb_power = std::pow(Nn, model_parameters.h);
    const double hill_threshold_power = std::pow(
        model_parameters.k * model_parameters.omega / model_parameters.kv,
        model_parameters.h);
    const double hill =
        (nuclear_nfkb_power + hill_threshold_power > 0.0)
            ? (nuclear_nfkb_power / (nuclear_nfkb_power + hill_threshold_power))
            : 0.0;

    reaction_propensities[0] =
        model_parameters.ka1a * Ic * Nc / model_parameters.omega;
    reaction_propensities[1] = model_parameters.kd1a * NIc;
    reaction_propensities[2] = model_parameters.kv * model_parameters.ka1a *
                               In * Nn / model_parameters.omega;
    reaction_propensities[3] = model_parameters.kd1a * NIn;
    reaction_propensities[4] =
        model_parameters.kc1a * Ka * Ic / model_parameters.omega;
    reaction_propensities[5] =
        model_parameters.kc2a * Ka * NIc / model_parameters.omega;
    reaction_propensities[6] = model_parameters.kt2a * NIp;
    reaction_propensities[7] = model_parameters.ki1 * Nc;
    reaction_propensities[8] = model_parameters.ke1 * model_parameters.kv * Nn;
    reaction_propensities[9] =
        model_parameters.ke2a * model_parameters.kv * NIn;
    reaction_propensities[10] = model_parameters.ki3a * Ic;
    reaction_propensities[11] =
        model_parameters.ke3a * model_parameters.kv * In;
    reaction_propensities[12] =
        (model_parameters.c1a * model_parameters.omega) * hill;
    reaction_propensities[13] = model_parameters.c2a * Im;
    reaction_propensities[14] = model_parameters.c3a * Im;
    reaction_propensities[15] = model_parameters.c4a * Ic;
    reaction_propensities[16] = model_parameters.c4a * In;
    reaction_propensities[17] = model_parameters.c5a * NIc;
    reaction_propensities[18] =
        (model_parameters.c1 * model_parameters.omega) * hill;
    reaction_propensities[19] = model_parameters.c2 * Am;
    reaction_propensities[20] = model_parameters.c3 * Am;
    reaction_propensities[21] = model_parameters.c4 * A;

    double inactive_ikk_count = TIKK_count - Kn - Ka;
    if (inactive_ikk_count < 0.0) {
      inactive_ikk_count = 0.0;
    }
    const double normalization =
        model_parameters.kbA20 * model_parameters.omega +
        A * model_parameters.TNF;
    reaction_propensities[22] =
        (normalization > 0.0) ? model_parameters.kp * inactive_ikk_count *
                                    (model_parameters.kbA20 *
                                     model_parameters.omega / normalization)
                              : 0.0;
    reaction_propensities[23] =
        (model_parameters.TNF * model_parameters.ka) * Kn;
    reaction_propensities[24] = model_parameters.ki * Ka;

    for (int reaction = 0; reaction < n_reactions; ++reaction) {
      reaction_propensities[reaction] =
          std::max(0.0, reaction_propensities[reaction]) *
          model_parameters.rate_scale;
    }
  }

  // Stable x0 used by scripts; NIp is set by conservation.
  static inline std::array<double, dim>
  default_x0_counts(const Params &model_parameters) {
    std::array<double, dim> initial_state = {
        0.0036 * model_parameters.omega, // Nc
        0.0160 * model_parameters.omega, // Ic
        0.0719 * model_parameters.omega, // NIc
        0.0042 * model_parameters.omega, // Nn
        0.0013 * model_parameters.omega, // In
        0.0003 * model_parameters.omega, // NIn
        0.0000 * model_parameters.omega, // Im
        0.0800 * model_parameters.omega, // Kn
        0.0000 * model_parameters.omega, // Ka
        0.0000 * model_parameters.omega, // Am
        0.0014 * model_parameters.omega, // A
        0.0,                             // NIp (filled below)
    };
    const double total_nfkb_count =
        model_parameters.TNFKB * model_parameters.omega;
    // Note: "+ x0[5]" (NIn) is kept deliberately because all published results
    // were generated with it. Exact conservation of total NF-kB
    // (Nc + NIc + Nn + NIn + NIp = TNFKB * omega) would use "- x0[5]"; as
    // written, the initial total is TNFKB * omega + 2 * NIn(0).
    initial_state[11] =
        std::max(0.0, total_nfkb_count - initial_state[0] - initial_state[2] -
                          initial_state[3] + initial_state[5]);
    return initial_state;
  }

  static inline double reaction_propensity(int reaction, const double *state,
                                           const Params &model_parameters) {
    const auto nonnegative_component = [&](int component) {
      return std::max(0.0, state[component]);
    };
    double value = 0.0;
    switch (reaction) {
    case 0:
      value = model_parameters.ka1a * nonnegative_component(1) *
              nonnegative_component(0) / model_parameters.omega;
      break;
    case 1:
      value = model_parameters.kd1a * nonnegative_component(2);
      break;
    case 2:
      value = model_parameters.kv * model_parameters.ka1a *
              nonnegative_component(4) * nonnegative_component(3) /
              model_parameters.omega;
      break;
    case 3:
      value = model_parameters.kd1a * nonnegative_component(5);
      break;
    case 4:
      value = model_parameters.kc1a * nonnegative_component(8) *
              nonnegative_component(1) / model_parameters.omega;
      break;
    case 5:
      value = model_parameters.kc2a * nonnegative_component(8) *
              nonnegative_component(2) / model_parameters.omega;
      break;
    case 6:
      value = model_parameters.kt2a * nonnegative_component(11);
      break;
    case 7:
      value = model_parameters.ki1 * nonnegative_component(0);
      break;
    case 8:
      value =
          model_parameters.ke1 * model_parameters.kv * nonnegative_component(3);
      break;
    case 9:
      value = model_parameters.ke2a * model_parameters.kv *
              nonnegative_component(5);
      break;
    case 10:
      value = model_parameters.ki3a * nonnegative_component(1);
      break;
    case 11:
      value = model_parameters.ke3a * model_parameters.kv *
              nonnegative_component(4);
      break;
    case 12:
    case 18: {
      const double nuclear_nfkb_power =
          std::pow(nonnegative_component(3), model_parameters.h);
      const double hill_threshold_power = std::pow(
          model_parameters.k * model_parameters.omega / model_parameters.kv,
          model_parameters.h);
      const double hill =
          (nuclear_nfkb_power + hill_threshold_power > 0.0)
              ? nuclear_nfkb_power / (nuclear_nfkb_power + hill_threshold_power)
              : 0.0;
      value = ((reaction == 12) ? model_parameters.c1a : model_parameters.c1) *
              model_parameters.omega * hill;
      break;
    }
    case 13:
      value = model_parameters.c2a * nonnegative_component(6);
      break;
    case 14:
      value = model_parameters.c3a * nonnegative_component(6);
      break;
    case 15:
      value = model_parameters.c4a * nonnegative_component(1);
      break;
    case 16:
      value = model_parameters.c4a * nonnegative_component(4);
      break;
    case 17:
      value = model_parameters.c5a * nonnegative_component(2);
      break;
    case 19:
      value = model_parameters.c2 * nonnegative_component(9);
      break;
    case 20:
      value = model_parameters.c3 * nonnegative_component(9);
      break;
    case 21:
      value = model_parameters.c4 * nonnegative_component(10);
      break;
    case 22: {
      const double inactive_ikk_count = std::max(
          0.0, model_parameters.TIKK * model_parameters.omega -
                   nonnegative_component(7) - nonnegative_component(8));
      const double a20_threshold_count =
          model_parameters.kbA20 * model_parameters.omega;
      const double normalization =
          a20_threshold_count +
          nonnegative_component(10) * model_parameters.TNF;
      value = (normalization > 0.0) ? model_parameters.kp * inactive_ikk_count *
                                          a20_threshold_count / normalization
                                    : 0.0;
      break;
    }
    case 23:
      value =
          model_parameters.TNF * model_parameters.ka * nonnegative_component(7);
      break;
    case 24:
      value = model_parameters.ki * nonnegative_component(8);
      break;
    }
    return std::max(0.0, value) * model_parameters.rate_scale;
  }

  static inline void drift_component_params(int component, const double *state,
                                            const Params &model_parameters,
                                            double &alpha, double &beta) {
    alpha = 0.0;
    beta = 0.0;

    const auto nonnegative_component = [&](int component) {
      return std::max(0.0, state[component]);
    };
    const auto rate = [&](double value) {
      return std::max(0.0, value) * model_parameters.rate_scale;
    };
    const auto slope = [&](double value) {
      const double scaled_rate = rate(value);
      return (std::fabs(scaled_rate) < 1e-12) ? 0.0 : scaled_rate;
    };

    switch (component) {
    case 0: // Nc
      alpha = rate(model_parameters.kd1a * nonnegative_component(2)) +
              rate(model_parameters.kt2a * nonnegative_component(11)) +
              rate(model_parameters.ke1 * model_parameters.kv *
                   nonnegative_component(3)) +
              rate(model_parameters.c5a * nonnegative_component(2));
      beta = -slope(model_parameters.ka1a * nonnegative_component(1) /
                    model_parameters.omega) -
             slope(model_parameters.ki1);
      return;
    case 1: // Ic
      alpha = rate(model_parameters.kd1a * nonnegative_component(2)) +
              rate(model_parameters.ke3a * model_parameters.kv *
                   nonnegative_component(4)) +
              rate(model_parameters.c2a * nonnegative_component(6));
      beta = -slope(model_parameters.ka1a * nonnegative_component(0) /
                    model_parameters.omega) -
             slope(model_parameters.kc1a * nonnegative_component(8) /
                   model_parameters.omega) -
             slope(model_parameters.ki3a) - slope(model_parameters.c4a);
      return;
    case 2: // NIc
      alpha = rate(model_parameters.ka1a * nonnegative_component(1) *
                   nonnegative_component(0) / model_parameters.omega) +
              rate(model_parameters.ke2a * model_parameters.kv *
                   nonnegative_component(5));
      beta = -slope(model_parameters.kd1a) -
             slope(model_parameters.kc2a * nonnegative_component(8) /
                   model_parameters.omega) -
             slope(model_parameters.c5a);
      return;
    case 3: // Nn
      alpha = rate(model_parameters.kd1a * nonnegative_component(5)) +
              rate(model_parameters.ki1 * nonnegative_component(0));
      beta = -slope(model_parameters.kv * model_parameters.ka1a *
                    nonnegative_component(4) / model_parameters.omega) -
             slope(model_parameters.ke1 * model_parameters.kv);
      return;
    case 4: // In
      alpha = rate(model_parameters.kd1a * nonnegative_component(5)) +
              rate(model_parameters.ki3a * nonnegative_component(1));
      beta = -slope(model_parameters.kv * model_parameters.ka1a *
                    nonnegative_component(3) / model_parameters.omega) -
             slope(model_parameters.ke3a * model_parameters.kv) -
             slope(model_parameters.c4a);
      return;
    case 5: // NIn
      alpha = rate(model_parameters.kv * model_parameters.ka1a *
                   nonnegative_component(4) * nonnegative_component(3) /
                   model_parameters.omega);
      beta = -slope(model_parameters.kd1a) -
             slope(model_parameters.ke2a * model_parameters.kv);
      return;
    case 6: // Im
      alpha = reaction_propensity(12, state, model_parameters);
      beta = -slope(model_parameters.c3a);
      return;
    case 7: { // Kn
      const double ka = nonnegative_component(8);
      const double a20 = nonnegative_component(10);
      const double a20_threshold_count =
          model_parameters.kbA20 * model_parameters.omega;
      const double normalization =
          a20_threshold_count + a20 * model_parameters.TNF;
      const double limit = model_parameters.TIKK * model_parameters.omega - ka;
      const double activation_rate =
          (normalization > 0.0)
              ? rate(model_parameters.kp * a20_threshold_count / normalization)
              : 0.0;
      beta = -rate(model_parameters.TNF * model_parameters.ka);
      if (nonnegative_component(7) < limit) {
        alpha = activation_rate * limit;
        beta -= activation_rate;
      }
      return;
    }
    case 8: // Ka
      alpha = rate(model_parameters.TNF * model_parameters.ka *
                   nonnegative_component(7));
      beta = -slope(model_parameters.ki);
      return;
    case 9: // Am
      alpha = reaction_propensity(18, state, model_parameters);
      beta = -slope(model_parameters.c3);
      return;
    case 10: // A
      alpha = rate(model_parameters.c2 * nonnegative_component(9));
      beta = -slope(model_parameters.c4);
      return;
    case 11: // NIp
      alpha = rate(model_parameters.kc2a * nonnegative_component(8) *
                   nonnegative_component(2) / model_parameters.omega);
      beta = -slope(model_parameters.kt2a);
      return;
    }
  }

  struct NDNDriftCache {
    Params model_parameters;
    double step_size = 0.0;
    std::array<double, dim> half_step_exponential_factors{};
    std::array<double, dim> half_step_forcing_factors{};
    std::array<double, dim> full_step_exponential_factors{};
    std::array<double, dim> full_step_forcing_factors{};
  };

  static inline void affine_flow_factors(double beta, double step_size,
                                         double &exponential_factor,
                                         double &forcing_factor) {
    if (std::fabs(beta) < 1e-14) {
      exponential_factor = 1.0;
      forcing_factor = step_size;
      return;
    }
    exponential_factor = std::exp(beta * step_size);
    forcing_factor = (exponential_factor - 1.0) / beta;
  }

  static inline NDNDriftCache make_ndn_drift_cache(const double *parameters,
                                                   double step_size) {
    NDNDriftCache cache;
    cache.model_parameters = params_from_theta(parameters);
    cache.step_size = step_size;
    cache.half_step_exponential_factors.fill(1.0);
    cache.half_step_forcing_factors.fill(0.5 * step_size);
    cache.full_step_exponential_factors.fill(1.0);
    cache.full_step_forcing_factors.fill(step_size);

    const double zero_state[dim] = {};
    constexpr int constant_slope_components[6] = {5, 6, 8, 9, 10, 11};
    for (const int component : constant_slope_components) {
      double alpha, beta;
      drift_component_params(component, zero_state, cache.model_parameters,
                             alpha, beta);
      (void)alpha;
      affine_flow_factors(beta, 0.5 * step_size,
                          cache.half_step_exponential_factors[component],
                          cache.half_step_forcing_factors[component]);
      affine_flow_factors(beta, step_size,
                          cache.full_step_exponential_factors[component],
                          cache.full_step_forcing_factors[component]);
    }
    return cache;
  }

  // Exact flow of the Kn drift. The activation term is proportional to
  // max(0, TIKK*omega - Kn - Ka), so the drift is piecewise affine in Kn with
  // a kink at Kn = TIKK*omega - Ka; a single affine linearisation is wrong on
  // one side of it.
  static inline double kn_drift_flow(const double *state,
                                     const Params &model_parameters,
                                     double step_size) {
    double kn = std::max(0.0, state[7]);
    const double limit = model_parameters.TIKK * model_parameters.omega -
                         std::max(0.0, state[8]);
    const double decay =
        std::max(0.0, model_parameters.TNF * model_parameters.ka) *
        model_parameters.rate_scale;
    if (limit <= 0.0) {
      return kn * std::exp(-decay * step_size);
    }
    // Above the switching point, first follow pure decay to the active branch.
    if (kn > limit) {
      if (decay == 0.0)
        return kn;
      const double crossing_time = std::log(kn / limit) / decay;
      if (step_size <= crossing_time)
        return kn * std::exp(-decay * step_size);
      step_size -= crossing_time;
      kn = limit;
    }
    const double a20_threshold_count =
        model_parameters.kbA20 * model_parameters.omega;
    const double normalization =
        a20_threshold_count + std::max(0.0, state[10]) * model_parameters.TNF;
    const double activation =
        (normalization > 0.0)
            ? std::max(0.0, model_parameters.kp * a20_threshold_count /
                                normalization) *
                  model_parameters.rate_scale
            : 0.0;
    const double loss = activation + decay;
    if (loss == 0.0)
      return kn;
    const double equilibrium = activation * limit / loss;
    return kn + (equilibrium - kn) * (-std::expm1(-loss * step_size));
  }

  template <int Component, bool UseHalfStep>
  static inline void ndn_drift_update(double *state,
                                      const NDNDriftCache &cache) {
    if constexpr (Component == 7) {
      state[Component] =
          kn_drift_flow(state, cache.model_parameters,
                        UseHalfStep ? 0.5 * cache.step_size : cache.step_size);
      return;
    }
    double alpha, beta;
    drift_component_params(Component, state, cache.model_parameters, alpha,
                           beta);

    double exponential_factor;
    double forcing_factor;
    if constexpr (Component == 5 || Component == 6 || Component == 8 ||
                  Component == 9 || Component == 10 || Component == 11) {
      if constexpr (UseHalfStep) {
        exponential_factor = cache.half_step_exponential_factors[Component];
        forcing_factor = cache.half_step_forcing_factors[Component];
      } else {
        exponential_factor = cache.full_step_exponential_factors[Component];
        forcing_factor = cache.full_step_forcing_factors[Component];
      }
    } else {
      const double step_size =
          UseHalfStep ? 0.5 * cache.step_size : cache.step_size;
      affine_flow_factors(beta, step_size, exponential_factor, forcing_factor);
    }
    state[Component] = std::max(0.0, exponential_factor * state[Component] +
                                         alpha * forcing_factor);
  }

  static inline void ndn_drift_operator(double *state,
                                        const NDNDriftCache &cache) {
    ndn_drift_update<0, true>(state, cache);
    ndn_drift_update<1, true>(state, cache);
    ndn_drift_update<2, true>(state, cache);
    ndn_drift_update<3, true>(state, cache);
    ndn_drift_update<4, true>(state, cache);
    ndn_drift_update<5, true>(state, cache);
    ndn_drift_update<6, true>(state, cache);
    ndn_drift_update<7, true>(state, cache);
    ndn_drift_update<8, true>(state, cache);
    ndn_drift_update<9, true>(state, cache);
    ndn_drift_update<10, true>(state, cache);
    ndn_drift_update<11, false>(state, cache);
    ndn_drift_update<10, true>(state, cache);
    ndn_drift_update<9, true>(state, cache);
    ndn_drift_update<8, true>(state, cache);
    ndn_drift_update<7, true>(state, cache);
    ndn_drift_update<6, true>(state, cache);
    ndn_drift_update<5, true>(state, cache);
    ndn_drift_update<4, true>(state, cache);
    ndn_drift_update<3, true>(state, cache);
    ndn_drift_update<2, true>(state, cache);
    ndn_drift_update<1, true>(state, cache);
    ndn_drift_update<0, true>(state, cache);
  }

  static inline void em_step(double *state, double step_size,
                             const double *brownian_increments,
                             const double *parameters) {
    const Params model_parameters = params_from_theta(parameters);
    double reaction_propensities[n_reactions];
    propensities(state, model_parameters, reaction_propensities);

    double proposed_state[dim];
    for (int component = 0; component < dim; ++component) {
      proposed_state[component] = std::max(0.0, state[component]);
    }

    for (int reaction = 0; reaction < n_reactions; ++reaction) {
      const double reaction_increment =
          reaction_propensities[reaction] * step_size +
          std::sqrt(std::max(0.0, reaction_propensities[reaction])) *
              brownian_increments[reaction];
      for (int component = 0; component < dim; ++component) {
        proposed_state[component] +=
            static_cast<double>(Nu[reaction][component]) * reaction_increment;
      }
    }

    for (int component = 0; component < dim; ++component) {
      state[component] = std::max(0.0, proposed_state[component]);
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
