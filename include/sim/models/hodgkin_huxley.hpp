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
    static thread_local double channel_count = 2000.0;
    return channel_count;
  }
  static inline double &noise_Nh_ref() {
    static thread_local double channel_count = 2000.0;
    return channel_count;
  }
  static inline double &noise_Nn_ref() {
    static thread_local double channel_count = 2000.0;
    return channel_count;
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
  static inline Params params_from_theta(const double *parameters) {
    Params model_parameters;
    model_parameters.Nm = noise_Nm_ref();
    model_parameters.Nh = noise_Nh_ref();
    model_parameters.Nn = noise_Nn_ref();
    if (parameters != nullptr) {
      model_parameters.gNa = parameters[0];
      model_parameters.gK = parameters[1];
      model_parameters.gL = parameters[2];
    }
    return model_parameters;
  }

  static inline double alpha_m(double V) {
    const double shifted_voltage = V + 40.0;
    if (std::fabs(shifted_voltage) <= 1e-7) {
      return 1.0;
    }
    return 0.1 * shifted_voltage / (1.0 - std::exp(-shifted_voltage / 10.0));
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
    const double shifted_voltage = V + 55.0;
    if (std::fabs(shifted_voltage) <= 1e-7) {
      return 0.1;
    }
    return 0.01 * shifted_voltage / (1.0 - std::exp(-shifted_voltage / 10.0));
  }

  static inline double beta_n(double V) {
    return 0.125 * std::exp(-(V + 65.0) / 80.0);
  }

  // conditional voltage ODE
  static inline double solve_voltage_exact(double initial_voltage, double m,
                                           double h, double n, double step_size,
                                           const Params &model_parameters) {
    const double sodium_conductance = model_parameters.gNa * m * m * m * h;
    const double potassium_conductance = model_parameters.gK * n * n * n * n;
    const double total_conductance =
        sodium_conductance + potassium_conductance + model_parameters.gL;
    const double b = total_conductance / model_parameters.C;
    const double a =
        (model_parameters.I_app + sodium_conductance * model_parameters.VNa +
         potassium_conductance * model_parameters.VK +
         model_parameters.gL * model_parameters.VL) /
        model_parameters.C;

    if (b < 1e-12) {
      return initial_voltage + a * step_size;
    }
    const double equilibrium_voltage = a / b;
    return equilibrium_voltage +
           (initial_voltage - equilibrium_voltage) * std::exp(-b * step_size);
  }

  // euler-maruyama on gating sde
  static inline double gate_em_step(double state, double alpha, double beta,
                                    double channel_count, double step_size,
                                    double brownian_increment) {
    const double drift = alpha * (1.0 - state) - beta * state;
    const double diffusion_variance =
        std::max(0.0, (alpha * (1.0 - state) + beta * state) / channel_count);
    const double proposed_state =
        state + drift * step_size +
        std::sqrt(diffusion_variance) * brownian_increment;
    return ReflectUnitInterval::apply(proposed_state);
  }

  // Milstein on gating sde:
  // dx = [alpha(1-x)-beta x]dt + sqrt((alpha(1-x)+beta x)/N) dW
  // b(x)b'(x) = (beta-alpha)/(2N), so correction is
  // 0.5*b*b'*(dW^2-dt) = (beta-alpha)/(4N)*(dW^2-dt).
  static inline double gate_milstein_step(double state, double alpha,
                                          double beta, double channel_count,
                                          double step_size,
                                          double brownian_increment) {
    const double drift = alpha * (1.0 - state) - beta * state;
    const double rate_difference = beta - alpha;
    const double variance_numerator = alpha + rate_difference * state;
    const double diffusion_scale =
        std::sqrt(std::max(0.0, variance_numerator / channel_count));
    const double milstein_correction =
        (rate_difference / (4.0 * channel_count)) *
        (brownian_increment * brownian_increment - step_size);
    const double proposed_state = state + drift * step_size +
                                  diffusion_scale * brownian_increment +
                                  milstein_correction;
    return ReflectUnitInterval::apply(proposed_state);
  }

  // CASR-Strang gate update for:
  // dx = [alpha(1-x)-beta x]dt + sqrt((alpha(1-x)+beta x)/N) dW
  static inline double gate_casr_strang_step(double state, double alpha,
                                             double beta, double channel_count,
                                             double step_size,
                                             double brownian_increment) {
    const double rate_difference = beta - alpha;

    // Map to CASR form:
    // drift = a0 + b0 x, a0 = alpha, b0 = -(alpha + beta)
    // diffusion^2 = g0 + d0 x, g0 = alpha/N, d0 = (beta-alpha)/N
    const double casr_alpha = alpha;
    const double casr_beta = -(alpha + beta);
    const double casr_gamma = alpha / channel_count;
    const double casr_delta = rate_difference / channel_count;

    double a = 0.0;
    double b = 0.0;
    casr_to_lamperti(casr_alpha, casr_beta, casr_gamma, casr_delta, a, b);
    return step_ode_sde_ode<ReflectUnitInterval>(
        state, step_size, brownian_increment, casr_gamma, casr_delta, a, b);
  }

  // CASR-Lie-Trotter (ODE->SDE) gate update for:
  // dx = [alpha(1-x)-beta x]dt + sqrt((alpha(1-x)+beta x)/N) dW
  static inline double gate_casr_lt_odesde_step(double state, double alpha,
                                                double beta,
                                                double channel_count,
                                                double step_size,
                                                double brownian_increment) {
    const double rate_difference = beta - alpha;
    const double casr_alpha = alpha;
    const double casr_beta = -(alpha + beta);
    const double casr_gamma = alpha / channel_count;
    const double casr_delta = rate_difference / channel_count;

    double a = 0.0;
    double b = 0.0;
    casr_to_lamperti(casr_alpha, casr_beta, casr_gamma, casr_delta, a, b);
    return step_ode_sde<ReflectUnitInterval>(
        state, step_size, brownian_increment, casr_gamma, casr_delta, a, b);
  }

  // Conditional affine coefficients for NDN drift sweep:
  // dX_i = (alpha + beta*X_i) dt + sqrt(gamma + delta*X_i) dB_i.
  static inline void component_params(int component, const double *state,
                                      const double *parameters, double &alpha,
                                      double &beta, double &gamma,
                                      double &delta) {
    const Params model_parameters = params_from_theta(parameters);
    const double V = std::clamp(state[0], -100.0, 60.0);
    if (component == 0) {
      const double m = std::clamp(state[1], 0.0, 1.0);
      const double h = std::clamp(state[2], 0.0, 1.0);
      const double n = std::clamp(state[3], 0.0, 1.0);
      const double sodium_conductance = model_parameters.gNa * m * m * m * h;
      const double potassium_conductance = model_parameters.gK * n * n * n * n;
      const double total_conductance =
          sodium_conductance + potassium_conductance + model_parameters.gL;
      alpha =
          (model_parameters.I_app + sodium_conductance * model_parameters.VNa +
           potassium_conductance * model_parameters.VK +
           model_parameters.gL * model_parameters.VL) /
          model_parameters.C;
      beta = -total_conductance / model_parameters.C;
      gamma = 0.0;
      delta = 0.0;
      return;
    }
    if (component == 1) {
      const double a = alpha_m(V);
      const double b = beta_m(V);
      alpha = a;
      beta = -(a + b);
      gamma = a / model_parameters.Nm;
      delta = (b - a) / model_parameters.Nm;
      return;
    }
    if (component == 2) {
      const double a = alpha_h(V);
      const double b = beta_h(V);
      alpha = a;
      beta = -(a + b);
      gamma = a / model_parameters.Nh;
      delta = (b - a) / model_parameters.Nh;
      return;
    }
    const double a = alpha_n(V);
    const double b = beta_n(V);
    alpha = a;
    beta = -(a + b);
    gamma = a / model_parameters.Nn;
    delta = (b - a) / model_parameters.Nn;
  }

  // em on full system
  static inline void em_step(double *state, double step_size,
                             const double *brownian_increments,
                             const double *parameters) {
    const Params model_parameters = params_from_theta(parameters);

    const double V = std::clamp(state[0], -100.0, 60.0);
    const double m = std::clamp(state[1], 0.0, 1.0);
    const double h = std::clamp(state[2], 0.0, 1.0);
    const double n = std::clamp(state[3], 0.0, 1.0);

    const double sodium_conductance = model_parameters.gNa * m * m * m * h;
    const double potassium_conductance = model_parameters.gK * n * n * n * n;
    const double ionic_current =
        sodium_conductance * (V - model_parameters.VNa) +
        potassium_conductance * (V - model_parameters.VK) +
        model_parameters.gL * (V - model_parameters.VL);

    state[0] = V + step_size * (model_parameters.I_app - ionic_current) /
                       model_parameters.C;

    state[1] = gate_em_step(m, alpha_m(V), beta_m(V), model_parameters.Nm,
                            step_size, brownian_increments[0]);
    state[2] = gate_em_step(h, alpha_h(V), beta_h(V), model_parameters.Nh,
                            step_size, brownian_increments[1]);
    state[3] = gate_em_step(n, alpha_n(V), beta_n(V), model_parameters.Nn,
                            step_size, brownian_increments[2]);
  }

  // Milstein on full HH system with the same exact-voltage splitting as CASR:
  // V half-step (exact) -> gates full-step (Milstein) -> V half-step (exact)
  static inline void milstein_step(double *state, double step_size,
                                   const double *brownian_increments,
                                   const double *parameters) {
    const Params model_parameters = params_from_theta(parameters);

    const double half_step_size = 0.5 * step_size;
    double V = state[0];
    double m = std::clamp(state[1], 0.0, 1.0);
    double h = std::clamp(state[2], 0.0, 1.0);
    double n = std::clamp(state[3], 0.0, 1.0);

    V = solve_voltage_exact(V, m, h, n, half_step_size, model_parameters);

    const double alpha_m_value = alpha_m(V), beta_m_value = beta_m(V);
    const double alpha_h_value = alpha_h(V), beta_h_value = beta_h(V);
    const double alpha_n_value = alpha_n(V), beta_n_value = beta_n(V);
    m = gate_milstein_step(m, alpha_m_value, beta_m_value, model_parameters.Nm,
                           step_size, brownian_increments[0]);
    h = gate_milstein_step(h, alpha_h_value, beta_h_value, model_parameters.Nh,
                           step_size, brownian_increments[1]);
    n = gate_milstein_step(n, alpha_n_value, beta_n_value, model_parameters.Nn,
                           step_size, brownian_increments[2]);

    V = solve_voltage_exact(V, m, h, n, half_step_size, model_parameters);
    state[0] = V;
    state[1] = m;
    state[2] = h;
    state[3] = n;
  }

  // Strang split for mixed ODE/SDE system:
  // V half-step (exact) -> gates full-step (CASR) -> V half-step (exact)
  static inline void casr_strang_step(double *state, double step_size,
                                      const double *brownian_increments,
                                      const double *parameters) {
    const Params model_parameters = params_from_theta(parameters);

    const double half_step_size = 0.5 * step_size;
    double V = state[0];
    double m = std::clamp(state[1], 0.0, 1.0);
    double h = std::clamp(state[2], 0.0, 1.0);
    double n = std::clamp(state[3], 0.0, 1.0);

    V = solve_voltage_exact(V, m, h, n, half_step_size, model_parameters);

    const double alpha_m_value = alpha_m(V), beta_m_value = beta_m(V);
    const double alpha_h_value = alpha_h(V), beta_h_value = beta_h(V);
    const double alpha_n_value = alpha_n(V), beta_n_value = beta_n(V);

    m = gate_casr_strang_step(m, alpha_m_value, beta_m_value,
                              model_parameters.Nm, step_size,
                              brownian_increments[0]);
    h = gate_casr_strang_step(h, alpha_h_value, beta_h_value,
                              model_parameters.Nh, step_size,
                              brownian_increments[1]);
    n = gate_casr_strang_step(n, alpha_n_value, beta_n_value,
                              model_parameters.Nn, step_size,
                              brownian_increments[2]);

    V = solve_voltage_exact(V, m, h, n, half_step_size, model_parameters);

    state[0] = V;
    state[1] = m;
    state[2] = h;
    state[3] = n;
  }

  // Lie-Trotter split for mixed ODE/SDE system:
  // V full-step (exact) -> gates full-step (CASR LT ODE->SDE)
  static inline void casr_lt_step(double *state, double step_size,
                                  const double *brownian_increments,
                                  const double *parameters) {
    const Params model_parameters = params_from_theta(parameters);

    double V = state[0];
    double m = std::clamp(state[1], 0.0, 1.0);
    double h = std::clamp(state[2], 0.0, 1.0);
    double n = std::clamp(state[3], 0.0, 1.0);

    V = solve_voltage_exact(V, m, h, n, step_size, model_parameters);

    const double alpha_m_value = alpha_m(V), beta_m_value = beta_m(V);
    const double alpha_h_value = alpha_h(V), beta_h_value = beta_h(V);
    const double alpha_n_value = alpha_n(V), beta_n_value = beta_n(V);

    m = gate_casr_lt_odesde_step(m, alpha_m_value, beta_m_value,
                                 model_parameters.Nm, step_size,
                                 brownian_increments[0]);
    h = gate_casr_lt_odesde_step(h, alpha_h_value, beta_h_value,
                                 model_parameters.Nh, step_size,
                                 brownian_increments[1]);
    n = gate_casr_lt_odesde_step(n, alpha_n_value, beta_n_value,
                                 model_parameters.Nn, step_size,
                                 brownian_increments[2]);

    state[0] = V;
    state[1] = m;
    state[2] = h;
    state[3] = n;
  }
};

struct HHVoltageSummaryConfig {
  double spike_threshold = 0.0;
  double rest_threshold = -50.0;
};

// summary statistics
// [spike_count, rest_mean, rest_std, mean_v, std_v, skew_v, kurt_v]
inline std::vector<double> hh_voltage_summary_from_voltage(
    const std::vector<double> &voltage,
    const HHVoltageSummaryConfig &summary_config = {}) {
  const std::size_t number_of_time_points = voltage.size();
  if (number_of_time_points < 3) {
    throw std::runtime_error(
        "hh_voltage_summary_from_voltage: need at least 3 time points");
  }

  const double *V = voltage.data();

  double spike_count = 0.0;
  for (std::size_t t = 1; t < number_of_time_points; ++t) {
    if (V[t - 1] < summary_config.spike_threshold &&
        V[t] >= summary_config.spike_threshold) {
      spike_count += 1.0;
    }
  }

  double mean_voltage = 0.0;
  for (std::size_t t = 0; t < number_of_time_points; ++t) {
    mean_voltage += V[t];
  }
  mean_voltage /= static_cast<double>(number_of_time_points);

  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (std::size_t t = 0; t < number_of_time_points; ++t) {
    const double d = V[t] - mean_voltage;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= static_cast<double>(number_of_time_points);
  m3 /= static_cast<double>(number_of_time_points);
  m4 /= static_cast<double>(number_of_time_points);
  const double voltage_sd = std::sqrt(std::max(m2, 0.0));
  const double skewness_normalization =
      std::pow(std::max(voltage_sd, 1e-12), 3.0);
  const double kurtosis_normalization =
      std::pow(std::max(voltage_sd, 1e-12), 4.0);
  const double voltage_skewness = m3 / skewness_normalization;
  const double voltage_kurtosis = m4 / kurtosis_normalization;

  double rest_mean = 0.0;
  double rest_squared_deviations = 0.0;
  std::size_t number_of_rest_points = 0;
  for (std::size_t t = 0; t < number_of_time_points; ++t) {
    if (V[t] < summary_config.rest_threshold) {
      const double previous_rest_mean = rest_mean;
      ++number_of_rest_points;
      rest_mean +=
          (V[t] - rest_mean) / static_cast<double>(number_of_rest_points);
      const double d1 = V[t] - previous_rest_mean;
      const double d2 = V[t] - rest_mean;
      rest_squared_deviations += d1 * d2;
    }
  }

  double rest_sd = 0.0;
  if (number_of_rest_points >= 2) {
    rest_sd =
        std::sqrt(std::max(rest_squared_deviations /
                               static_cast<double>(number_of_rest_points - 1),
                           0.0));
  } else {
    rest_mean = mean_voltage;
    rest_sd = voltage_sd;
  }

  return {spike_count, rest_mean,        rest_sd,         mean_voltage,
          voltage_sd,  voltage_skewness, voltage_kurtosis};
}

// extract voltage and summarize
inline std::vector<double>
hh_voltage_summary(const std::vector<double> &trajectory, int dim,
                   const HHVoltageSummaryConfig &summary_config = {}) {
  if (dim <= 0) {
    throw std::runtime_error("hh_voltage_summary: dim must be > 0");
  }
  if (trajectory.size() % static_cast<std::size_t>(dim) != 0) {
    throw std::runtime_error("hh_voltage_summary: trajectory shape mismatch");
  }

  const std::size_t number_of_time_points =
      trajectory.size() / static_cast<std::size_t>(dim);
  std::vector<double> voltage(number_of_time_points);
  for (std::size_t t = 0; t < number_of_time_points; ++t) {
    voltage[t] = trajectory[t];
  }
  return hh_voltage_summary_from_voltage(voltage, summary_config);
}

} // namespace sim
